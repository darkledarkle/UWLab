# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks of the float16-accumulate DINO lever: its install checks, the scope of the patch and its fallbacks.

The compiled float16 backbone itself needs CUDA; ``torch.compile`` is replaced by stand-ins here.
"""

import torch
from types import SimpleNamespace

import pytest

from uwlab_tasks.manager_based.manipulation.nist.mdp import dino_fp16


class _Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.bfloat16), requires_grad=False)

    def forward_features(self, x):
        return x * self.scale


def _term():
    model = _Backbone()
    return SimpleNamespace(model=model, encode=model.forward_features)


def _cuda_term():
    """A term whose backbone claims to be on a GPU, for the checks that come after the device check."""
    parameter = SimpleNamespace(device=torch.device("cuda:0"))
    return SimpleNamespace(model=SimpleNamespace(parameters=lambda: iter([parameter])), encode=None)


def _asks_for_accumulator(fn, **kwargs):
    """Stand-in for ``torch.compile``: the 'compiled' function asks Inductor's heuristics as a real compile does."""

    def forward(x):
        (cls,) = dino_fp16.template_classes()
        assert cls._get_acc_type(None, torch.float16) == "tl.float16"
        assert x.dtype == torch.float16
        return fn(x)

    forward.kwargs = kwargs
    return forward


def test_stock_inductor_internals_are_what_the_lever_expects():
    """Fails when a torch upgrade changes ``_get_acc_type``: the lever would then report itself off."""
    assert dino_fp16.unsupported_reason(_cuda_term()) is None
    (cls,) = dino_fp16.template_classes()
    assert cls._get_acc_type(None, torch.float16) == "tl.float32"


def test_cpu_backbone_is_left_alone(capsys):
    term = _term()
    stock = term.encode
    assert dino_fp16.install(term) is False and term.encode == stock
    assert "DINO_FP16_ACCUMULATE=false reason=the backbone is on cpu" in capsys.readouterr().out


@pytest.mark.parametrize(
    "method, reason",
    [
        (None, "has no _get_acc_type"),
        (lambda self, dtype, extra=None: "tl.float32", "is not the expected method (self, dtype)"),
        (lambda self, dtype: "tl.float64", "returned ['tl.float64', 'tl.float64']"),
        (lambda self, dtype: self.missing, "could not be checked"),
    ],
)
def test_changed_internals_are_refused(monkeypatch, capsys, method, reason):
    classes = [] if method is None else [type("Changed", (), {"_get_acc_type": method})]
    monkeypatch.setattr(dino_fp16, "template_classes", lambda: classes)
    assert reason in dino_fp16.unsupported_reason(_cuda_term())
    term = _cuda_term()
    assert dino_fp16.install(term) is False and term.encode is None
    assert "DINO_FP16_ACCUMULATE=false reason=" in capsys.readouterr().out


def test_missing_cache_key_tag_is_refused(monkeypatch):
    from torch.compiler import config

    monkeypatch.setattr(dino_fp16, "hasattr", lambda obj, name: False if obj is config else hasattr(obj, name), False)
    assert "cache_key_tag" in dino_fp16.unsupported_reason(_cuda_term())


def test_patch_is_in_place_only_inside_the_scope():
    (cls,) = dino_fp16.template_classes()
    stock = vars(cls)["_get_acc_type"]
    used = []
    with dino_fp16.fp16_accumulation(used):
        assert vars(cls)["_get_acc_type"] is not stock
        assert cls._get_acc_type(None, torch.float16) == "tl.float16"
        assert cls._get_acc_type(None, torch.bfloat16) == "tl.float32"  # the stock task's dtype is unchanged
        assert cls._get_acc_type(None, torch.float32) == "tl.float32"
    assert vars(cls)["_get_acc_type"] is stock and len(used) == 1
    with pytest.raises(RuntimeError):
        with dino_fp16.fp16_accumulation():
            raise RuntimeError
    assert vars(cls)["_get_acc_type"] is stock


def test_install_swaps_the_encoder_and_keeps_the_patch_scoped_to_its_calls(capsys):
    term = _term()
    stock = term.encode
    (cls,) = dino_fp16.template_classes()
    original = vars(cls)["_get_acc_type"]
    assert dino_fp16.install(term, compile=_asks_for_accumulator, check=lambda term: None) is True
    assert term.encode != stock and vars(cls)["_get_acc_type"] is original
    assert term.model.scale.dtype == torch.bfloat16  # the stock backbone is kept as it was
    x = torch.arange(6, dtype=torch.bfloat16).view(2, 3)
    tokens = term.encode(x)
    assert tokens.dtype == torch.bfloat16 and torch.equal(tokens, stock(x))
    assert vars(cls)["_get_acc_type"] is original
    term.encode(x)
    out = capsys.readouterr().out
    assert "DINO_FP16_ACCUMULATE=true" in out
    assert out.count("DINO_FP16_ACCUMULATE_COMPILED fp16_templates=1 from_cache=false") == 1
    assert "DINO_FP16_ACCUMULATE=false" not in out


def test_compile_uses_the_task_mode_and_its_own_cache_tag():
    from torch.compiler import config

    term = _term()
    seen = {}

    def compile(fn, **kwargs):
        seen.update(kwargs)
        return lambda x: seen.update(tag=config.cache_key_tag) or fn(x)

    dino_fp16.install(term, compile=compile, check=lambda term: None)
    stock_tag = config.cache_key_tag
    term.encode(torch.ones(2, 3, dtype=torch.bfloat16))
    assert seen == {"mode": "max-autotune-no-cudagraphs", "dynamic": True, "tag": dino_fp16.CACHE_KEY_TAG}
    assert config.cache_key_tag == stock_tag != dino_fp16.CACHE_KEY_TAG


def test_failing_encoder_falls_back_to_stock_for_good(capsys):
    term = _term()
    stock = term.encode
    calls = []

    def broken(fn, **kwargs):
        def forward(x):
            calls.append(x)
            raise RuntimeError("no compiler")

        return forward

    dino_fp16.install(term, compile=broken, check=lambda term: None)
    swapped = term.encode
    x = torch.ones(2, 3, dtype=torch.bfloat16)
    assert torch.equal(swapped(x), stock(x)) and term.encode == stock
    assert torch.equal(swapped(x), stock(x)) and len(calls) == 1  # an old reference does not try again
    out = capsys.readouterr().out
    assert out.count("DINO_FP16_ACCUMULATE=false reason=the float16 backbone failed") == 1 and "no compiler" in out


def test_compile_that_never_asks_for_the_accumulator_falls_back(capsys):
    term = _term()
    stock = term.encode
    dino_fp16.install(term, compile=lambda fn, **kwargs: fn, check=lambda term: None)
    x = torch.ones(2, 3, dtype=torch.bfloat16)
    assert torch.equal(term.encode(x), stock(x)) and term.encode == stock
    assert "DINO_FP16_ACCUMULATE=false reason=Inductor compiled the float16 backbone without" in capsys.readouterr().out


def test_compile_uses_the_given_options():
    """A convolution backend choice reaches the float16 compile."""
    term, seen = _term(), {}

    def compile(fn, **kwargs):
        seen.update(kwargs)
        return fn

    options = {"options": {"max_autotune_conv_backends": "TRITON"}}
    dino_fp16.install(term, compile=compile, check=lambda term: None, compile_options=options)
    assert seen == {"dynamic": True, **options}
