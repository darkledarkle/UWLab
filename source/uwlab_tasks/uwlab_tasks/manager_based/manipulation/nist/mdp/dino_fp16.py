# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in half-precision DINO backbone whose compiled matrix multiplications accumulate in half precision.

:func:`install` gives a :class:`~.dino.dino_patch_features` term a second copy of its backbone in float16, compiled
by Inductor with autotuning, and makes Inductor's generated (Triton) matrix-multiply kernels accumulate in float16
instead of float32. On an RTX 3090 Ti that accumulation runs at twice the float32 rate and the backbone is bound by
these multiplications. The features are not identical to the stock backbone's (token cosine about 0.9999).

Fragile by nature: Inductor has no setting for the accumulator type, so this replaces the private
``_get_acc_type`` of its Triton template heuristics. The replacement is as narrow as it can be made:

* it is in place only while this term's encoder is being called (compilation happens inside those calls) and the
  stock method is back as soon as the call returns;
* it only changes the answer for float16, which the stock task never compiles;
* compiles inside those calls carry their own ``torch.compiler.config.cache_key_tag``, so Inductor's on-disk cache
  never hands these kernels to another compile, nor a stock float16 graph to this one;
* :func:`install` checks the private method first and leaves the term untouched, with a ``reason``, when it is
  missing or does not look as expected. A failure in any later call puts the stock encoder back for good.
"""

from __future__ import annotations

import copy
import inspect
import os
import time
import torch
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

LEVER = "DINO_FP16_ACCUMULATE"
COMPILE_MODE = "max-autotune-no-cudagraphs"
CACHE_KEY_TAG = "uwlab-dino-fp16-accumulate"


def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _off(reason: str) -> None:
    print(f"{LEVER}=false reason={reason} rank={_rank()}", flush=True)


def template_classes() -> list[type]:
    """Inductor's Triton template heuristic classes that define ``_get_acc_type``."""
    from torch._inductor.template_heuristics import triton as heuristics

    return [cls for cls in vars(heuristics).values() if isinstance(cls, type) and "_get_acc_type" in vars(cls)]


def unsupported_reason(term) -> str | None:
    """Why the float16 backbone cannot be installed on ``term``, or None when it can."""
    device = next(term.model.parameters()).device
    if device.type != "cuda":
        return f"the backbone is on {device.type}, the generated kernels need CUDA"
    try:
        import triton  # noqa: F401

        classes = template_classes()
        from torch.compiler import config
    except Exception as error:
        return f"Inductor's Triton template heuristics cannot be imported ({error!r})"
    if not classes:
        return f"torch {torch.__version__} has no _get_acc_type in torch._inductor.template_heuristics.triton"
    for cls in classes:
        method = vars(cls)["_get_acc_type"]
        if not inspect.isfunction(method) or list(inspect.signature(method).parameters) != ["self", "dtype"]:
            return f"{cls.__name__}._get_acc_type is not the expected method (self, dtype) in torch {torch.__version__}"
        try:
            answers = [method(None, dtype) for dtype in (torch.float16, torch.float32)]
        except Exception as error:
            return f"{cls.__name__}._get_acc_type could not be checked ({error!r})"
        if answers != ["tl.float32", "tl.float32"]:
            return f"{cls.__name__}._get_acc_type returned {answers} for float16 and float32, not 'tl.float32'"
    if not hasattr(config, "cache_key_tag"):
        return f"torch {torch.__version__} has no torch.compiler.config.cache_key_tag to keep the kernels apart"
    return None


@contextmanager
def fp16_accumulation(used: list | None = None):
    """Inside the scope, Inductor's Triton matrix-multiply templates accumulate float16 products in float16.

    ``used`` collects one entry per template that asked for the float16 accumulator. Compiles inside the scope are
    cached under their own ``cache_key_tag``.
    """
    from torch.compiler import config

    with ExitStack() as stack:
        stack.enter_context(config.patch(cache_key_tag=CACHE_KEY_TAG))
        for cls in template_classes():
            stock = vars(cls)["_get_acc_type"]

            def acc_type(self, dtype, stock=stock):
                if dtype == torch.float16:
                    if used is not None:
                        used.append(type(self).__name__)
                    return "tl.float16"
                return stock(self, dtype)

            stack.enter_context(patch.object(cls, "_get_acc_type", acc_type))
        yield


def _cache_hits() -> int:
    from torch._dynamo.utils import counters

    return int(counters["inductor"]["fxgraph_cache_hit"])


def install(term, compile=torch.compile, check=unsupported_reason, compile_options: dict | None = None) -> bool:
    """Make ``term`` encode with a float16 backbone that accumulates in float16. Call before its first forward.

    Prints ``DINO_FP16_ACCUMULATE=true``, or ``=false reason=...`` and returns False with ``term`` untouched. The
    first call compiles; it prints ``DINO_FP16_ACCUMULATE_COMPILED`` with the number of float16-accumulating kernel
    templates Inductor generated. If that call or any later one raises, or Inductor compiled without ever asking
    for the accumulator type, ``DINO_FP16_ACCUMULATE=false reason=...`` is printed and the term's own encoder (its
    stock compile, with its uncompiled fallback) is used from then on.

    Args:
        term: The feature term, with ``model`` (the backbone) and ``encode`` (its stock encoder).
        compile: ``torch.compile``; a stand-in for tests.
        check: ``unsupported_reason``; a stand-in for tests.
        compile_options: ``torch.compile`` arguments for the float16 backbone, from :func:`~.dino.compile_kwargs`, so
            that a convolution backend choice applies to it too. Default: ``COMPILE_MODE`` alone.
    """
    reason = check(term)
    if reason is not None:
        _off(reason)
        return False
    stock = term.encode
    half = copy.deepcopy(term.model).half()
    forward = compile(half.forward_features, dynamic=True, **(compile_options or {"mode": COMPILE_MODE}))
    state = {"first": True}

    def encode(x: torch.Tensor) -> torch.Tensor:
        if term.encode is not encode:  # turned off by an earlier failure, called through an old reference
            return stock(x)
        used: list[str] = []
        hits, start = _cache_hits(), time.perf_counter()
        try:
            with fp16_accumulation(used):
                tokens = forward(x.half()).to(x.dtype)
        except Exception as error:
            term.encode = stock
            _off(f"the float16 backbone failed, running the stock encoder ({error!r})")
            return stock(x)
        if state["first"]:
            state["first"] = False
            cached = _cache_hits() > hits
            if not used and not cached:
                term.encode = stock
                _off("Inductor compiled the float16 backbone without asking for an accumulator type")
                return stock(x)
            print(
                f"{LEVER}_COMPILED fp16_templates={len(used)} from_cache={str(cached).lower()}"
                f" seconds={time.perf_counter() - start:.1f} rank={_rank()}",
                flush=True,
            )
        return tokens

    term.encode = encode
    print(f"{LEVER}=true rank={_rank()}", flush=True)
    return True
