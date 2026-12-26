"""Opt-in: fp16 DINO backbone whose Inductor Triton GEMMs accumulate in fp16 (3090 Ti: -23% DINO ms, cosine 0.9999).

Call ``install(term)`` on the task's ``dino_patch_features`` instance BEFORE its first forward (the patch must be in
place when the first graph compiles). Default behaviour of the task is unchanged unless this is called.
Not for cards where fp16 accumulation is not 2x (A100/L40S/A6000 run fp32 accumulate at full rate: untested there).
"""
import copy

import torch


def install(term):
    from torch._inductor.template_heuristics import triton as th
    for cls in vars(th).values():
        if isinstance(cls, type) and "_get_acc_type" in vars(cls) and not getattr(cls, "_fp16acc_patched", False):
            orig = vars(cls)["_get_acc_type"]
            cls._get_acc_type = lambda self, d, orig=orig: "tl.float16" if d == torch.float16 else orig(self, d)
            cls._fp16acc_patched = True
    half = copy.deepcopy(term.model).half()
    fwd = torch.compile(half.forward_features, mode="max-autotune-no-cudagraphs", dynamic=True)
    term.encode = lambda x: fwd(x.half()).to(torch.bfloat16)
    return term
