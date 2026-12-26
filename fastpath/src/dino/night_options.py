"""Opt-in encoder variants for the DINO night loop. Each builder returns f(x bf16 NCHW chunk) -> forward_features output."""
import torch




def build(name, term):
    """name: '+'-joined parts. Returns callable. 'stock' is term.encode (compiled max-autotune-no-cudagraphs)."""
    fn = term.encode
    model = term.model
    for part in name.split("+"):
        key, _, val = part.partition("=")
        if key == "stock":
            fn = term.encode
        elif key == "eager":
            fn = model.forward_features
        elif key == "compile":  # compile=default|reduce|max|maxnc|cd ; dynamic batch
            mode = {"default": None, "reduce": "reduce-overhead", "max": "max-autotune",
                    "maxnc": "max-autotune-no-cudagraphs"}.get(val)
            if val == "cd":
                fn = torch.compile(model.forward_features, dynamic=True,
                                   options={"max_autotune": True, "coordinate_descent_tuning": True,
                                            "triton.cudagraphs": False})
            else:
                fn = torch.compile(model.forward_features, mode=mode, dynamic=True)
        elif key == "static":  # compile with dynamic=False (one graph per distinct shape; use with pad)
            fn = torch.compile(model.forward_features, mode="max-autotune-no-cudagraphs", dynamic=False)
        elif key == "pad":  # pad each chunk up to a multiple of val images
            m, inner = int(val), fn
            def fn(x, inner=inner, m=m):
                n = len(x)
                if n % m:
                    x = torch.cat([x, x[-1:].expand(m - n % m, -1, -1, -1)])
                return inner(x)[:n]
        elif key == "padto":  # always pad to exactly val images (chunks <= val)
            m, inner = int(val), fn
            def fn(x, inner=inner, m=m):
                n = len(x)
                if n < m:
                    x = torch.cat([x, x[-1:].expand(m - n, -1, -1, -1)])
                return inner(x)[:n]
        elif key == "cl":  # channels_last input
            fn = (lambda x, inner=fn: inner(x.contiguous(memory_format=torch.channels_last)))
        elif key == "contig":
            fn = (lambda x, inner=fn: inner(x.contiguous()))
        elif key == "merge":  # one batched call (re-split to val images) for all chunks of the step, both cameras
            inner = fn
            class Merged:
                merge = int(val)
                def __call__(self, x, inner=inner):
                    return inner(x)
            fn = Merged()
        elif key == "chunk":  # re-chunk to val images per call (e.g. one batched forward for both cameras = 4096)
            m, inner = int(val), fn
            def fn(x, inner=inner, m=m):
                return torch.cat([inner(x[i:i + m]) for i in range(0, len(x), m)])
        elif key == "sdpa":  # force an attention backend: flash|efficient|math|cudnn
            from torch.nn.attention import SDPBackend, sdpa_kernel
            be = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
                  "cudnn": SDPBackend.CUDNN_ATTENTION, "math": SDPBackend.MATH}[val]
            def fn(x, inner=fn, be=be):
                with sdpa_kernel(be):
                    return inner(x)
        elif key in ("fp16", "fp16acc"):  # fp16 weights; fp16acc also turns on fp16 GEMM accumulation (GeForce 2x rate)
            import copy
            mode_name = val or "max"
            h = copy.deepcopy(model).half()
            if mode_name == "eager":
                fwd = h.forward_features
            elif mode_name == "default":
                fwd = torch.compile(h.forward_features, dynamic=True)
            elif mode_name == "aten":  # max-autotune pointwise but cuBLAS GEMMs
                fwd = torch.compile(h.forward_features, dynamic=True, options={
                    "max_autotune": True, "max_autotune_gemm_backends": "ATEN", "triton.cudagraphs": False})
            else:
                fwd = torch.compile(h.forward_features, mode="max-autotune-no-cudagraphs", dynamic=True)
            acc = key == "fp16acc"
            def fn(x, f=fwd, acc=acc):
                if acc:
                    torch.backends.cuda.matmul.allow_fp16_accumulation = True
                try:
                    return f(x.half()).to(torch.bfloat16)
                finally:
                    torch.backends.cuda.matmul.allow_fp16_accumulation = False
        elif key == "tacc":  # fp16 weights, Triton GEMM templates accumulate in fp16 (patched Inductor acc_type)
            import copy
            from torch._inductor.template_heuristics import triton as th
            for cls in vars(th).values():
                if isinstance(cls, type) and "_get_acc_type" in vars(cls):
                    orig = vars(cls)["_get_acc_type"]
                    cls._get_acc_type = (lambda self, d, orig=orig: "tl.float16" if d == torch.float16 else orig(self, d))
            h = copy.deepcopy(model).half()
            if val == "cd":
                opts = {"max_autotune": True, "coordinate_descent_tuning": True, "triton.cudagraphs": False}
            elif val == "exh":
                opts = {"max_autotune": True, "max_autotune_gemm_search_space": "EXHAUSTIVE", "triton.cudagraphs": False}
            else:
                opts = None
            if opts:
                fwd = torch.compile(h.forward_features, dynamic=True, options=opts)
            else:
                fwd = torch.compile(h.forward_features, mode="max-autotune-no-cudagraphs", dynamic=True)
            fn = (lambda x, f=fwd: f(x.half()).to(torch.bfloat16))
        else:
            raise ValueError(f"unknown option part {part!r}")
    return fn
