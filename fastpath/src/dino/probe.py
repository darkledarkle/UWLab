"""Simulator-free inputs from the task's actual DINO term and round-two camera capture."""
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from common import ROOT, gpu_state

# Directory of scene_*.npz written by fastpath/reference/render_capture.py.
CAPTURE = Path(os.environ.get("DINO_CAPTURE", ROOT / "logs/probes/dino_capture"))
PROBE = ROOT / "logs/probes/dino"
VIEWS = ("side_camera", "wrist_camera")


def check_device(device, uuid):
    state = gpu_state(device)
    print("GPU", json.dumps(state), flush=True)
    if uuid and state["uuid"] != uuid:
        raise SystemExit(75)
    cache = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).resolve()
    probe_root = Path(os.environ.get("DINO_PROBE_ROOT", PROBE)).resolve()
    if not cache.is_relative_to(probe_root):
        raise ValueError(f"Use a private Inductor cache under {probe_root}")
    torch.cuda.set_device(device)
    # Keep the context visible to the claim helper during the CPU-only model import.
    # PyTorch retains this block until the caller clears it before compilation.
    torch.empty(1024**3, dtype=torch.uint8, device=device)
    torch.manual_seed(42)
    return state


def make_term(device, env_count, eager=False):
    from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_rgb_env_cfg import (
        NISTRectangularPeg16PomdpRGBEnvCfg, PomdpRGBObservationsCfg,
    )

    # AssemblyNewtonEnv applies these before constructing the observation manager.
    tf32 = NISTRectangularPeg16PomdpRGBEnvCfg().physics_allow_tf32
    if tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32

    cfg = PomdpRGBObservationsCfg.DinoCfg().features
    cfg.params["pose_term"] = SimpleNamespace(func=lambda env: None, params={})
    if eager:
        cfg.params["compile"] = None
    env = SimpleNamespace(num_envs=env_count, device=device, step_dt=0.05,
                          cfg=SimpleNamespace(episode_length_s=10), scene=SimpleNamespace(sensors={}))
    term = cfg.func(cfg, env)
    return env, term


def preprocessed_chunks(env, term, archive, live_counts):
    """Substitute scene buffers and the live mask. Let the term itself degrade, normalize and chunk."""
    device = env.device
    n = env.num_envs
    with np.load(archive) as z:
        index = np.arange(n) % len(z["gain"])
        def tensor(key):
            return torch.as_tensor(z[key][index], device=device)
        term.gain = tensor("gain")
        for key in ("sigma_px", "noise_std", "occlusion_share", "occlusion_mask", "occlusion_paint"):
            setattr(term.degradation, key, tensor(key))
        for view in VIEWS:
            env.scene.sensors[view] = SimpleNamespace(data=SimpleNamespace(output={"rgb": tensor(view + "_image")}))
    live = torch.arange(n, device=device)[:, None] < torch.tensor(live_counts, device=device)
    chunks = []
    def collect(x):
        chunks.append(x)
        return x.new_empty((x.shape[0], term.model.num_prefix_tokens + 1, 1))
    with patch.object(term, "_features", collect), patch.object(term.degradation, "advance", return_value=live):
        term(env, **term.cfg.params)
    return chunks


def graphs():
    from torch._inductor.codecache import PyCodeCache
    result = []
    for module in PyCodeCache.modules:
        path = Path(module.__file__)
        code = path.read_text()
        if "def call(" not in code or "_scaled_dot_product_flash_attention" not in code:
            continue
        batch = re.search(r"rand_strided\(\((\d+), 3, 128, 128\)", code)
        result.append(dict(file=str(path), compile_batch=int(batch[1]) if batch else None,
                           external_addmm=code.count("extern_kernels.bias_addmm("),
                           external_conv=code.count("extern_kernels.convolution("),
                           triton_linear=len(re.findall(r"triton_tem_\w*mm\w*\.run\(", code)),
                           triton_conv=len(re.findall(r"triton_tem_\w*convolution\w*\.run\(", code)),
                           flash=code.count("torch.ops.aten._scaled_dot_product_flash_attention.default(")))
    return result
