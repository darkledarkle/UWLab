"""Shared unmodified environment setup for local measurements."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs/probes/2026-12-25_fastpath_round1"
STATE = "UW-Rectangular-Peg-Insert-Ur7e-Pomdp-v0"
RGB = "UW-Rectangular-Peg-Insert-Ur7e-Pomdp-RGB-v0"
BANK = Path.home() / "research/UWLab-pomdp-lab31/logs/probes/2026-12-23_fovi_render/reset_bank.pt"


def parser(description):
    from isaaclab.app import add_launcher_args
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--task", choices=[STATE, RGB], default=STATE)
    p.add_argument("--num_envs", type=int, default=2048)
    p.add_argument("--bank", type=Path, default=BANK)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True, type=Path)
    add_launcher_args(p)
    return p


def gpu_state(device):
    index = int(str(device).split(":")[-1])
    fields = "name,uuid,temperature.gpu,clocks.sm,memory.used,utilization.gpu"
    row = subprocess.check_output(["nvidia-smi", "-i", str(index), "--query-gpu=" + fields,
                                   "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    return dict(index=index, name=row[0], uuid=row[1], temp_c=int(row[2]),
                sm_clock_mhz=int(row[3]), memory_used_mib=int(row[4]), util_pct=int(row[5]))


def sync(device):
    import torch
    import warp as wp
    torch.cuda.synchronize(device)
    wp.synchronize_device(str(device))


@contextmanager
def task_env(args, configure=None):
    import gymnasium as gym
    import torch
    import uwlab_tasks
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import parse_env_cfg
    from uwlab_tasks.manager_based.manipulation.nist.utils.training import size_collision_buffers

    if not Path(uwlab_tasks.__file__).resolve().is_relative_to(ROOT / "source"):
        raise RuntimeError(f"Wrong uwlab_tasks import: {uwlab_tasks.__file__}")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    args.bank = args.bank.resolve(strict=True)
    meta = json.loads(Path(str(args.bank) + ".json").read_text())
    if meta["task"] not in (args.task, gym.spec(args.task).kwargs.get("reset_bank_task")):
        raise ValueError(f"Bank for {meta['task']} does not match {args.task}")
    if "sha256" in meta and hashlib.sha256(args.bank.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Bank checksum mismatch")
    torch.cuda.set_device(args.device)
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.events.reset_positioning.params.update(buffer_size=meta["size"], precollect_load_path=str(args.bank))
    size_collision_buffers(cfg)
    cfg.physics_evidence_dir = str(args.out / "physics")
    if configure:
        configure(cfg)
    cwd = Path.cwd()
    # Contain relative framework logs in the measurement directory.
    os.chdir(args.out)
    before = gpu_state(args.device)
    failure_path = args.out / "failure.json"
    old_failure_time = failure_path.stat().st_mtime_ns if failure_path.exists() else None
    try:
        with launch_simulation(cfg, args):
            env = gym.make(args.task, cfg=cfg)
            try:
                yield env
            finally:
                env.close()
    except Exception as error:
        failure = dict(task=args.task, num_envs=args.num_envs, bank=str(args.bank), seed=args.seed,
                       gpu_before=before, gpu_end=gpu_state(args.device), error=type(error).__name__,
                       message=str(error), use_cuda_graph=bool(cfg.sim.physics.use_cuda_graph))
        if failure_path.exists() and failure_path.stat().st_mtime_ns != old_failure_time:
            failure["measurement"] = json.loads(failure_path.read_text())
        failure_path.write_text(json.dumps(failure, indent=2) + "\n")
        raise
    finally:
        os.chdir(cwd)
