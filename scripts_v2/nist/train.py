# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect collision-checked SGS reset banks or train a symmetric point-cloud policy."""

import argparse
import hashlib
import json
import os
import sys
import traceback

# Kit forks during startup; multithreaded BLAS initialization can deadlock that fork.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from contextlib import ExitStack
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="UW-Rod-Insert-Ur7e-v0")
parser.add_argument("--num_envs", type=int, default=128, help="Environments per GPU/rank")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--distributed", action="store_true", help="Use torchrun rank-local devices")
parser.add_argument("--logger", choices=("tensorboard", "wandb"), default="tensorboard", help="Training logger")
parser.add_argument("--max_iterations", type=int, default=15000)
parser.add_argument("--num_mini_batches", type=int, help="PPO minibatches per epoch; raise with --num_envs")
parser.add_argument(
    "--vision_configs", help="Comma-separated vision degradation configs to sample with equal weight (default: all)"
)
parser.add_argument("--buffer_size", type=int, default=32768)
parser.add_argument(
    "--sgs_estimator", choices=("table", "gist"), help="Reset sampler's success estimator (default: the task's)"
)
parser.add_argument(
    "--sgs_allow_estimator_switch",
    action="store_true",
    help=(
        "Let --resume load a checkpoint written with the table estimator into a gist run: the per-cell counts are"
        " restored and the gist estimator starts fresh, with its uniform warm-up"
    ),
)
parser.add_argument("--reset_bank", type=Path)
parser.add_argument("--collect_only", action="store_true")
parser.add_argument("--resume", type=Path, help="Checkpoint with actor, critic, optimizer and iteration")
parser.add_argument("--save_interval", type=int, default=200)
parser.add_argument(
    "--skip_frozen_view_render",
    action=argparse.BooleanOptionalAction,
    help=(
        "During training, do not render Newton Warp camera views whose frame is frozen this step (intermittent vision"
        " configs); the DINO features are unchanged. Reset-bank collection and the first reset render in full"
    ),
)
parser.add_argument(
    "--skip_occluded_rays",
    action=argparse.BooleanOptionalAction,
    help="Skip Newton Warp camera rays for pixels replaced by episode occlusion paint before DINO encoding",
)
parser.add_argument(
    "--low_res_blurred_render",
    action=argparse.BooleanOptionalAction,
    help="Render medium and hard blur at 64 px and upscale to 128 px before exposure, blur and noise",
)
parser.add_argument(
    "--disable_render_textures",
    action=argparse.BooleanOptionalAction,
    help="Render both cameras without mesh textures. Faster; a few wrist-view pixels change",
)
parser.add_argument(
    "--shadows_near_table_only",
    action=argparse.BooleanOptionalAction,
    help=(
        "Trace shadow rays only for surfaces up to 3 cm above the table mat. Everything still casts; higher surfaces"
        " (arm, gripper, a lifted peg) are lit unshadowed. Changes what the policy sees"
    ),
)
parser.add_argument(
    "--side_camera_half_rate",
    action=argparse.BooleanOptionalAction,
    help=(
        "Render and encode the side camera every other step; in between the policy gets the previous side frame,"
        " with the hand pose of that frame. The wrist camera runs every step. Changes what the policy sees"
    ),
)
parser.add_argument(
    "--dino_conv_backend",
    choices=("cudnn", "triton", "triton-gemm"),
    help=(
        "Kernels the DINO compile may use. triton: a generated kernel for the patch convolution, so cuDNN does not"
        " search its algorithms again at every new live batch size; triton-gemm: generated kernels for the linear"
        " layers too. Default cudnn: autotuning picks cuDNN/cuBLAS or generated kernels from its timings"
    ),
)
parser.add_argument(
    "--dino_fp16_accumulate",
    action=argparse.BooleanOptionalAction,
    help=(
        "Run the DINO backbone in float16 with compiled matrix multiplications that accumulate in float16 (faster on"
        " cards with a double-rate float16 path, e.g. RTX 3090 Ti). Features differ slightly from stock (token cosine"
        " about 0.9999). Patches private torch internals; falls back to the stock backbone if they do not match"
    ),
)
parser.add_argument(
    "--ppo_packed_projections",
    action=argparse.BooleanOptionalAction,
    help="PPO update: split each attention layer's packed projection with one unbind. Bit-identical to stock",
)
parser.add_argument(
    "--ppo_tiny_attention",
    action=argparse.BooleanOptionalAction,
    help=(
        "PPO update: float32 Triton kernel for the actor's 4x64 and 11x11 attention shapes. Not bit-identical: differs"
        " from stock by about as much as stock changes when its attention backend is switched"
    ),
)
parser.add_argument(
    "--ppo_tf32",
    action=argparse.BooleanOptionalAction,
    help=(
        "PPO update: allow TF32 matrix multiplications and convolutions, restored after each update. Changes the"
        " update's arithmetic (loss terms differ by percents over a few updates)"
    ),
)
parser.add_argument(
    "--solver",
    choices=("stock", "world"),
    help=(
        "Physics constraint solve. world: one GPU thread block per world runs that world's Newton loop. Same"
        " equations and tolerances, not bit-identical (float32 summation order); falls back to stock with a warning"
        " if the model does not match its guard"
    ),
)
parser.add_argument(
    "--wide_contact_kernel",
    action=argparse.BooleanOptionalAction,
    help=(
        "Physics: launch Newton's mesh-triangle contact kernel with twice the threads. Same triangle pairs and"
        " contact arithmetic; the order contacts reach the reducer can differ"
    ),
)
parser.add_argument("--output", type=Path, default=Path("logs/nist"))
parser.add_argument(
    "--physics_evidence_dir",
    type=Path,
    help=(
        "Directory for solver blow-up evidence (default: <output>/rank_<k>/physics). Long runs write thousands of"
        " small files; keep them out of an output directory that is synced or uploaded."
    ),
)
parser.add_argument(
    "--expandable_segments",
    action=argparse.BooleanOptionalAction,
    help=(
        "Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before the first CUDA allocation (unless the variable is"
        " already set). Does not change any value; cuts allocator fragmentation, so a 24 GB card fits more"
        " environments"
    ),
)
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch

from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

from uwlab_rl.rsl_rl.attention_levers import ppo_attention_levers
from uwlab_rl.rsl_rl.runner import AtomicOnPolicyRunner
from uwlab_rl.rsl_rl.update_tf32 import ppo_tf32

import uwlab_tasks  # noqa: F401
from uwlab_tasks.manager_based.manipulation.nist.utils.levers import apply_render_levers, resolve_levers
from uwlab_tasks.manager_based.manipulation.nist.utils.physics_levers import physics_levers
from uwlab_tasks.manager_based.manipulation.nist.utils.table_shadows import shadows_near_table_only
from uwlab_tasks.manager_based.manipulation.nist.utils.training import rank_layout, size_collision_buffers


def main(cfg):
    layout = rank_layout(args.output, args.seed, args.num_envs)
    rank = layout["rank"]
    cfg.seed = layout["seed"]
    rank_output = layout["rank_output"]
    rank_output.mkdir(parents=True, exist_ok=True)
    print(
        "SGS_DISTRIBUTED " + json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in layout.items()}),
        flush=True,
    )
    params = cfg.events.reset_positioning.params
    params["buffer_size"] = args.buffer_size
    if args.sgs_estimator:
        params["sgs_estimator"] = args.sgs_estimator
    if params.get("sgs_estimator", "table") == "gist":
        # The learned estimator counts time in PPO updates; one update is the agent's rollout length.
        agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
        params["sgs_gist_steps_per_update"] = agent_cfg.num_steps_per_env
        print(f"SGS_GIST_STEPS_PER_UPDATE={agent_cfg.num_steps_per_env}", flush=True)
    if args.sgs_allow_estimator_switch:
        params["sgs_allow_estimator_switch"] = True
    # JSON of ``sgs_gist_*`` sampler parameters, e.g. '{"sgs_gist_target": 0.5, "sgs_gist_uniform_floor": 0.1}'.
    if overrides := json.loads(os.environ.get("UWLAB_SGS_GIST_OVERRIDES", "{}")):
        if unknown := [key for key in overrides if not key.startswith("sgs_gist_")]:
            raise ValueError(f"UWLAB_SGS_GIST_OVERRIDES accepts only sgs_gist_* keys, not {unknown}")
        params.update(overrides)
        print(f"SGS_GIST_OVERRIDES {json.dumps(overrides)}", flush=True)
    print(f"SGS_ESTIMATOR={params.get('sgs_estimator', 'table')}", flush=True)
    if params.get("sgs_estimator", "table") == "gist":
        # What the gist kernel samples with; neither changes the table estimator's sampling.
        gist_target = params.get("sgs_gist_target")
        print(f"SGS_GIST_TARGET={float(params.get('sgs_target', 0.5) if gist_target is None else gist_target)}")
        print(f"SGS_GIST_UNIFORM_FLOOR={float(params.get('sgs_gist_uniform_floor', 0.0))}", flush=True)
    if params.get("sgs_allow_estimator_switch"):
        print("SGS_ALLOW_ESTIMATOR_SWITCH=true", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.collect_only and not args.resume and any(args.output.glob("model_*.pt")):
        raise FileExistsError(f"Training output already contains checkpoints: {args.output}")
    if args.reset_bank:
        bank = args.reset_bank.resolve()
        if bank.is_dir():
            bank = bank / f"rank_{rank}" / "reset_bank.pt"
        if layout["world_size"] > 1 and args.collect_only:
            bank = bank.with_name(f"{bank.stem}-rank{rank}{bank.suffix}")
        if args.collect_only:
            if bank.exists():
                raise FileExistsError(f"Reset bank already exists: {bank}")
            bank.parent.mkdir(parents=True, exist_ok=True)
            params["precollect_save_path"] = str(bank)
        else:
            if not bank.is_file():
                raise FileNotFoundError(bank)
            metadata = json.loads(bank.with_suffix(bank.suffix + ".json").read_text())
            bank_task = gym.spec(args.task).kwargs.get("reset_bank_task", args.task)
            if metadata["task"] not in (args.task, bank_task):
                raise ValueError(f"Reset bank is for {metadata['task']}, not {args.task}")
            if metadata["sha256"] != hashlib.sha256(bank.read_bytes()).hexdigest():
                raise ValueError("Reset bank checksum does not match its manifest")
            params["buffer_size"] = metadata["size"]
            params["precollect_load_path"] = str(bank)
    else:
        if args.collect_only:
            raise ValueError("--collect_only requires --reset_bank")
        bank = rank_output / "reset_bank.pt"
        params["precollect_save_path"] = str(bank)
    cfg.physics_evidence_dir = str(
        args.physics_evidence_dir / rank_output.name if args.physics_evidence_dir else rank_output / "physics"
    )
    env = gym.make(args.task, cfg=cfg)
    try:
        # Include the collision schemas resolved during environment construction.
        dump_yaml(str(rank_output / "env.yaml"), env.unwrapped.cfg)
        obs, _ = env.reset()
        for key, value in obs.items():
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                raise RuntimeError(f"Nonfinite observation: {key}")
        accumulator = env.unwrapped.event_manager.get_term_cfg("reset_positioning").func
        print(f"SGS_RESET_READY states={len(accumulator.buffer)} sgs={params['sgs']}", flush=True)
        if params.get("precollect_save_path"):
            states = accumulator.buffer.data[: len(accumulator.buffer)]
            tags = accumulator.buffer.tags[: len(accumulator.buffer)]
            keypoints = accumulator.buffer.keypoints[: len(accumulator.buffer)]
            if not torch.isfinite(states).all():
                raise RuntimeError("Reset bank contains nonfinite states")
            metadata = {
                "task": args.task,
                "seed": cfg.seed,
                "size": len(accumulator.buffer),
                "tag_names": accumulator.buffer.tag_names,
                "tag_counts": torch.bincount(tags).tolist(),
                # Banked states per grasp keypoint index, for each tag.
                "keypoint_counts": [torch.bincount(keypoints[tags == i]).tolist() for i in range(int(tags.max()) + 1)],
                "joint_names": env.unwrapped.scene["robot"].joint_names,
                "sha256": hashlib.sha256(bank.read_bytes()).hexdigest(),
            }
            bank.with_suffix(bank.suffix + ".json").write_text(json.dumps(metadata, indent=2) + "\n")
        if args.collect_only:
            return
        agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
        agent.seed = args.seed
        agent.logger = args.logger
        if args.num_mini_batches:
            agent.algorithm.num_mini_batches = args.num_mini_batches
        agent.save_interval = min(args.save_interval, args.max_iterations)
        dump_yaml(str(rank_output / "agent.yaml"), agent)
        runner = AtomicOnPolicyRunner(
            RslRlVecEnvWrapper(env), agent.to_dict(), log_dir=str(args.output), device=cfg.sim.device
        )
        if args.resume:
            runner.load(str(args.resume.resolve()), map_location=cfg.sim.device)
        # RSL-RL stores the index of the last completed update and continues after it.
        done = 0 if runner.current_learning_iteration is None else runner.current_learning_iteration + 1
        if args.resume:
            print(f"SGS_RESUMED next_iteration={done}", flush=True)
        remaining = args.max_iterations - done
        if remaining > 0:
            with ExitStack() as levers:
                levers.enter_context(shadows_near_table_only(env.unwrapped, enabled=args.shadows_near_table_only))
                if args.skip_frozen_view_render or args.skip_occluded_rays or args.low_res_blurred_render:
                    # Installed only here: bank collection and the resets above read the cameras in full.
                    from uwlab_tasks.manager_based.manipulation.nist.utils.frozen_view_render import (
                        skip_frozen_view_render,
                    )

                    levers.enter_context(
                        skip_frozen_view_render(
                            env.unwrapped,
                            runner,
                            report_interval=agent.save_interval,
                            skip_occluded=args.skip_occluded_rays,
                            low_res=args.low_res_blurred_render,
                            skip_frozen=args.skip_frozen_view_render,
                        )
                    )
                # Installed only here, as for the render skip: the resets above ran on the stock kernels.
                levers.enter_context(physics_levers(env.unwrapped, args.solver, args.wide_contact_kernel))
                # Each prints its state; a lever that is off leaves the algorithm untouched.
                levers.enter_context(
                    ppo_attention_levers(runner.alg, args.ppo_packed_projections, args.ppo_tiny_attention)
                )
                levers.enter_context(ppo_tf32(runner.alg, args.ppo_tf32))
                runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)
        for model in (runner.alg.actor, runner.alg.critic):
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise RuntimeError("Nonfinite trained parameters")
        print("SGS_TRAINING_COMPLETE finite_parameters=true", flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        if layout["world_size"] > 1:
            # Let torchrun stop peers instead of hanging in collective cleanup.
            os._exit(1)
        raise
    finally:
        env.close()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if args.max_iterations < 1 or args.save_interval < 1:
    raise ValueError("Iterations and save interval must be positive")
# Flags left unset take the task's registered default (the -Optimized tasks register their levers), else stock.
print(resolve_levers(args, gym.spec(args.task).kwargs.get("default_levers")), flush=True)
if args.expandable_segments:
    # The allocator reads this at its first CUDA allocation, which is still ahead.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if int(os.environ.get("WORLD_SIZE", "1")) > 1:
    args.device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
if args.vision_configs:
    degradation = cfg.observations.dino.features.params["degradation"]
    chosen = args.vision_configs.split(",")
    if unknown := set(chosen) - set(degradation["weights"]):
        raise ValueError(f"Unknown vision configs {sorted(unknown)}; choose from {sorted(degradation['weights'])}")
    degradation["weights"] = {name: 1.0 for name in chosen}
    print(f"VISION_CONFIGS {chosen}", flush=True)
dino_features = getattr(getattr(cfg.observations, "dino", None), "features", None)
dino_term = getattr(getattr(dino_features, "func", None), "__name__", None) == "dino_patch_features"
if args.dino_conv_backend:
    if not dino_term:
        raise ValueError(f"--dino_conv_backend: {args.task} has no DINO feature term observations.dino.features")
    dino_features.params["conv_backend"] = args.dino_conv_backend
if not args.dino_fp16_accumulate:
    print("DINO_FP16_ACCUMULATE=false reason=not requested", flush=True)
elif args.collect_only:
    print("DINO_FP16_ACCUMULATE=false reason=--collect_only does not train", flush=True)
elif not dino_term:
    print("DINO_FP16_ACCUMULATE=false reason=the task has no DINO feature term observations.dino.features", flush=True)
else:
    # The term swaps its encoder when it is built, before its first forward; it prints the lever's state itself.
    dino_features.params["fp16_accumulate"] = True
apply_render_levers(cfg, args)
print(f"SGS_COLLISION_CAPACITY triangle_pairs={size_collision_buffers(cfg)}", flush=True)
with launch_simulation(cfg, args):
    main(cfg)
