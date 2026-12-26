# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate trained policies on a fixed, uniform list of (reset state, vision config) cells.

Every (reset family, vision config) group gets ``--episodes_per_group`` episodes. The list depends only on the reset
bank and ``--design_seed``, so every checkpoint and action mode runs the same cells. Each episode runs once, from its
reset to its termination or time-out, and its success is the ``success`` termination term at that reset: what the
training sampler records. The reset sampler is built without success-guided sampling and never records an outcome,
and the checkpoint's sampler state is not loaded.

    python scripts_v2/nist/eval.py --task UW-Rectangular-Peg-Insert-Ur7e-Pomdp-RGB-v0 --num_envs 2048 \
        --reset_bank <bank dir or file> --checkpoint A=<model.pt> --checkpoint B=<model.pt> \
        --episodes_per_group 500 --output logs/eval/<name> --viz none --device cuda:0
"""

import argparse
import csv
import hashlib
import json
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="UW-Rectangular-Peg-Insert-Ur7e-Pomdp-RGB-v0")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--seed", type=int, default=42, help="Environment seed; torch is reseeded with it for each pass")
parser.add_argument("--design_seed", type=int, default=0, help="Seed of the list of cells")
parser.add_argument("--episodes_per_group", type=int, default=500)
parser.add_argument("--reset_bank", type=Path, required=True, help="reset_bank.pt, or a bank folder (rank_0 is used)")
parser.add_argument("--checkpoint", action="append", required=True, help="label=path; repeat for more checkpoints")
parser.add_argument("--modes", default="stochastic,deterministic", help="Action modes: sampled and/or mean actions")
parser.add_argument("--output", type=Path, required=True)
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from rsl_rl.runners import OnPolicyRunner

import uwlab_tasks  # noqa: F401
from uwlab_tasks.manager_based.manipulation.nist.utils.training import size_collision_buffers
from uwlab_tasks.manager_based.manipulation.nist.utils.uniform_eval import (
    CellSchedule,
    design_sha256,
    markdown_table,
    summarize,
    uniform_design,
)

MODES = {"stochastic": True, "deterministic": False}


def _training_groups(infos: dict | None, family_names: list[str]) -> dict:
    """What the checkpoint carries from training: curriculum values and rank 0's recent success per group."""
    curriculum = (infos or {}).get("env_curriculum") or {}
    report = {"keys": sorted(curriculum), "gravity_frac": curriculum.get("gravity_frac")}
    table = (curriculum.get("sgs_cells") or {}).get(0)
    if table:
        counts, configs = table["counts"], table.get("configs") or [""]
        visits = counts["group_visits"].float().cpu().view(len(family_names), -1)
        rate = (counts["group_successes"].float().cpu().view(len(family_names), -1) / visits.clamp_min(1e-9)).tolist()
        report["sgs_estimator"] = table.get("estimator", "table")
        report["sgs_cells_visited_frac"] = float((counts["visits"] > 0).float().mean())
        report["sgs_group_success_rank0"] = {
            family: dict(zip(configs, rate[f])) for f, family in enumerate(family_names)
        }
    return report


def main(cfg):
    modes = args.modes.split(",")
    if unknown := set(modes) - set(MODES):
        raise ValueError(f"Unknown action modes {sorted(unknown)}")
    checkpoints = [(item.split("=", 1)[0], Path(item.split("=", 1)[1]).resolve()) for item in args.checkpoint]
    args.output.mkdir(parents=True, exist_ok=True)
    cfg.seed = args.seed
    params = cfg.events.reset_positioning.params
    bank = args.reset_bank.resolve()
    if bank.is_dir():
        bank = bank / "rank_0" / "reset_bank.pt"
    metadata = json.loads(bank.with_suffix(bank.suffix + ".json").read_text())
    bank_task = gym.spec(args.task).kwargs.get("reset_bank_task", args.task)
    if metadata["task"] not in (args.task, bank_task):
        raise ValueError(f"Reset bank is for {metadata['task']}, not {args.task}")
    bank_sha = hashlib.sha256(bank.read_bytes()).hexdigest()
    if metadata["sha256"] != bank_sha:
        raise ValueError("Reset bank checksum does not match its manifest")
    params.update(buffer_size=metadata["size"], precollect_load_path=str(bank), sgs=False, sgs_estimator="table")
    cfg.physics_evidence_dir = str(args.output / "physics")

    env = gym.make(args.task, cfg=cfg)
    try:
        base = env.unwrapped
        accumulator = base.event_manager.get_term_cfg("reset_positioning").func
        wrapped = RslRlVecEnvWrapper(env)  # resets every environment: the bank is loaded from here on
        families, configs = list(accumulator.names), list(accumulator.config_names) or [""]
        tags = accumulator.buffer.tags[: accumulator.buffer_size]
        cells = uniform_design(tags, len(families), len(configs), args.episodes_per_group, args.design_seed)
        schedule = CellSchedule(accumulator, cells, success_term=params.get("success_term", "success"))
        schedule.install()
        term_names = list(base.termination_manager.active_terms)
        curriculum_terms = list(base.curriculum_manager.active_terms)
        gravity = base.event_manager.get_term_cfg("variable_gravity").params.get("gravity_distribution_params")
        conditions = {
            "task": args.task,
            "num_envs": base.num_envs,
            "env_seed": args.seed,
            "design_seed": args.design_seed,
            "design_sha256": design_sha256(cells),
            "episodes_per_group": args.episodes_per_group,
            "design_episodes": len(cells),
            "reset_bank": str(bank),
            "reset_bank_sha256": bank_sha,
            "max_episode_length": int(base.max_episode_length),
            "active_curriculum_terms": curriculum_terms,
            "gravity_distribution_params": gravity,
            "sgs": bool(accumulator.sgs),
            "termination_terms": term_names,
        }
        print("EVAL_CONDITIONS " + json.dumps(conditions), flush=True)
        (args.output / "conditions.json").write_text(json.dumps(conditions, indent=2) + "\n")
        torch.save({"cells": cells.cpu(), "tags": tags.cpu(), "families": families, "configs": configs},
                   args.output / "design.pt")

        agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
        agent.logger = "tensorboard"
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=cfg.sim.device)
        # Episodes are counted until every listed one has ended; this only stops a run that cannot end.
        step_limit = (len(cells) // base.num_envs + 3) * int(base.max_episode_length) * 2
        rows, tables = [], []
        for label, path in checkpoints:
            # The plain loader: the checkpoint's sampler table and curriculum values are reported, not restored.
            infos = OnPolicyRunner.load(runner, str(path), map_location=cfg.sim.device)
            training = _training_groups(infos, families)
            iteration = runner.current_learning_iteration
            actor = runner.get_inference_policy(device=cfg.sim.device)
            for mode in modes:
                torch.manual_seed(args.seed)
                schedule.start(term_names)
                steps, began = 0, time.time()
                with torch.inference_mode():
                    obs, _ = wrapped.reset()
                    while not schedule.done:
                        actions = actor(obs.to(cfg.sim.device), stochastic_output=MODES[mode])
                        obs, _, _, _ = wrapped.step(actions.to(base.device))
                        steps += 1
                        if steps % 100 == 0:
                            rate = steps * base.num_envs / (time.time() - began)
                            print(f"EVAL_PROGRESS {label} {mode} step={steps} finished={schedule.num_finished}"
                                  f"/{len(cells)} env_steps_per_s={rate:.0f}", flush=True)
                        if steps > step_limit:
                            raise RuntimeError(f"{label} {mode}: listed episodes did not end in {step_limit} steps")
                summary = summarize(cells, tags, schedule.success, families, configs)
                # Read back from the episodes that ran: counts per group and how they ended.
                ended = schedule.terms.cpu()
                result = {
                    "label": label,
                    "checkpoint": str(path),
                    "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "iteration": iteration,
                    "mode": mode,
                    "env_steps": steps * base.num_envs,
                    "seconds": time.time() - began,
                    "mean_episode_steps": float(schedule.length.float().mean()),
                    "ended_by": {name: int(ended[:, i].sum()) for i, name in enumerate(term_names)},
                    "ended_by_no_term": int((~ended.any(1)).sum()),
                    "training": training,
                    "conditions": conditions,
                    **summary,
                }
                name = f"{label}_{mode}"
                (args.output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
                torch.save({"success": schedule.success.cpu(), "length": schedule.length.cpu(), "terms": ended,
                            "term_names": term_names}, args.output / f"{name}_episodes.pt")
                tables.append(markdown_table(summary, f"{label} (iteration {iteration}), {mode} actions"))
                for family, by_config in summary["groups"].items():
                    for config, r in by_config.items():
                        rows.append([label, iteration, mode, family, config, r["episodes"], r["successes"],
                                     f"{r['success']:.4f}", f"{r['ci95'][0]:.4f}", f"{r['ci95'][1]:.4f}"])
                with open(args.output / "groups.csv", "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["label", "iteration", "mode", "family", "config", "episodes", "successes",
                                     "success", "ci95_low", "ci95_high"])
                    writer.writerows(rows)
                (args.output / "tables.md").write_text("\n".join(tables))
                print(f"EVAL_RESULT {name} iteration={iteration} overall={summary['overall']['success']:.4f}"
                      f" episodes={summary['overall']['episodes']} seconds={result['seconds']:.0f}", flush=True)
        print("EVAL_COMPLETE", flush=True)
    finally:
        env.close()


cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
print(f"SGS_COLLISION_CAPACITY triangle_pairs={size_collision_buffers(cfg)}", flush=True)
with launch_simulation(cfg, args):
    main(cfg)
