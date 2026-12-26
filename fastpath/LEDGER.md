# Ledger

## Baseline (unmodified task)

Carried over from earlier probes; round 1 re-measures these on this branch and adds the kernel-level split.

| What | Value | Conditions | Evidence |
|---|---|---|---|
| State task, policy step | 142 ms, 14.4k env-steps/s | 3090 Ti, 2,048 envs, random actions, env only, 2026-12-24 | `UWLab-pomdp-lab31/logs/probes/2026-12-24_lab31_solver_sizing/timing/summary.json` |
| State task, physics | 125 to 130 ms of the step | same | same |
| Camera task, policy step | 1,148 ms, 1,784 env-steps/s | 3090 Ti, 2,048 envs, random actions, env only, 2026-12-24 | `.../2026-12-24_lab31_solver_sizing/check_rgb/summary.json` |
| Camera task, physics | 131 ms of the step | same | same |
| Camera task, render / DINO / physics | 417 / 389 / 196 ms | OLDER stack (uwlab-pr51), 3090 Ti, 2,048 envs, 2026-12-24 | `UWLab-pomdp/logs/probes/2026-12-24_vision_reprofile/summary.json` |
| PPO update | 4.1 s per update, 10.6% of an iteration | OLDER stack, same run | same |
| Model | nv 18, dense path; rows p50 99, peak 279; contacts p50 33, peak 82 | 2,048 envs, 600 steps, random actions | `.../2026-12-24_lab31_solver_sizing/measure/measure_random/result.json` |

Not yet measured: kernel-level trace, collision versus solver split, launch counts, time outside kernels, render
breakdown, anything on the current stack for render and PPO, anything under a trained policy.

## Changes

| Round | Target | Change | Gate result | Before | After | Kept? | Evidence |
|---|---|---|---|---|---|---|---|
