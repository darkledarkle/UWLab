# Ledger

## Baseline (unmodified task)

These rows come from earlier probes. Round 1 measurements appear below.

| What | Value | Conditions | Evidence |
|---|---|---|---|
| State task, policy step | 142 ms, 14.4k env-steps/s | 3090 Ti, 2,048 envs, random actions, env only, 2026-12-24 | `UWLab-pomdp-lab31/logs/probes/2026-12-24_lab31_solver_sizing/timing/summary.json` |
| State task, physics | 125 to 130 ms of the step | same | same |
| Camera task, policy step | 1,148 ms, 1,784 env-steps/s | 3090 Ti, 2,048 envs, random actions, env only, 2026-12-24 | `.../2026-12-24_lab31_solver_sizing/check_rgb/summary.json` |
| Camera task, physics | 131 ms of the step | same | same |
| Camera task, render / DINO / physics | 417 / 389 / 196 ms | OLDER stack (uwlab-pr51), 3090 Ti, 2,048 envs, 2026-12-24 | `UWLab-pomdp/logs/probes/2026-12-24_vision_reprofile/summary.json` |
| PPO update | 4.1 s per update, 10.6% of an iteration | OLDER stack, same run | same |
| Model | nv 18, dense path; rows p50 99, peak 279; contacts p50 33, peak 82 | 2,048 envs, 600 steps, random actions | `.../2026-12-24_lab31_solver_sizing/measure/measure_random/result.json` |

The earlier probes did not measure kernel attribution or trained-policy timings.

## Changes

| Round | Target | Change | Gate result | Before | After | Kept? | Evidence |
|---|---|---|---|---|---|---|---|

## Round 1b · project-pinned reference

Earlier baseline rows are carried over. New measurements below use GPU 0 for policy steps and physics, GPU 1 for the render-stage trace. Evidence paths are under `logs/probes/2026-12-25_fastpath_round1/`. No optimization was applied.

| Measurement | Status | Mean ± sample SD | Evidence |
|---|---|---:|---|
| STATE policy step, random, 2,048 worlds | Re-measured | 143.54 ± 3.72 ms | `pinned_state/random.json` |
| STATE policy step, trained, 2,048 worlds | New policy rollout | 169.70 ± 1.08 ms | `pinned_state/trained.json` |
| RGB policy step, random, 2,048 worlds | Re-measured | 836.43 ± 13.13 ms | `pinned_rgb/random.json` |
| RGB policy step, trained, 2,048 worlds | New policy rollout | 908.77 ± 9.21 ms | `pinned_rgb/trained.json` |
| STATE physics, random | Re-measured | 131.75 ± 3.32 ms | `pinned_state/random.json` |
| RGB physics, random | Re-measured | 128.44 ± 0.70 ms | `pinned_rgb/random.json` |
| Collision/state step | New | 36.13 ± 0.12 ms | `pinned_physics_full/result.json` |
| Solver inclusive/state step | New | 90.25 ± 1.26 ms | `pinned_physics_full/result.json` |
| Constraint solve/state step | New | 63.09 ± 1.19 ms | `pinned_physics_full/result.json` |
| State step kernel launches, physics / whole policy step | New, post-CUPTI recapture | 10347.0 ± 212.4 / 11184.7 ± 494.4 | Same file |
| Solver iterations per world and substep | New, 245,760 samples | p50 2, p99 9, max 19, cap 100 | Same file |
| RGB render, random | Re-measured | 427.82 ± 0.83 ms | `pinned_rgb/random.json` |
| RGB DINO backbone, random | Re-measured | 210.50 ± 8.14 ms | `pinned_rgb/random.json` |
| Stock PPO update, STATE, GPU 0 | New | 0.176 ± 0.001 s | `pinned_ppo_state/ppo.json` |
| Stock PPO update, RGB, GPU 1 | Re-measured | 3.762 ± 0.006 s | `pinned_ppo_rgb/ppo.json` |
| Same-start reference, 64 RGB worlds × 100 steps | New | Contact pair sets agree 79.81% | `pinned_noise/result.json` |

The native Newton 1.10.0.dev0 diagnostic exited 1 with CUDA 700 on contact conversion. Historical reset-only diagnostic files are retained in the probe directory. ROUND1_REPORT.md documents the full pinned measurements.

## Round 2 · camera render

Fixed-pose diagnostics use 2,048 worlds on GPU 0. Both-view times sum the individual view calls. The rollout timing decision uses separate measurements. Evidence is under `logs/probes/2026-12-25_fastpath_round2/`.

| Candidate or diagnostic | Stock → variant, both views | Gate or reason | Decision | Evidence |
|---|---:|---|---|---|
| 64² strided rays, nearest-neighbor expansion to 128² | 416.82 → 149.12 ms (2.80×) | Archived replay changed 13.35% of side pixels and 13.70% of wrist pixels. Mean image DINO cosine distance 0.07295 / 0.07901. | Proposal only | `attribution/result.json`, `replay/proposals/result.json` |
| Disable shadows | 416.82 → 314.60 ms (1.325×) | Archived replay changed 33.25% of side pixels and 48.27% of wrist pixels. Mean image DINO cosine distance 0.02126 / 0.03058. | Proposal only | `attribution/result.json`, `replay/proposals/result.json` |
| Disable textures | 416.82 → 407.46 ms | Archived replay changed 31 wrist pixels, max error 41, max image DINO distance 0.000592. Side was exact. | Rejected at the zero gate | `attribution/result.json`, `replay/proposals/result.json` |
| SAH mesh BVHs in place of cuBQL | 416.82 → 433.18 ms | Slower. | Rejected diagnostic | `attribution/result.json` |
| View-priority dispatch, 8×4 tiles, 16×4 tiles or 128-thread blocks | 416.82 → 621.93, 435.39, 449.71, 427.09 ms respectively | Stock 8×8 tiling and 64-thread blocks were faster than each tested alternative. | Rejected diagnostics | `attribution/result.json` |
| Skip frozen world/view pairs in the DINO observation and supply full RGB on public read | Rollout render 430.71 ± 3.23 → 344.97 ± 9.30 ms. Plain RGB step 954.32 ± 23.91 → 860.13 ± 26.43 ms. | Zero paired RGB/DINO error, disjoint timing ranges, 300-step actor judge 212/2,048 stock and 214/2,048 fast. | **Kept** | `replay/fast/result.json`, `timing/*/random.json`, `rollout/*/result.json` |
