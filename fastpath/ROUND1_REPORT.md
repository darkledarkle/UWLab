# Rectangular peg reference baseline · round 1b

Project-pinned Newton 1.9.0 and Warp 1.20.1+cu12 ran the full state and RGB tasks at 2,048 worlds in the isaaclab-3.1 interpreter. The read-only donor supplies those two packages. Isaac Lab release 6f9efb557, worktree a7b7521, MuJoCo Warp 4.1.0, torch 2.11.0+cu128, rsl-rl-lib-extras 6.1.0.0. Raw paths below are relative to `logs/probes/2026-12-25_fastpath_round1/`. All processes used gpu-claim on starfish. Policy-step and physics timings used GPU 0, RTX 3090 Ti ending 43b483af. The render-stage trace used GPU 1 ending 41b45d199. PPO and recorder sections identify their devices.

## Policy step

Milliseconds, mean ± sample SD of three warmed repeat blocks. Each cell uses the full 2,048-world batch. Plain is uninstrumented wall time. The exclusive columns sum to the synchronized instrumented wall time. Random actions were precomputed. Reset includes the reset handler and sim.forward. Each row’s JSON contains repeat samples, min/max, temperature and SM clock.

| Task and action source | Plain | Instrumented | Physics | Render | DINO | Other observations | Reset | Actor | Other | GPU conditions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| state random | 143.54 ± 3.72 | 146.20 ± 3.07 | 131.75 ± 3.32 | — | — | 1.05 ± 0.00 | 7.24 ± 0.05 | 0 | 6.15 ± 0.30 | 67–72 °C, 1995–2010 MHz |
| state trained | 169.70 ± 1.08 | 172.49 ± 1.73 | 157.71 ± 1.53 | — | — | 1.05 ± 0.01 | 7.24 ± 0.13 | 0.38 ± 0.00 | 6.11 ± 0.15 | 73–78 °C, 1980–1995 MHz |
| rgb random | 836.43 ± 13.13 | 843.69 ± 10.27 | 128.44 ± 0.70 | 427.82 ± 0.83 | 210.50 ± 8.14 | 51.91 ± 0.87 | 16.92 ± 0.08 | 0 | 8.09 ± 0.20 | 86–89 °C, 1740–1890 MHz |
| rgb trained | 908.77 ± 9.21 | 917.79 ± 10.62 | 161.90 ± 0.17 | 446.17 ± 3.83 | 222.65 ± 8.39 | 52.53 ± 0.34 | 17.68 ± 0.09 | 8.46 ± 0.15 | 8.39 ± 0.06 | 88–90 °C, 1575–1710 MHz |

Plain min–max across blocks was 140.07–147.47 ms state random, 168.50–170.60 ms state trained, 822.14–847.97 ms RGB random and 900.23–918.52 ms RGB trained. Instrumentation added 0.87–1.86% to the mean across the four arms. A fresh final-harness run on the same GPU measured 146.14 ± 3.02 ms random and 172.13 ± 0.76 ms trained at 75–84 °C. See `pinned_state_verify/{random,trained}.json`.

State used 20 warm-up steps and 20 steps/block. RGB used 12 and 10. The two checkpoints loaded strictly, state `pomdp-base-pointcloud-peg61g-s42_eval/model_3200.pt`; RGB `2026-12-25_latent_vs_vision_config/ckpt/model_600.pt`. See `pinned_state/{random,trained}.json` and `pinned_rgb/{random,trained}.json` for checkpoint hashes and all samples.

The stock health counter recorded three blowup-world events by policy step 100 and four cumulatively by step 200 in the state benchmark. The normal task reset handling remained active. Diagnostic snapshots are under `pinned_state/physics/`.

Random state is +1.54 ms relative to the carried 142 ms. Random RGB is -311.57 ms relative to 1,148 ms. Historical lab31 logged 131.41 ms RGB physics and included per-substep buffer tracking and per-step scalar readbacks. The older 417/389/196 ms render/DINO/physics split came from the clean RGB policy on another stack. Camera workload, seed, clocks and instrumentation differ. The historical data do not isolate the cause of the change.

## Physics and profiler coverage

Five simulation ticks contain ten collision passes and forty 1.25 ms solver substeps. External CUDA events bracketed the stock collision and solver methods in a recaptured graph. Per policy step, collision took **36.13 ± 0.12 ms** and inclusive solver work took **90.25 ± 1.26 ms**. The latter includes constraint construction 6.66 ± 0.08 ms, constraint solve 63.09 ± 1.19 ms and remaining solver work 20.50 ± 0.00 ms. These are device intervals. The full physics wall scope also includes callbacks, state handling and synchronization. Phase repeats ran at 77–78 °C, 1980 MHz. See `pinned_physics_full/result.json`.

Copied live `mjw_data.solver_niter` immediately after each solver substep, across 245,760 world-substeps. Mean 2.65, median 2, p99 9, maximum 19, cap 100, cap hits 0. Across all 40 substeps a world used 105.9 iterations per policy step on average. Batch-wide execution continued until the slowest world in each substep finished.

| CUPTI scope and graph capture order | Launches/step | Kernel sum ms | Kernel union ms | Wall outside recorded kernels ms | Synchronized scope ms |
|---|---:|---:|---:|---:|---:|
| Stock physics, captured before CUPTI | 4,650.00 | 81.77 | 74.86 | 58.22 | 133.08 |
| Stock physics, recaptured after CUPTI | 10,347.00 | 139.50 | 130.18 | 13.13 | 143.31 |
| Whole state step, recaptured after CUPTI | 11,184.67 | 141.58 | 132.27 | 25.29 | 157.56 |
| Solver counters and events, physics | 10,138.00 | 136.51 | 128.23 | 14.94 | 143.17 |
| Graph disabled, physics | 9,833.33 | 137.58 | 134.59 | 131.63 | 266.22 |

The original captured graph reported 40 terminal `_solve_done` launches per step. After CUPTI initialization and stock graph recapture, three steps reported 619, 606, 581. In three separate marked replays CUPTI reported 587, 582, 580, exactly the respective sums of the forty live substep world maxima. Union plus outside-kernel time was 143.47 / 143.08 / 142.96 ms versus an independent synchronized stopwatch of 143.37 / 142.98 / 142.85 ms on those same steps. Kernel sums include stream overlap. Outside-kernel time includes transfers, host work, instrumentation and gaps. The original capture undercounts conditional work. Eager physics independently exposed the loop body, with much higher host overhead (`pinned_eager/result.json`).

Top 15 physics kernels per policy step, after CUPTI initialization, three unmarked repeats at 75–76 °C, 1980 MHz. Names are shortened here. The raw JSON retains instantiated symbols, calls and spread.

| Kernel | Mean ms | Kernel | Mean ms |
|---|---:|---|---:|
| 1. constraint EFC update a9fb3715 | 28.097 | 9. articulation FK | 3.177 |
| 2. mesh–SDF contact reduction | 24.488 | 10. dense contact Jacobian | 2.643 |
| 3. iterative line search | 11.934 | 11. mass-matrix multiply | 2.619 |
| 4. mesh triangle contact reduction | 6.065 | 12. Newton contact conversion | 2.274 |
| 5. gradient Cholesky | 5.293 | 13. constraint EFC update 514567f2 | 2.066 |
| 6. GJK distance | 5.174 | 14. dense JᵀDAJ | 1.633 |
| 7. incremental Hessian | 4.271 | 15. solver convergence check | 1.568 |
| 8. dense constraint force init | 3.792 |  | |

## RGB render during rollout

Two 128 × 128 views across 2,048 worlds. Three post-warm-up policy steps on GPU 1 at 58–61 °C, 1980–2010 MHz. Values below are synchronized wall ms, mean ± SD. Per-view rendering includes its BVH lookup or refit. Evidence in `pinned_render/result.json`.

| Both views | Side view | Wrist view | Side / wrist preparation | Shared scene sync | BVH refit / cached lookup | Publish |
|---:|---:|---:|---:|---:|---:|---:|
| 410.45 ± 0.20 | 159.61 ± 0.08 | 250.70 ± 0.15 | 0.176 / 0.158 | 0.023 ± 0.001 | 0.151 / 0.007 | 0.016 ± 0.003 |

Each frame refreshed the camera transforms and scene state. The first view refit the shared shape BVH and the second reused it. Pose buffers, ray fields, shape-source table, color buffers and graph identities stayed stable through every sampled frame. The renderer reuses its resident mesh/material data. On the three plain frames 399–401 of 2,048 worlds per view reused frozen features. All views still rendered. The three render traces contained 7 launches/frame, 410.02 ms of kernel union and 0.42 ms outside recorded kernels. The render scopes recorded no host-device uploads. At the earlier GPU 0 copy rate of 917.4 GB/s, 268.4 MB of RGBA writes correspond to 0.29 ms. Output traffic alone cannot explain the hundreds of ms spent in the two fused ray kernels.

## Stock PPO update

One real rollout of 32 transitions × 2,048 worlds per variant. Each update restores its original weights, optimizer, rollout and RNG. After one warm-up, three plain and three instrumented updates alternated. Both used five epochs. RGB used eight minibatches to match the historical comparison and stock PPO with the registered models, omitting the registered auxiliary return-head loss. State used its registered four minibatches. No policy checkpoints were produced.

| Task | Plain s | Instrumented s | Actor + critic forward s | Backward s | Minibatch construction s | Other s | GPU and conditions |
|---|---:|---:|---:|---:|---:|---:|---|
| state | 0.176 ± 0.001 | 0.194 ± 0.007 | 0.075 ± 0.001 | 0.086 ± 0.002 | 0.006 ± 0.001 | 0.027 ± 0.004 | 0, 79–82 °C, 1965–1980 MHz |
| rgb | 3.762 ± 0.006 | 3.813 ± 0.012 | 1.246 ± 0.004 | 2.405 ± 0.006 | 0.092 ± 0.000 | 0.070 ± 0.002 | 1, 67–73 °C, 1980–1995 MHz |

Forward splits into 0.039/0.037 s actor/critic for state and 1.209/0.037 s for RGB. Optimizer work, included in other, took 0.007/0.023 s for state/RGB. Plain repeat ranges were 0.1753–0.1772 s state and 3.7559–3.7673 s RGB. Historical clean RGB measured 4.08 s instrumented. Source `pinned_ppo_{state,rgb}/ppo.json` includes every update, losses, pre-clip gradient norms and precision settings.

## Reference recording and noise floor

Two fresh GPU 0 processes restored 64 worlds from the 4,096-state bank (seed 42) and played 100 fixed random actions (CPU generator seed 123). The packed initial states, bank slots and actions matched exactly. Recording the complete 64-world task keeps the archive small and preserves all within-world contacts. Each capture exports all 100 transitions and post-solver contact sets, wrist force/torque and both camera poses, plus 11 native RGB/DINO frames from four worlds. Each rollout archive is about 9.9 MiB. `pinned_ref_a/` and `pinned_ref_c/` contain the model constants and recordings. GPU conditions at completion were 73–77 °C, 1980 MHz.

Live export contains 2,083 array fields and 900 scalars, including physical properties, contact settings, inertias, solver options, controller gains, geometry, camera intrinsics and 50 ms control period. Per-step physical endpoints and contacts are captured before automatic reset. The policy-visible state and observations are captured after env.step returns. The raw comparison also reports each field per step, matched contact-point and net pair wrenches, and a first-episode-only breakdown.

| Quantity, all captured steps | Max absolute | p99 absolute | Mean absolute |
|---|---:|---:|---:|
| Joint position (rad) | 3.6324 | 0.48647 | 0.011847 |
| Joint velocity (rad/s) | 0.84074 | 0.14353 | 0.0043429 |
| Peg position (m) | 0.87902 | 0.18852 | 0.0079364 |
| Peg quaternion components | 1.4097 | 1.1855 | 0.094186 |
| Peg linear velocity (m/s) | 4.7034 | 0.062062 | 0.0077701 |
| Peg angular velocity (rad/s) | 440.89 | 9.4949 | 0.6069 |
| Wrist force (N) | 129.32 | 2.8853 | 0.15355 |
| Wrist torque (N·m) | 13.442 | 0.19644 | 0.013776 |
| Side camera position (m) | 0.035684 | 0 | 2.3804e-05 |
| Side camera quaternion components | 0.010481 | 0 | 9.0064e-06 |
| Wrist camera position (m) | 0.30662 | 0.16578 | 0.0034161 |
| Wrist camera quaternion components | 1.289 | 0.47135 | 0.012338 |
| Contact count per world | 25 | 13 | 2.0508 |
| Matched contact force (N) | 1.8174e+05 | 74.169 | 267.09 |
| Side / wrist RGB (8-bit) | 164 / 195 | 0 / 1 | 0.024044 / 0.14514 |
| DINO feature cosine distance | 0.28695 | 0.12103 | 0.027236 |

Contact counts agreed in 32.11% of world-steps, unordered geom-pair sets in 79.81%. Mean pair-set Jaccard 0.8678. Matched contact errors exclude 27,081 unmatched points, which are counted separately. The table below excludes worlds that reset in either reference by that step. Full tables, including all-world per-step growth, are in `pinned_noise/result.json` and `pinned_noise/table.md`.

| Step | Worlds still in first episode | Joint position p99 (rad) | Peg position p99 (m) | Wrist force p99 (N) | Pair sets equal, all worlds |
|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 6.6739e-05 | 5.722e-06 | 0.26491 | 100.00% |
| 10 | 61 | 0.019339 | 0.029566 | 1.9199 | 78.12% |
| 25 | 61 | 0.0038588 | 0.074909 | 0.90731 | 78.12% |
| 50 | 61 | 0.0032643 | 0.074892 | 0.21553 | 78.12% |
| 100 | 61 | 0.0043254 | 0.087206 | 0.030849 | 81.25% |

A third 100-step recording on GPU 1 provided the cross-device comparison. Bank starts and actions matched. World-step pair-set agreement was 75.02%, with joint-position p99 0.06842 rad. See `pinned_ref_b/` and `pinned_noise_cross/result.json`. Long-horizon differences include amplification through contact and reset decisions. Use the first-step row for matched-start local checks. A single pair of rollouts per GPU pairing gives an empirical floor with limited tail precision.

The complete **65,536-transition state PPO parity batch** is `pinned_ppo_full/ppo.pt` (52.1 MiB). It includes every observation, action, old distribution parameter/log probability, reward, done, value, return and advantage, initial weights/optimizer and update RNG. Point-cloud storage uses live poses plus exact bit corrections and checks the original SHA-256 on decode. The separately launched replay on GPU 1 reproduced all three losses and all 40 pre-clip gradient norms exactly. Losses and norms are in `pinned_ppo_full/ppo.json` and `pinned_ppo_full_replay/ppo.json`.

Two independent 64-world × 32-step state rollouts additionally measure collection noise. Max relative differences were 0.0233% value loss, 0.5333% surrogate, 0.0019% entropy, 1.420% actor norm and 5.697% critic norm. Replaying the identical compact reference batch returned zero relative error for every loss and gradient norm. See `pinned_ppo_{a,b,replay}/` and the PPO section in `pinned_noise/table.md`.

## Ranked candidates and maximum component speedups

| Rank | Physics | Render | Stock RGB PPO |
|---:|---|---|---|
| 1 | Active constraint rows, 28.097 ms, ≤1.244× | Wrist traversal and shading, 250.701 ms, ≤2.569× | Backward kernels, 2.405 s, ≤2.709× |
| 2 | Mesh–SDF contact reduction, 24.488 ms, ≤1.206× | Side traversal and shading, 159.612 ms, ≤1.636× | Actor forward fusion, 1.209 s, ≤1.464× |
| 3 | Dense line search, 11.934 ms, ≤1.091× | Skip frozen views, estimated, 80.020 ms, ≤1.242× | Minibatch gather reuse, 0.092 s, ≤1.025× |

Ceilings assume eliminating the targeted work in the corresponding measured physics scope, render call or stock RGB update. Frozen-view cost assumes uniform cost within each view. BACKLOG.md gives the evidence and parity checks for each candidate.

## Newton 1.10.0.dev0 diagnostic

The stock isaaclab-3.1 Newton 1.10.0.dev0 / Warp 1.20.0+cu12 failed on the first synchronized physics step at 2,048 worlds, exit 1. Graph-off reproduced it. Exact exception from `smoke/n2048.log` and `graph_off/failure.json`:

`RuntimeError: Error launching kernel: convert_newton_contacts_to_mjwarp_kernel on device cuda:0: Warp CUDA error 700: an illegal memory access was encountered (in function wp_cuda_launch_kernel, /builds/omniverse/warp/warp/native/warp.cu:6176)`

Two harness retries on the pinned stack are recorded separately. RGB’s second-arm reset initially exited 1 with `RuntimeError: Inplace update to inference tensor outside InferenceMode is not allowed.` Extending the benchmark inference context across both resets fixed the run. Standalone PPO replay initially exited 1 with `AttributeError: 'NoneType' object has no attribute 'get_device'` before Warp initialization. The replay entry point now initializes Warp. See `pinned_rgb_first/run.log` and `pinned_ppo_replay_first/run.log`.
