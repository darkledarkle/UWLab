# Ranked follow-up candidates

Each ceiling is T/(T−c) for its measured component. It assumes the full targeted cost disappears at fixed workload. Kernel overlap, required output work and parity constraints reduce attainable gains. Evaluate each change independently against the same GPU, world count and starting state.

## Physics

GPU 0, 2,048 worlds, three complete stock graph steps after CUPTI initialization. Denominator is the 143.31 ms profiled physics scope. Source `pinned_physics_full/result.json`. Kernel sums include overlap.

| Rank | Candidate | Targeted cost | Component ceiling | Evidence |
|---:|---|---:|---:|---|
| 1 | Schedule dense constraint-force updates over active rows while retaining the allocated overflow capacity. | 28.097 ms | 1.244× | Instantiated EFC update a9fb3715. Dense launch grid covers 2,304 rows/world. Earlier sizing found p50 99 and peak 279 live rows. |
| 2 | Reduce mesh–SDF candidates entering global contact reduction. Compare solved pairs and wrenches at fixed poses. | 24.488 ms | 1.206× | Global reducer in the warmed physics trace. |
| 3 | Specialize iterative line search for the observed dense 18-DoF system, retaining the selected step and convergence test. | 11.934 ms | 1.091× | Conditional-loop line-search kernel with full profiler coverage. |

## Render

GPU 1, 2,048 worlds, three warmed rollout steps. Denominator is 410.45 ms for both views. Source `pinned_render/result.json`. The frozen-view estimate overlaps the view-specific candidates.

| Rank | Candidate | Targeted cost | Component ceiling | Evidence |
|---:|---|---:|---:|---|
| 1 | Reduce wrist-view intersection and shadow-ray work inside the fused renderer. | 250.701 ms | 2.569× | Wrist-view call, including its cached BVH lookup. |
| 2 | Reduce side-view traversal cost at the same poses. | 159.612 ms | 1.636× | Side-view call, including shared BVH refit. |
| 3 | Gate ray work for frozen world/view pairs when all downstream consumers reuse the preceding frame. | 80.020 ms | 1.242× | 399–401 of 2,048 worlds per view were frozen. Estimate assumes per-world cost is uniform within each view. Verify masks and pixel/feature parity for every consumed frame. |

## PPO

RGB measured on GPU 1 at 2,048 worlds and 8,192 samples/minibatch. Denominator is the 3.813 s instrumented stock update. The state comparison uses its own instrumented update and GPU. Sources `pinned_ppo_rgb/ppo.json` and `pinned_ppo_state/ppo.json`.

| Rank | Candidate | Targeted cost | Component ceiling | Evidence |
|---:|---|---:|---:|---|
| 1 | Profile backward by layer, then fuse the largest gradient kernels while checking float32 loss and pre-clip norms. | 2.405 s | 2.709× | Stock backward call. State target 0.086 s, ceiling 1.792×. |
| 2 | Profile actor layers and fuse the most expensive eligible forward operations. | 1.209 s | 1.464× | Actor forward only. State target 0.039 s, ceiling 1.249×. |
| 3 | Reuse minibatch gather buffers with the identical sample permutation. | 0.092 s | 1.025× | Complete minibatch construction. State target 0.006 s, ceiling 1.033×. |

The shared BVH refit took 0.151 ms/frame. Eliminating it entirely would give 1.00037× on render. Two views emit 268.4 MB per frame. At the GPU 0 copy calibration rate of 917.4 GB/s the output-store equivalent is 0.29 ms. The render kernels also perform ray traversal and shading. Measure their actual memory traffic before making a bandwidth-limit claim.

Parity gates are defined in README.md. Use same-step/reference differences for local physics checks and the unmodified task for policy transfer. Keep DINO outside the optimization scope.
