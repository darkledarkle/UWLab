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

Round 2 measured 416.82 ms for two stock fixed-pose views on GPU 0 at 2,048 worlds. The rows below target different parts of the same fused kernel. Ceilings use the full stock workload so they can be compared with the measured ablations. Actual savings on a renderer that skips frozen views apply only to live rows. The ceilings overlap and cannot be added.

| Rank | Candidate | Measured cost targeted | Stock render ceiling | Evidence |
|---:|---|---:|---:|---|
| 1 | Cull mesh candidates earlier in the wrist view, starting with the fixed camera mount and gripper submeshes. Preserve nearest-hit ties and joint-dependent finger motion. | 150.92 ms wrist closest-shape pass | 1.568× if the entire pass disappeared | 8.67 mesh queries per primary wrist ray, 2.47 side. The wrist's lower quadrants issue 10.96 and 10.77. The fixed mount was tested for every sampled wrist ray and won 2.58%. |
| 2 | Reject shadow queries only where a conservative bound proves the directional light unoccluded. | 102.22 ms marginal shadow cost, both views | 1.325× | 54.46 million shadow rays in the full frame. Turning shadows off changed both images and DINO. |
| 3 | Defer smooth-normal calculation until the final closest shape is known, preserving face ID, barycentrics and interpolation. | About 82.46 ms for normals over closest-shape only, both views | 1.247× | Normal-only render cost 111.72 ms side and 201.26 ms wrist versus 79.60 and 150.92 ms shape-only. The difference also includes changes in kernel specialization and output traffic. |

Evidence under `logs/probes/2026-12-25_fastpath_round2/attribution/` includes `result.json` for ablations and `primary_work/result.json` for sampled ray counters and normals-only timing. The stock renderer uses cuBQL mesh BVHs. The tested SAH rebuild of those meshes slowed both views.

## PPO

RGB measured on GPU 1 at 2,048 worlds and 8,192 samples/minibatch. Denominator is the 3.813 s instrumented stock update. The state comparison uses its own instrumented update and GPU. Sources `pinned_ppo_rgb/ppo.json` and `pinned_ppo_state/ppo.json`.

| Rank | Candidate | Targeted cost | Component ceiling | Evidence |
|---:|---|---:|---:|---|
| 1 | Profile backward by layer, then fuse the largest gradient kernels while checking float32 loss and pre-clip norms. | 2.405 s | 2.709× | Stock backward call. State target 0.086 s, ceiling 1.792×. |
| 2 | Profile actor layers and fuse the most expensive eligible forward operations. | 1.209 s | 1.464× | Actor forward only. State target 0.039 s, ceiling 1.249×. |
| 3 | Reuse minibatch gather buffers with the identical sample permutation. | 0.092 s | 1.025× | Complete minibatch construction. State target 0.006 s, ceiling 1.033×. |

The shared BVH refit took 0.151 ms/frame. Eliminating it entirely would give 1.00037× on render. Two views emit 268.4 MB per frame. At the GPU 0 copy calibration rate of 917.4 GB/s the output-store equivalent is 0.29 ms. The render kernels also perform ray traversal and shading. Measure their actual memory traffic before making a bandwidth-limit claim.

Parity gates are defined in README.md. Use same-step/reference differences for local physics checks and the unmodified task for policy transfer. Keep DINO outside the optimization scope.
