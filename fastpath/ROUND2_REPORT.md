# Round 2 · Rectangular-peg RGB camera rendering

At 2,048 worlds, skipping frozen views reduced render time by 85.74 ms per policy step (19.91%) and whole-step time by 94.19 ms (9.87%). Every consumed pixel and DINO feature in paired replay matched stock. The fast path is selected explicitly with `--renderer fast`. The measurement files below are relative to `logs/probes/2026-12-25_fastpath_round2/`.

## Reference environment

The project's native `uwlab-lab31` environment produced a 146.43 ± 3.60 ms state step with random actions, compared with 143.54 ± 3.72 ms in round one on the same GPU. Newton 1.9.0, Warp 1.20.1+cu12, MuJoCo Warp 4.1.0 and torch 2.11.0+cu128 ran directly. `fastpath/run_env.sh` defaults to the project environment. Select `FASTPATH_ENV=hybrid` for the round-one interpreter and its rsl-rl-lib-extras package. Evidence is in `project_state/random.json`.

## Why the wrist costs more

| Fixed-scene diagnostic | Wrist | Side |
|---|---:|---:|
| Stock 128² RGB, ms | 254.69 | 162.13 |
| Closest shape only, ms | 150.92 | 79.60 |
| Closest hit with normals, ms | 201.26 | 111.72 |
| RGB with shadows disabled, ms | 201.72 | 112.88 |
| RGB with textures disabled, ms | 249.82 | 157.63 |
| Packed output fill only, ms | 0.234 | 0.235 |
| Top-left / top-right / bottom-left / bottom-right crops, ns/pixel | 4.22 / 4.30 / 11.11 / 11.15 | 4.48 / 8.09 / 2.73 / 3.30 |
| Primary rays / misses | 33,554,432 / 8,090 | 33,554,432 / 0 |
| Shadow rays | 26,326,317 | 28,138,470 |
| Mesh queries per primary ray, sampled | 8.67 | 2.47 |
| Robot shape candidates per primary ray, sampled | 6.44 | 0.66 |

The wrist costs 1.57× as much. Turning off shadow rays leaves 88.84 ms of the 92.56 ms gap. Robot geometry accounts for 5.78 of the wrist's 5.90 additional shape candidates per primary ray. The camera mount was tested on every sampled wrist ray and supplied the nearest surface for 2.58%. In the lower wrist quadrants, rays tested about 11 meshes each. One directional light casts shadows. The shared BVH has 163,841 active shapes including one global shape, 67 distinct rigid meshes and 492,153 unique triangles. Counting geometry per instance gives 1,032,251,394 triangles.

The primary-work counter matched stock shape IDs on all 2,097,152 sampled wrist rays and all but four side rays. Shape-ID, normals and RGB timings use separately compiled kernels. Differences include changes in register use and output traffic. Only seven rays hit textured shapes in the full-batch diagnostic. Disabling textures saved 9.36 ms across both views with shadows on and 0.28 ms with shadows off. The fused-kernel measurements do not isolate the latency of those seven fetches. See `attribution/report.md` for all repeats, quadrant costs and definitions.

## Parity

Both renderers received identical scene states and camera poses from 11 round-one steps across 64 worlds. A companion capture supplied missing per-frame appearance and vision state. The paired stock replay established a zero gate. The table gives the largest absolute RGB channel error per pixel and the cosine distance between flattened arrays of task-preprocessed, compiled DINO features.

| Comparison | Images side / wrist | Pixel mean / p99 / max, both views | Pixels differing | DINO mean / p99 / max, both views |
|---|---:|---:|---:|---:|
| Stock vs stock in one process | 704 / 704 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| Fast vs stock, consumed before raw read | 491 / 499 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| Fast vs stock, complete public frame | 704 / 704 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |

All 213 side and 205 wrist frozen images retained the injected fill until a raw read completed the frame. Each view supplied 11,534,336 public pixels. Re-running stock in separate processes changed 83 side pixels (0.000720%, max 115, mean image DINO distance 0.0000105) and zero wrist pixels. Reconstructing the original sparse archive from its packed state and companion appearance differed on 0.01970% of side and 0.08434% of wrist pixels. These are separate checks from paired rendering at identical inputs. See `replay/{stock,fast,proposals}/result.json`.

## Matched rollout timings

Native project environment, random actions, one RTX 3090 Ti, GPU 0, UUID `GPU-89df7924-6b0e-f2d1-b84b-28df43b483af`. The claim tool selected the lowest free card. Two fresh processes per arm ran in stock–fast–fast–stock order. Each ran 12 warm-up steps and three blocks of 10 plain and 10 instrumented steps. Means and sample SDs summarize the six block means per renderer.

| Renderer | Render ms | Whole RGB step ms | Whole-step range ms | Temperature | SM clock |
|---|---:|---:|---:|---:|---:|
| Stock | 430.71 ± 3.23 | 954.32 ± 23.91 | 910.34–978.99 | 85–89 °C | 1,590–1,950 MHz |
| Fast | 344.97 ± 9.30 | 860.13 ± 26.43 | 830.79–904.33 | 85–90 °C | 1,740–1,935 MHz |

All 72 post-reset warm-up and measurement frames in each fast timing process used masked draws for both cameras. The render ranges were 426.75–435.20 ms stock and 333.10–357.31 ms fast. Round one's hybrid random RGB step was 836.43 ms. The native stock reference here was slower, with 297.95 ms in the instrumented DINO scope versus 210.50 ms in round one. The speedups above compare the renderer arms within the native environment. Exact commands are under Round 2 in `fastpath/COMMANDS.md`. Raw repeats are in `timing/{stock_a,fast_a,fast_b,stock_b}/random.json`.

## Proposals and rejected alternatives

Speedups below use full-batch fixed-state render times, including the nearest-neighbor expansion for 64². Pixel errors and image-level DINO distances use all 704 archived images per view.

| Diagnostic | Both-view render ms / speedup | Differing pixels side / wrist | Mean image DINO distance side / wrist | Decision |
|---|---:|---:|---:|---|
| 64² instead of 128² | 149.12 / 2.80× | 13.35% / 13.70% | 0.07295 / 0.07901 | Proposal, failed parity |
| Shadows off | 314.60 / 1.325× | 33.25% / 48.27% | 0.02126 / 0.03058 | Proposal, failed parity |
| Textures off | 407.46 / 1.023× | 0 / 31 pixels | 0 / 0.00000263 | Failed parity, max wrist channel error 41 |
| Frozen rows skipped | 338.57 / 1.231× | 0 / 0 in consumed and complete frames | 0 / 0 | Selected for rollout |
| SAH mesh BVHs, alternate order, tiles or block size | 427.09–621.93 | Sampled pixels matched | See attribution | Slower than stock 416.82 ms |

## Policy judge and decision

**Kept.** The iteration-600 RGB MAP actor completed 300 steps with each renderer in the registered task, using identical initial packed states and bank slots. First-episode success was 214/2,048 (10.45%) fast and 212/2,048 (10.35%) stock. Eleven worlds succeeded only on fast and nine only on stock. The paired difference was +0.10 percentage points, with an approximate 95% interval of −0.33 to +0.53 points. This comparison covers one actor and seed.

Both fast cameras executed 300 masked draws. At steps 1, 50, 100, 150, 200, 250 and 300, all 374,390,784 consumed pixels and all 469,762,048 public pixels matched their same-state stock rerenders. Every action, reward and observation tensor stayed finite on every step. The stock health counters reported zero blowup and sanitized worlds on both arms through step 300. Evidence is in `rollout/{stock,fast}/{result.json,episodes.npz,run.log}`.

## Next three candidates

| Rank | Test | Targeted ms | Optimistic ceiling on the stock 416.82 ms render |
|---:|---|---:|---:|
| 1 | Cache camera-rigid geometry intersections or tighten conservative culling for the wrist mount and gripper | 150.92, entire wrist closest-shape pass | 1.568× |
| 2 | Prove directional-light visibility before issuing shadow rays | 102.22, marginal cost across both views | 1.325× |
| 3 | Defer smooth-normal interpolation to the final closest surface | 82.46, normals-only minus shape-only in both views | 1.247× |

The ceilings overlap and apply to the stock workload. Savings on the kept path apply to live rows. The gate should continue to exercise held features, raw-image requests, rare textured hits and independently initialized scene differences. Install the fast renderer after the initial stock reset and before exposing camera tensor aliases to custom readers.
