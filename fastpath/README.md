# Fast path for the POMDP rectangular-peg task

An optimised training path built beside the task, never inside it. The unmodified task defines the work and judges
every result. Format follows `~/research/ref/mmp_sgs_uwlab` (README "five-step recipe", `docs/port_report.md`
sections 5 to 7): every step ends in a number the worker checks itself.

Targets, in the user's order of interest (2026-12-25): physics, camera render, PPO update. The DINO encoder is out of
scope (it already runs compiled).

## Layout

- `reference/` scripts that run inside the unmodified task: export constants, record rollouts, score a policy.
- `bench/` timing scripts. Same GPU, same env count, warmed, at least 3 repeats, report mean and spread.
- `parity/` comparison tools. Each prints one pass/fail line and the numbers behind it.
- `src/` the fast implementations.
- `LEDGER.md` baseline numbers and one row per attempted change, kept or dropped.
- `BACKLOG.md` ranked candidates with the measurement that motivates each.

## The loop

1. **Reference.** Read every constant from the live task and record rollouts (states, actions, contacts, wrist
   force/torque, camera poses, images, PPO batches). Nothing is copied by hand from a config.
2. **Parity.** A fast component is compared with the recording before it is timed.
3. **Transfer.** One policy, identical starts, both paths. Outcome differences locate physics differences.
4. **Optimise.** One measured change per round. It is kept only if it passes its gate and its gain is outside the
   repeat-to-repeat spread. Dropped changes get a ledger row too.
5. **Judge.** The unmodified task decides every result.

## Gates

| Target | Parity gate | Judge |
|---|---|---|
| Physics | Single-step replay of recorded rollouts: report max and p99 error for joint position and velocity, peg pose, and wrist force/torque. Then same-start transfer of one policy in both paths. | Success rate in the unmodified task, 2,048 episodes |
| Render | Recorded camera poses and scene states in, images out: per-pixel error against the current renderer, and cosine similarity of the DINO features of both images. | Success of an existing camera policy in the unmodified task fed by the new renderer |
| PPO update | Same batch and seed in: losses and gradient norms against rsl_rl at float32. | Learning curve against the stock update on a short run (needs approval, see rules) |

Numeric thresholds are set from the measured noise floor of the reference against itself (two reference runs from
the same starts), not chosen in advance.

## Rules for workers

- New code lives under `fastpath/` only. Do not edit task configs, `nist/utils/training.py`, or any file a
  production run loads. The in-stack variant of an idea is proposed in the report, not applied.
- One change per round. A round ends with: the numbers, a ledger row, and the next three candidates ranked by expected
  gain with the measurement behind each estimate.
- "Nothing left to improve" is not a result. If a target is at its measured limit, show the limit estimate (work
  counted against device throughput) and move to the next largest measured cost.
- Speed claims are for the same GPU and env count as the baseline row they are compared with.
- Local GPU only through `tools/gpu-claim`, one GPU at a time, benchmarks short. No Slurm, no other machine, and no
  training run meant to produce a policy without the supervising session's go-ahead.
- Workers do not commit. The supervising session reviews, re-runs one headline number, and commits.
- Look APIs up in the installed Warp, Newton and mujoco_warp sources instead of relying on memory.
- Reference stack: Newton 1.9.0, Warp 1.20.1, MuJoCo Warp 4.1.0 (the `uwlab-lab31` project env; `source
  fastpath/run_env.sh`). `FASTPATH_ENV=hybrid source fastpath/run_env.sh` selects the round-one interpreter. Newton 1.10.0.dev0 from the stock `isaaclab-3.1` env crashes the 2,048-env peg step with
  CUDA error 700 and is not a reference.
- Default vehicle is Warp kernels on that stack (starfish's driver stops at CUDA 12.6; the reference repo's C++ build
  wants CUDA 13). A C++/CUDA path is a proposal for the supervisor, with the measured gap that justifies it.
- Count kernel launches only on a graph recaptured after CUPTI initialisation; a graph captured earlier hides the
  conditional solver loop (40 against about 600 launches per step in round 1).
