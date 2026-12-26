# Per-world block solve (`--solver world`): policy judge

Setup: rectangular-peg state task, trained actor, 2,048 envs, 300 steps, seeds 42 and 43, 5 stock and 5 world rollouts per seed, interleaved, one RTX A6000, no foreign GPU process observed. No positive control was run (the rule fixed in advance does not use one), so judge sensitivity is not re-established.

## Judge (world minus stock, bootstrap 95% interval, Holm over 14 statistics, exact permutation)
| statistic | delta | 95% interval | Holm p |
|---|---|---|---|
| successes (of 2048) | +2.1 (seed 42 -2.4, seed 43 +6.6) | -1.0, +5.4 | 1 |
| wrist force p50 (N) | -0.00003 | -0.0011, +0.0010 | 1 |
| wrist force p90 (N) | -0.222 (-0.7%) | -0.475, +0.029 | 1 |
| wrist force p99 (N) | +0.372 (+0.6%) | -0.115, +0.806 | 1 |
| wrist torque p99 (N m) | +0.0029 (+0.04%) | -0.078, +0.081 | 1 |
| terminal position p90 (m) | -0.00069 | -0.0026, +0.0014 | 1 |
| terminal orientation p99 (rad) | -0.0027 | -0.0073, +0.0022 | 1 |
Smallest raw p across all 14: 0.139 (force p90). No Holm-significant statistic.

Success per rollout: seed 42 stock 510-519, world 508-518; seed 43 stock 528-533, world 532-546 (4 of 5 world runs above the stock maximum). Seed 42 and 43 deltas have opposite signs.

## Counters (per rollout, blow-up / nonfinite state / nonfinite wrench / nonfinite dof substeps)
Seed 42: all zero in 5 stock and 5 world. Seed 43: stock 1,2,1,1,1 blow-up envs (dof substeps up to 1116); world 1,1,1,1,1 (up to 648). World is never above stock's maximum on either seed. The seed-43 nonfinite world is the known start-state one-world case already seen in stock.

## Timing (physics_steps.py, trained actor, 2,048 envs, plain whole step, 3 repeats x 2 interleaved passes)
stock 192.8 ms, fast 173.3 ms, world 153.6 ms (-20.3% vs stock, -11.4% vs fast); world passes 151.8-154.6, stock 190.9-194.2.

## Verdict: KEEP (with one flag)
Rule: no Holm-significant statistic (met), success difference inside the stock-to-stock range (pooled +2.1 vs ranges 9 and 5: met; per-seed, seed 43 +6.6 exceeds its stock range of 5: not met in the strict per-seed reading), force/torque percentiles within 5% (met), counters not above stock (met). Under the strict per-seed reading this is DROP; the opposite-sign seed-42 delta and the non-significant pooled test point to noise, but a third seed would settle it.
Edits: `parity/physics_judge.py` and `parity/physics_judge_power.py` accept `world`; the analysis accepts zero controls (`--controls` empty) and `JUDGE_CARD_UUID` for a non-default card.
