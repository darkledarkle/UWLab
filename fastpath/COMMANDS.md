# Round 1 commands

Run from the worktree in a fresh Bash shell. The claim tool selects the lowest free GPU. Run commands serially. Keep the GPU UUID fixed for comparisons. The paths below name the original measurement directories. Use a fresh output directory to preserve those measurements.

```bash
cd ~/research/wt/fastpath-01-loop-harness
df -h /
export FASTPATH_ENV=hybrid
source fastpath/run_env.sh
claim=~/research/agent-knowledge/tools/gpu-claim
out=logs/probes/2026-12-25_fastpath_round1
state=UW-Rectangular-Peg-Insert-Ur7e-Pomdp-v0
rgb=UW-Rectangular-Peg-Insert-Ur7e-Pomdp-RGB-v0
state_model=~/research/UWLab-pomdp/logs/nist/pomdp-base-pointcloud-peg61g-s42_eval/model_3200.pt
rgb_model=~/research/UWLab-pomdp-lab31/logs/probes/2026-12-25_latent_vs_vision_config/ckpt/model_600.pt
```

The interpreter comes from `isaaclab-3.1`. The worktree supplies all four UWLab packages. The default source path includes the lab31 Isaac Lab 3.1 release modules required to register the camera task. The launcher checks the worktree import. Both task variants share the 4,096-state reset bank. Its SHA-256 is `87fa0ecfe703fd9a959e625ce1f206d35626de7130bc8faaced806f5778f4648`. The source worktrees and bank are read-only inputs.

## Project-pinned reference

The default launcher uses the isaaclab-3.1 interpreter with Newton 1.9.0 and Warp 1.20.1+cu12 from the read-only donor packages. All probes below run serially. For an exact repeat in a fresh output tree, set `out` to that tree after the setup above. The original measurement directory for each invocation also contains its stdout/stderr in `run.log` and process status in `exit.txt`.

```bash
export PYTHONUNBUFFERED=1
"$claim" python fastpath/bench/steps.py --device 'cuda:{GPU}' --viz none --num_envs 2048 --checkpoint "$state_model" --out "$out/pinned_state"
"$claim" python fastpath/bench/trace.py --device 'cuda:{GPU}' --viz none --num_envs 2048 --graph-off --warmup 4 --repeats 3 --out "$out/pinned_eager"
"$claim" python fastpath/bench/trace.py --device 'cuda:{GPU}' --viz none --num_envs 2048 --warmup 4 --repeats 3 --out "$out/pinned_physics_full"
"$claim" python fastpath/bench/steps.py --device 'cuda:{GPU}' --viz none --task "$rgb" --num_envs 2048 --warmup 12 --steps 10 --repeats 3 --checkpoint "$rgb_model" --out "$out/pinned_rgb"
"$claim" python fastpath/bench/trace.py --device 'cuda:{GPU}' --viz none --task "$rgb" --num_envs 2048 --warmup 6 --repeats 3 --out "$out/pinned_render"
"$claim" python fastpath/bench/ppo.py --device 'cuda:{GPU}' --viz none --num_envs 2048 --out "$out/pinned_ppo_state"
"$claim" python fastpath/bench/ppo.py --device 'cuda:{GPU}' --viz none --task "$rgb" --num_envs 2048 --num_mini_batches 8 --out "$out/pinned_ppo_rgb"
for run in a b; do
    "$claim" python fastpath/bench/ppo.py --device 'cuda:{GPU}' --viz none --num_envs 64 --record --out "$out/pinned_ppo_$run"
done
"$claim" python fastpath/bench/ppo.py --device 'cuda:{GPU}' --viz none --num_envs 64 --replay "$out/pinned_ppo_a/ppo.pt" --out "$out/pinned_ppo_replay"
"$claim" python fastpath/bench/ppo.py --device 'cuda:{GPU}' --viz none --num_envs 2048 --compact-record --out "$out/pinned_ppo_full"
"$claim" python fastpath/bench/ppo.py --device 'cuda:{GPU}' --viz none --num_envs 2048 --replay "$out/pinned_ppo_full/ppo.pt" --out "$out/pinned_ppo_full_replay"
for run in a b c; do
    "$claim" python fastpath/reference/record.py --device 'cuda:{GPU}' --viz none --task "$rgb" --num_envs 64 --steps 100 --out "$out/pinned_ref_$run"
done
python fastpath/parity/noise_floor.py "$out/pinned_ref_a" "$out/pinned_ref_b" --ppo-first "$out/pinned_ppo_a" --ppo-second "$out/pinned_ppo_b" --ppo-replay "$out/pinned_ppo_replay" --out "$out/pinned_noise_cross"
python fastpath/parity/noise_floor.py "$out/pinned_ref_a" "$out/pinned_ref_c" --ppo-first "$out/pinned_ppo_a" --ppo-second "$out/pinned_ppo_b" --ppo-replay "$out/pinned_ppo_replay" --out "$out/pinned_noise"
```

In this measurement a and c were on GPU 0 and b was on GPU 1. For a fresh run use the recorded GPU UUIDs to select the same-device and cross-device pairs.

The independent final state check used the state benchmark command above with `--out "$out/pinned_state_verify"`. The standalone full-size PPO replay decodes every observation and checks the point-cloud digest before running the stock update. The 64-world parity bundles remain directly readable with `torch.load`.

The first graph-on pass (`pinned_physics`) used the same command as `pinned_physics_full` before the three-repeat coverage diagnostics were added. The graph-off switch changes the local probe's physics configuration.

## Native conda build diagnostics

To reproduce the original state smoke, start a **fresh** Bash shell and use the editable Isaac Lab package from the conda env. The blocking run identifies the failing kernel. Shell redirections only capture stdout/stderr.

```bash
FASTPATH_SOLVER=native FASTPATH_ISAACLAB_SOURCE=editable source fastpath/run_env.sh
out=logs/probes/2026-12-25_fastpath_round1
claim=~/research/agent-knowledge/tools/gpu-claim
"$claim" python fastpath/bench/smoke.py --device 'cuda:{GPU}' --num_envs 64 --out "$out/smoke"
CUDA_LAUNCH_BLOCKING=1 PYTHONUNBUFFERED=1 "$claim" python fastpath/bench/smoke.py --device 'cuda:{GPU}' --num_envs 64 --out "$out/smoke"
CUDA_LAUNCH_BLOCKING=1 PYTHONUNBUFFERED=1 "$claim" python fastpath/bench/smoke.py --device 'cuda:{GPU}' --num_envs 2048 --out "$out/smoke"
"$claim" python fastpath/bench/device_limit.py --device 'cuda:{GPU}' --out "$out/device_limit"
```

## Component measurements

These historical component measurements used Newton 1.10 with the lab31 Isaac Lab source. In a fresh shell run the setup above, then select the native solver with `FASTPATH_SOLVER=native source fastpath/run_env.sh` before these commands.

```bash
"$claim" python fastpath/bench/trace_collision.py --device 'cuda:{GPU}' --task "$state" --num_envs 2048 --warmup 10 --repeats 3 --out "$out/trace_collision"
"$claim" python fastpath/bench/trace_collision.py --device 'cuda:{GPU}' --out "$out/verify_collision"
"$claim" python fastpath/bench/trace.py --device 'cuda:{GPU}' --task "$rgb" --num_envs 2048 --reset-render --warmup 3 --repeats 3 --out "$out/trace_rgb_reset"
for run in a b; do
    "$claim" python fastpath/reference/record.py --device 'cuda:{GPU}' --task "$rgb" --num_envs 64 --steps 0 --out "$out/ref_reset_$run"
done
python fastpath/parity/noise_floor.py "$out/ref_reset_a" "$out/ref_reset_b" --out "$out/noise_reset"
```

```bash
"$claim" python fastpath/bench/policy.py --device 'cuda:{GPU}' --viz none --checkpoint "$state_model" --out "$out/steps_state_inference"
"$claim" python fastpath/bench/policy.py --device 'cuda:{GPU}' --viz none --task "$rgb" --checkpoint "$rgb_model" --out "$out/steps_rgb_inference"
"$claim" python fastpath/bench/ppo.py --device 'cuda:{GPU}' --viz none --num_envs 64 --record --out "$out/ppo_native"
"$claim" python fastpath/reference/record.py --device 'cuda:{GPU}' --task "$state" --num_envs 1 --image-envs 1 --steps 100 --out "$out/ref_one_state"
CUDA_LAUNCH_BLOCKING=1 "$claim" python fastpath/bench/smoke.py --graph-off --device 'cuda:{GPU}' --num_envs 2048 --out "$out/graph_off"
```


## Round 2

Run from the worktree in a fresh Bash shell. These commands use the native project environment. The claim tool chooses the lowest eligible GPU. Check the UUIDs in the JSON before comparing timings. Use a fresh output directory for a re-run.

```bash
export FASTPATH_ENV=project PYTHONUNBUFFERED=1
source fastpath/run_env.sh
claim=~/research/agent-knowledge/tools/gpu-claim
out=logs/probes/2026-12-25_fastpath_round2
rgb=UW-Rectangular-Peg-Insert-Ur7e-Pomdp-RGB-v0
model=~/research/UWLab-pomdp-lab31/logs/probes/2026-12-25_latent_vs_vision_config/ckpt/model_600.pt
"$claim" python fastpath/bench/steps.py --device 'cuda:{GPU}' --viz none --num_envs 2048 --warmup 20 --steps 20 --repeats 3 --out "$out/project_state"
"$claim" python fastpath/bench/render_attribution.py --device 'cuda:{GPU}' --viz none --num_envs 2048 --out "$out/attribution"
"$claim" python fastpath/bench/ray_work.py --device 'cuda:{GPU}' --viz none --num_envs 2048 --out "$out/attribution/primary_work"
"$claim" python fastpath/reference/render_capture.py --device 'cuda:{GPU}' --viz none --out "$out/replay/capture"
"$claim" python fastpath/parity/render_replay.py --device 'cuda:{GPU}' --viz none --capture "$out/replay/capture" --out "$out/replay/stock"
"$claim" python fastpath/parity/render_replay.py --device 'cuda:{GPU}' --viz none --capture "$out/replay/capture" --renderer fast --gate "$out/replay/stock/result.json" --out "$out/replay/fast"
"$claim" python fastpath/parity/render_replay.py --device 'cuda:{GPU}' --viz none --capture "$out/replay/capture" --proposal-metrics --gate "$out/replay/stock/result.json" --compare-stock-runs "$out/replay/stock" "$out/replay/fast" --out "$out/replay/proposals"
```

Headline timings use two independent processes per renderer, in stock–fast–fast–stock order. Each runs 12 warm-up steps and three repeats of 10 plain and 10 instrumented steps.

```bash
for arm in stock_a fast_a fast_b stock_b; do
    "$claim" python fastpath/bench/steps.py --device 'cuda:{GPU}' --viz none --task "$rgb" --num_envs 2048 --renderer "${arm%_*}" --warmup 12 --steps 10 --repeats 3 --out "$out/timing/$arm" || break
done
for arm in fast stock; do
    "$claim" python fastpath/bench/render_rollout.py --device 'cuda:{GPU}' --viz none --num_envs 2048 --renderer "$arm" --checkpoint "$model" --steps 300 --check-every 50 --out "$out/rollout/$arm" || break
done
```

The timing and rollout entry points perform the first stock reset before installing the fast renderer. That reset reads camera metadata while initializing the mount. Subsequent DINO-only reads can skip frozen rows. A public raw camera read within the fast scope restores the complete frame and opts that view into full rendering for the rest of the scope. Install before handing raw tensor aliases to custom readers. Registered recorders and video consumers use full frames.
