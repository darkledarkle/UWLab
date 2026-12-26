"""Check the worktree registration, reset bank, one physics step and device."""
import json
from common import STATE, RGB, gpu_state, parser, sync, task_env

p = parser(__doc__)
p.add_argument("--graph-off", action="store_true", help="Diagnostic only: use eager physics for one step.")
args = p.parse_args()
import gymnasium as gym
import torch
import uwlab_tasks

def configure(cfg):
    if args.graph_off:
        cfg.sim.physics.use_cuda_graph = False


with task_env(args, configure=configure) as env:
    u = env.unwrapped
    obs, _ = env.reset(seed=args.seed)
    actions = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
    obs, reward, *_ = env.step(actions)
    sync(u.device)
    assert torch.isfinite(reward).all()
    data = dict(num_envs=u.num_envs, task=args.task, registration=[gym.spec(t).id for t in (STATE, RGB)],
                bank=str(args.bank), uwlab_tasks=uwlab_tasks.__file__, gpu=gpu_state(u.device),
                observations={k: list(v.shape) for k, v in obs.items()}, reward_mean=reward.mean().item())
    (args.out / "result.json").write_text(json.dumps(data, indent=2) + "\n")
    print("SMOKE_OK", json.dumps(data), flush=True)
