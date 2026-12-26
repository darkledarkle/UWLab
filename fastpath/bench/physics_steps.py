"""Warm the state task and measure stock or explicitly installed per-world Newton iterations."""

from contextlib import ExitStack
import json
from pathlib import Path

from common import STATE, parser, task_env
from steps import run
from src.physics import installed


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--solver", choices=("stock", "fast", "world"), default="stock")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.set_defaults(renderer="stock")
    args = p.parse_args()
    if args.task != STATE or min(args.steps, args.warmup, args.repeats) < 1:
        p.error("State timing requires positive step, warmup and repeat counts")
    args.checkpoint = args.checkpoint.resolve(strict=True)
    with task_env(args) as env, ExitStack() as scope:
        b = env.unwrapped.sim.backend_manager.backend
        scope.enter_context(
            installed(b.solver.mjw_model, b.solver.mjw_data, args.solver)
        )
        b.invalidate_graph()
        try:
            run(env, args, scope)
        finally:
            b.invalidate_graph()
        for policy in ("random", "trained"):
            path = args.out / (policy + ".json")
            result = json.loads(path.read_text())
            result["solver"] = args.solver
            path.write_text(json.dumps(result, indent=2) + "\n")
