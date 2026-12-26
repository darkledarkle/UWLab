"""Instrument the installed production loop by inserting observers at checked source anchors."""
import hashlib
import inspect
import textwrap
from types import MethodType
from unittest.mock import patch

import torch
from ppo import cpu_tree
from uwlab_rl.rsl_rl.return_head_ppo import ReturnHeadPPO


def observed_loop(alg, observe=None, profiler=False):
    # Copy at runtime so the arithmetic, order, draws and optimizer are production's.
    source = textwrap.dedent(inspect.getsource(ReturnHeadPPO._run_updates))
    def insert_once(anchor, insertion):
        nonlocal source
        if source.count(anchor) != 1:
            raise ValueError(f"Production _run_updates changed at {anchor!r}")
        source = source.replace(anchor, insertion + "\n" + anchor)
    # The objective and its four unscaled terms, before backward or an optimizer mutation.
    if observe is not None:
        insert_once("        # Compute the gradients for PPO",
                    "        observe(loss, surrogate_loss, value_loss, entropy_loss, return_head_loss)")
    if profiler:
        def scoped(start, stop, name):
            nonlocal source
            i, j = source.index(start), source.index(stop, source.index(start) + len(start))
            section = source[i:j]
            indent = " " * (len(section) - len(section.lstrip(" ")))
            source = source[:i] + indent + f"with scope('{name}'):\n" + textwrap.indent(section, "    ") + source[j:]
        scoped("            # Surrogate loss", "            # RND loss", "F/loss")
        scoped("        # Store the losses", "    return totals", "F/statistics")
    ns = dict(ReturnHeadPPO._run_updates.__globals__, observe=observe, scope=torch.profiler.record_function)
    exec(compile(source, "<observed ReturnHeadPPO>", "exec"), ns)
    return patch.object(alg, "_run_updates", MethodType(ns["_run_updates"], alg))


def gate_sample(alg, args, initial, manifest):
    from ppo_prod import measure, reset
    keys = ("total", "surrogate", "value", "entropy", "return_head")
    permutations = []
    randperm = torch.randperm
    def capture_randperm(*a, **kw):
        indices = randperm(*a, **kw)
        permutations.append(indices.detach())
        return indices
    with patch.object(torch, "randperm", capture_randperm):
        real = measure(alg, args.device, norms=True)
    assert len(permutations) == 1 and permutations[0].numel() == 65536
    real["permutation_sha256"] = hashlib.sha256(permutations[0].cpu().numpy().tobytes()).hexdigest()
    after = cpu_tree(alg.save())
    real.update(storage_step=alg.storage.step, rng=torch.cuda.get_rng_state(args.device).tolist(),
                cpu_rng=torch.get_rng_state().tolist())
    params, buffers = [], []
    for name, model in (("actor", alg.actor), ("critic", alg.critic)):
        params.extend((name + "_state_dict", k) for k, _ in model.named_parameters())
        buffers.extend((name + "_state_dict", k) for k, _ in model.named_buffers())
    torch.save(dict(state=after, params=params, buffers=buffers), args.out / "after.pt")
    reset(alg, initial, manifest, args.permutation_seed)
    samples = []
    def observe(*terms):
        samples.append(torch.stack([v.detach() for v in terms]))
    kl_means = []
    adapt = alg._adapt_learning_rate
    def record_kl(kl):
        kl_means.append(kl.detach())
        return adapt(kl)
    with observed_loop(alg, observe), patch.object(alg, "_adapt_learning_rate", record_kl):
        observed = measure(alg, args.device, norms=True)
    observed_after = cpu_tree(alg.save())
    for model_key, name in params + buffers:
        assert torch.equal(after[model_key][name], observed_after[model_key][name]), name
    for key in ("losses", "stats", "actor", "critic", "lr"):
        assert real[key] == observed[key], f"Observer changed {key}"
    assert len(samples) == alg.num_learning_epochs * alg.num_mini_batches
    real["terms"] = dict(zip(keys, torch.stack(samples).T.cpu().tolist()))
    real["kl"] = torch.stack(kl_means).cpu().tolist()
    real["observer_identical"] = True
    return real
