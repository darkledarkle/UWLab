# SPDX-License-Identifier: BSD-3-Clause
"""Compare registered peg tasks after config construction and resolution of the speed levers.

Run this module with an output directory to write the inputs and differences used by the test.
The comparison runs entirely on CPU and never constructs a simulator.
"""

import argparse
import json
from dataclasses import is_dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest
from isaaclab.utils.dict import class_to_dict
from isaaclab_tasks.utils import load_cfg_from_registry

import uwlab_tasks  # noqa: F401
from uwlab_tasks.manager_based.manipulation.nist.utils.levers import LEVERS, apply_render_levers, resolve_levers
from uwlab_tasks.manager_based.manipulation.nist.utils.training import size_collision_buffers


PAIRS = (
    ("Keyed", ""), ("Keyed", "-RGB"), ("Keyed", "-RGB-Optimized"),
    ("Plain-Round", ""), ("Plain-Round", "-RGB"),
)
ROOT = Path(__file__).resolve().parents[4]


def task_id(geometry, variant):
    return f"UW-{geometry}-Peg-Insert-Ur7e-Pomdp{variant}-v0"


def portable(value):
    """Use Isaac's config serialization, including config objects nested inside sequence pairs."""
    if isinstance(value, dict):
        # Offset caches derived CPU/device tensors when other callers evaluate the pose.
        # Its declared geometry is pos and quat. Serialize those plus the cold cache state.
        caches = ("_pos_t", "_quat_t", "_inv_pos_t", "_inv_quat_t")
        if {"pos", "quat", *caches} <= value.keys():
            value = {**value, **dict.fromkeys(caches)}
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [portable(v) for v in value]
    if isinstance(value, slice):
        return {"slice": [value.start, value.stop, value.step]}
    if is_dataclass(value):
        return portable(class_to_dict(value))
    if isinstance(value, str) and value.startswith(f"{ROOT}/"):
        return str(Path(value).relative_to(ROOT))
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Unsupported config value {type(value)!r}")


@lru_cache(maxsize=None)
def resolve(task):
    spec = gym.spec(task)
    env = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    # The Optimized registration also selects DINO and PPO runtime levers outside these config objects.
    flags = SimpleNamespace(task=task, **dict.fromkeys(LEVERS))
    resolve_levers(flags, spec.kwargs.get("default_levers"))
    apply_render_levers(env, flags)
    if flags.dino_conv_backend:
        env.observations.dino.features.params["conv_backend"] = flags.dino_conv_backend
    if flags.dino_fp16_accumulate:
        env.observations.dino.features.params["fp16_accumulate"] = True
    size_collision_buffers(env)
    return portable({
        "registration": {"entry_point": spec.entry_point, **spec.kwargs},
        "levers": {name: getattr(flags, name) for name in LEVERS},
        "env": env.to_dict(),
        "runner": agent.to_dict(),
    })


def differences(reference, candidate, path=""):
    """Produce JSON-pointer edits, preserving missing vs null and manager term order."""
    if isinstance(reference, dict) and isinstance(candidate, dict):
        common = reference.keys() & candidate.keys()
        before = [k for k in reference if k in common]
        after = [k for k in candidate if k in common]
        # The sampler assigns bank tags in insertion order, including the extra keyed family.
        if path.endswith("/reset_term/params/strategies"):
            before, after = list(reference), list(candidate)
        if before != after:
            yield path + "/$order", {"rectangular": before, "candidate": after}
        for key in sorted(reference.keys() | candidate.keys()):
            child = path + "/" + key.replace("~", "~0").replace("/", "~1")
            if key not in reference:
                yield child, {"candidate": candidate[key]}
            elif key not in candidate:
                yield child, {"rectangular": reference[key]}
            else:
                yield from differences(reference[key], candidate[key], child)
    elif isinstance(reference, list) and isinstance(candidate, list):
        for i in range(max(len(reference), len(candidate))):
            child = f"{path}/{i}"
            if i >= len(reference):
                yield child, {"candidate": candidate[i]}
            elif i >= len(candidate):
                yield child, {"rectangular": reference[i]}
            else:
                yield from differences(reference[i], candidate[i], child)
    elif type(reference) != type(candidate) or reference != candidate:
        yield path, {"rectangular": reference, "candidate": candidate}


@pytest.mark.parametrize(("geometry", "variant"), PAIRS)
def test_resolved_task_differences(geometry, variant):
    """Every edit, including either side of added or removed fields, must be approved."""
    allowed = json.loads(Path(__file__).with_name("keyed_peg_allowed_differences.json").read_text())
    mode = "rgb" if variant else "state"
    expected = {}
    for group in ("all", mode, geometry, f"{geometry}/{mode}"):
        expected.update(allowed.get(group, {}))
    baseline = resolve(task_id("Rectangular", variant))
    candidate = resolve(task_id(geometry, variant))
    assert dict(differences(baseline, candidate)) == expected


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def dump(out):
    out.mkdir(exist_ok=True, parents=True)
    for geometry, variant in dict.fromkeys([("Rectangular", v) for _, v in PAIRS] + list(PAIRS)):
        task = task_id(geometry, variant)
        write_json(out / f"{task}.json", resolve(task))
    for geometry, variant in PAIRS:
        baseline, candidate = task_id("Rectangular", variant), task_id(geometry, variant)
        write_json(out / f"{candidate}.diff.json", dict(differences(resolve(baseline), resolve(candidate))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    dump(parser.parse_args().out)
