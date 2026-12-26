# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The fixed evaluation list: uniform over groups, reproducible, every episode counted once."""

import importlib.util
import torch
from pathlib import Path
from types import SimpleNamespace

import pytest

_PATH = Path(__file__).parents[2] / "uwlab_tasks/manager_based/manipulation/nist/utils/uniform_eval.py"
_SPEC = importlib.util.spec_from_file_location("uniform_eval", _PATH)
ue = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ue)

FAMILIES, CONFIGS = 4, 10


def _tags(per_family: int = 64) -> torch.Tensor:
    return torch.arange(FAMILIES).repeat_interleave(per_family)[torch.randperm(FAMILIES * per_family)]


def test_design_is_uniform_reproducible_and_without_repeats():
    tags = _tags()
    cells = ue.uniform_design(tags, FAMILIES, CONFIGS, per_group=20, seed=3)
    assert torch.equal(cells, ue.uniform_design(tags, FAMILIES, CONFIGS, per_group=20, seed=3))
    assert not torch.equal(cells, ue.uniform_design(tags, FAMILIES, CONFIGS, per_group=20, seed=4))
    assert len(cells.unique()) == len(cells) == FAMILIES * CONFIGS * 20
    group = tags[cells // CONFIGS] * CONFIGS + cells % CONFIGS
    assert torch.bincount(group, minlength=FAMILIES * CONFIGS).tolist() == [20] * (FAMILIES * CONFIGS)
    with pytest.raises(ValueError):
        ue.uniform_design(tags, FAMILIES, CONFIGS, per_group=65, seed=0)


def test_wilson_interval():
    low, high = ue.wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3) and high == pytest.approx(0.5962, abs=1e-3)
    assert ue.wilson_interval(0, 100)[0] == 0.0 and ue.wilson_interval(0, 100)[1] == pytest.approx(0.0370, abs=1e-3)
    assert ue.wilson_interval(0, 0) == (0.0, 1.0)


class _Env:
    """Environments whose episodes last a different number of steps and succeed when their cell is even."""

    def __init__(self, num_envs: int):
        self.success = torch.zeros(num_envs, dtype=torch.bool)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.termination_manager = SimpleNamespace(get_term=lambda name: self.success)


def test_schedule_runs_every_listed_episode_once_whatever_its_length():
    num_envs, tags = 8, _tags()
    cells = ue.uniform_design(tags, FAMILIES, CONFIGS, per_group=3, seed=0)
    accumulator = SimpleNamespace(sampled_slots=torch.full((num_envs,), -1))
    schedule = ue.CellSchedule(accumulator, cells)
    schedule.install()
    env, probs = _Env(num_envs), torch.ones(len(tags) * CONFIGS) / (len(tags) * CONFIGS)
    recorded = []
    accumulator.record_outcomes(torch.tensor([0]), torch.tensor([1.0]))  # frozen: nothing happens
    # Resets before the start are not counted.
    accumulator.draw_cells(env, torch.arange(num_envs), probs)
    schedule.start(["success"])
    running = accumulator.draw_cells(env, torch.arange(num_envs), probs)
    recorded += running.tolist()
    assert running.tolist() == cells[:num_envs].tolist()
    remaining = running % 7 + 1  # steps until each episode ends: short and long episodes mixed
    steps = 0
    while not schedule.done:
        steps += 1
        remaining -= 1
        env.episode_length_buf += 1
        ids = (remaining == 0).nonzero(as_tuple=True)[0]
        if len(ids):
            env.success[ids] = running[ids] % 2 == 0
            listed = schedule.env_episode[ids] >= 0
            new = accumulator.draw_cells(env, ids, probs)
            recorded += new[schedule.env_episode[ids] >= 0].tolist()
            running[ids], remaining[ids] = new, new % 7 + 1
            env.episode_length_buf[ids] = 0
            assert listed.any() or schedule._next >= len(cells)
        assert steps < 10_000
    assert recorded == cells.tolist()  # the list in order, nothing else counted
    assert schedule.finished.all() and torch.equal(schedule.success, cells % 2 == 0)
    assert torch.equal(schedule.length, cells % 7 + 1)
    summary = ue.summarize(cells, tags, schedule.success, [f"f{i}" for i in range(FAMILIES)], [f"c{i}" for i in range(CONFIGS)])
    assert all(r["episodes"] == 3 for by_config in summary["groups"].values() for r in by_config.values())
    assert summary["overall"]["episodes"] == len(cells)
    assert "f0" in ue.markdown_table(summary, "t")
