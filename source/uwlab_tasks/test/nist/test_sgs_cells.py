# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks for the reset sampler over (reset state, vision config) cells."""

import gymnasium as gym
import torch
from types import SimpleNamespace

import pytest

from uwlab_tasks.manager_based.manipulation.nist import rectangular_peg_pomdp_rgb_env_cfg as rgb_cfg
from uwlab_tasks.manager_based.manipulation.nist.mdp import events
from uwlab_tasks.manager_based.manipulation.nist.mdp.vision_degradation import CONFIGS, VisionDegradation
from uwlab_tasks.manager_based.manipulation.nist.utils.cell_success import CellSuccessCounts, TableEstimator
from uwlab_tasks.manager_based.manipulation.nist.utils.success_monitor import SuccessMonitor

FAMILIES = ["air", "assembled", "grasped", "pickup"]
TARGET = 0.66


def _sampler(num_slots: int, num_envs: int, configs: tuple[str, ...] | None, prior_visits: float = 4.0, **kwargs):
    """The reset sampler on CPU without an environment; bank state ``i`` belongs to family ``i % 4``."""
    term = object.__new__(events.reset_accumulator)
    term.precollecting_phase = False
    term.sgs, term.sgs_eps, term.sgs_target, term.monitor_history_len = True, 1e-5, TARGET, 100
    term.buffer_size = num_slots
    term.names = FAMILIES
    term.readback_asset_pair = None
    term.vision_term = "dino.features" if configs else None
    config_ids = [CONFIGS.index(name) for name in configs] if configs else None
    term._init_sampler(num_slots, num_envs, config_ids, "cpu", prior_visits=prior_visits, **kwargs)
    states = torch.arange(num_slots).float().unsqueeze(1)
    term.buffer = SimpleNamespace(tags=torch.arange(num_slots) % len(FAMILIES), sample=lambda ids: states[ids])
    return term


def _degradation(num_envs: int, only: tuple[str, ...]) -> VisionDegradation:
    cfg = {
        "weights": {name: 1.0 for name in only},
        "blur_noise": rgb_cfg.BLUR_NOISE_LEVELS,
        "occlusion": rgb_cfg.OCCLUSION_TOTALS,
        "occlusion_shapes": rgb_cfg.OCCLUSION_SHAPES,
        "intermittent": rgb_cfg.INTERMITTENT_LEVELS,
    }
    return VisionDegradation(cfg, num_envs, 2, "cpu", 0.05, 20.0)


def _env(num_envs: int, degradation: VisionDegradation | None = None):
    """What the sampler reads of an environment; ``env.success`` is the outcome each env reports at its reset."""
    env = SimpleNamespace(device="cpu", num_envs=num_envs, extras={}, success=torch.zeros(num_envs))
    env.termination_manager = SimpleNamespace(get_term=lambda name: env.success)
    if degradation is not None:
        env._vision_degradation = degradation
    return env


@pytest.fixture(autouse=True)
def _no_simulator(monkeypatch):
    monkeypatch.setattr(events, "set_reset_state", lambda *args, **kwargs: None)
    torch.manual_seed(0)


def test_cell_index_round_trip():
    term = _sampler(7, 2, CONFIGS[:3])
    assert term.num_configs == 3 and term.num_cells == 21
    cells = torch.arange(21)
    slots, configs = term.slot_and_config(cells)
    assert slots.tolist() == [i // 3 for i in range(21)] and configs.tolist() == [i % 3 for i in range(21)]
    assert torch.equal(term.cell_of(slots, configs), cells)
    assert term.success_rate.shape == term.last_sampling_probs.shape == (21,)


def test_one_config_matches_the_per_state_sampler():
    # The old sampler: a window of outcomes per bank state, its mean, then the kernel.
    slots = torch.tensor([0, 0, 1, 2, 2, 2, 3, 4, 4, 5, 6, 7, 7])
    outcomes = torch.tensor([1.0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1])
    old_rate = torch.full((8,), 0.5)
    SuccessMonitor(8, 100, "cpu", old_rate).success_update(slots, outcomes)
    old_probs = events.beta_sampling_probs(old_rate, TARGET, 5.0, 2.0, 1e-5)

    term = _sampler(8, 16, None, prior_visits=0.0)
    assert term.num_configs == 1 and term.num_cells == 8
    term.record_outcomes(slots, outcomes)
    torch.testing.assert_close(term.success_rate, old_rate)
    env = _env(16)
    term(env, torch.arange(16), None, sgs_target=TARGET, sgs_kappa=5.0, sgs_temperature=2.0)
    torch.testing.assert_close(term.last_sampling_probs, old_probs)
    assert (term.sampled_configs == 0).all()
    assert all(f"SGS/success_rate/{name}" in env.extras["log"] for name in FAMILIES)
    assert all(f"SGS/group_success/{name}" in env.extras["log"] for name in FAMILIES)
    assert not any(name in key for key in env.extras["log"] for name in CONFIGS)


def test_estimate_shrinks_toward_the_group_rate():
    # Two groups of three cells. Group 0: cell 0 has 1 success in 1 visit, cell 1 has 1 in 3, cell 2 is unvisited.
    counts = CellSuccessCounts(6, 2, history_len=100, group_horizon=1000, device="cpu")
    counts.cell_group = torch.tensor([0, 0, 0, 1, 1, 1])
    counts.update(torch.tensor([0, 1, 1, 1]), torch.tensor([1.0, 1.0, 0.0, 0.0]))
    m = 4.0
    estimator = TableEstimator(counts, TARGET, m)
    group = (2 + m * TARGET) / (4 + m)  # two successes in four episodes, plus m episodes at the target
    torch.testing.assert_close(estimator.group_rate(), torch.tensor([group, TARGET]))
    expected = torch.tensor([(1 + m * group) / (1 + m), (1 + m * group) / (3 + m), group, TARGET, TARGET, TARGET])
    torch.testing.assert_close(estimator.predict(), expected)
    # m = 0: the plain per-cell mean, and the plain group rate for a cell without outcomes.
    plain = TableEstimator(counts, TARGET, 0.0)
    torch.testing.assert_close(plain.predict(), torch.tensor([1.0, 1 / 3, 0.5, TARGET, TARGET, TARGET]))


def test_counts_forget_old_outcomes_past_the_history_length():
    counts = CellSuccessCounts(2, 1, history_len=4, group_horizon=8, device="cpu")
    plain = TableEstimator(counts, TARGET, 0.0)
    counts.update(torch.tensor([0, 0, 0, 0]), torch.ones(4))
    torch.testing.assert_close(plain.predict()[0], torch.tensor(1.0))
    for failures in range(1, 4):  # each failure now weighs 1/5 of what is kept
        counts.update(torch.tensor([0]), torch.zeros(1))
        torch.testing.assert_close(plain.predict()[0], torch.tensor(0.8**failures))
    assert counts.visits.tolist() == [4.0, 0.0] and counts.group_visits.tolist() == [7.0]
    # Memory does not grow with the history length: two floats per cell.
    assert counts.successes.shape == counts.visits.shape == (2,)


def test_outcome_lands_in_the_cell_the_episode_ran():
    configs = ("clean", "blur_noise_hard", "occlusion_easy")
    term, degradation = _sampler(8, 6, configs), _degradation(6, configs)
    env = _env(6, degradation)
    everyone = torch.arange(6)
    term(env, everyone, None)
    degradation.reset(everyone)
    assert term.counts.visits.sum() == 0  # nothing has finished yet
    first_slots, first_configs = term.sampled_slots.clone(), term.sampled_configs.clone()
    # The degradation runs what the sampler drew.
    assert torch.equal(degradation.config, term.config_ids[first_configs])

    done = torch.tensor([1, 4])
    env.success = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])  # env 1 succeeds, env 4 fails
    term(env, done, None)
    degradation.reset(done)
    cells = term.cell_of(first_slots[done], first_configs[done])
    expected_visits = torch.zeros(term.num_cells).index_add_(0, cells, torch.ones(2))
    expected_successes = torch.zeros(term.num_cells).index_add_(0, cells[:1], torch.ones(1))
    torch.testing.assert_close(term.counts.visits, expected_visits)
    torch.testing.assert_close(term.counts.successes, expected_successes)
    # Its group is (family of the bank state, config).
    groups = (first_slots[done] % len(FAMILIES)) * 3 + first_configs[done]
    assert term.counts.group_visits.sum() == 2 and (term.counts.group_visits[groups] > 0).all()
    assert torch.equal(degradation.config, term.config_ids[term.sampled_configs])
    assert torch.equal(term.sampled_tags, term.buffer.tags[term.sampled_slots])


def test_degradation_refuses_a_reset_the_sampler_did_not_prepare():
    configs = ("clean", "intermittent_medium")
    term, degradation = _sampler(4, 3, configs), _degradation(3, configs)
    env = _env(3, degradation)
    term(env, torch.arange(3), None)
    degradation.reset(torch.arange(3))
    with pytest.raises(RuntimeError, match="before the reset sampler"):
        degradation.reset(torch.tensor([0]))
    # A config changed behind the sampler's back is caught when the episode ends.
    degradation.config[1] = CONFIGS.index("clean") + CONFIGS.index("intermittent_medium") - int(degradation.config[1])
    with pytest.raises(RuntimeError, match="another vision config"):
        term(env, torch.tensor([1]), None)
    with pytest.raises(ValueError, match="weight is zero"):
        degradation.assign(torch.tensor([0]), torch.tensor([CONFIGS.index("occlusion_hard")]))


def test_sampler_needs_the_degradation_it_was_configured_for():
    term = _sampler(4, 3, ("clean", "intermittent_medium"))
    with pytest.raises(RuntimeError, match="no vision degradation"):
        term(_env(3), torch.arange(3), None)
    term = _sampler(4, 3, ("clean", "intermittent_medium"))
    with pytest.raises(RuntimeError, match="other configs"):
        term(_env(3, _degradation(3, ("clean", "occlusion_easy"))), torch.arange(3), None)


def test_disabled_configs_are_never_drawn_and_enabled_ones_are_equal():
    configs = ("intermittent_hard", "blur_noise_easy", "occlusion_medium")
    term, degradation = _sampler(16, 6000, configs), _degradation(6000, configs)
    env = _env(6000, degradation)
    everyone = torch.arange(6000)
    for _ in range(2):
        term(env, everyone, None)
        degradation.reset(everyone)
        share = torch.bincount(degradation.config, minlength=len(CONFIGS)) / 6000
        enabled = torch.tensor([CONFIGS.index(name) for name in configs])
        assert share[enabled].sum() == 1.0
        assert (share[enabled] - 1 / 3).abs().max() < 0.03
    log = env.extras["log"]
    for name in configs:
        assert f"SGS/success_rate/{name}" in log and f"SGS/prob/{name}" in log
        assert all(f"SGS/group_success/{family}/{name}" in log for family in FAMILIES)
    assert not any(name in key for key in log for name in set(CONFIGS) - set(configs))
    torch.testing.assert_close(torch.stack([log[f"SGS/prob/{name}"] for name in configs]).sum(), torch.tensor(1.0))
    torch.testing.assert_close(torch.stack([log[f"SGS/prob/{name}"] for name in FAMILIES]).sum(), torch.tensor(1.0))
    assert 0 < log["SGS/cells_visited_frac"] <= 1


def test_logged_rates_follow_the_outcomes():
    configs = ("clean", "occlusion_hard")
    term, degradation = _sampler(8, 4, configs, prior_visits=0.0), _degradation(4, configs)
    env = _env(4, degradation)
    term(env, torch.arange(4), None)
    degradation.reset(torch.arange(4))
    # Every "air" state with the clean config succeeds once, every "pickup" state with heavy occlusion fails once.
    term.record_outcomes(term.cell_of(torch.tensor([0, 4]), torch.tensor([0, 0])), torch.ones(2))
    term.record_outcomes(term.cell_of(torch.tensor([3, 7]), torch.tensor([1, 1])), torch.zeros(2))
    term(env, torch.tensor([], dtype=torch.long), None)  # no env resets: nothing is logged or drawn
    env.success = torch.full((4,), 0.5)
    term.sampled_slots[:] = -1
    term(env, torch.arange(4), None)
    log = env.extras["log"]
    assert log["SGS/group_success/air/clean"] == 1.0 and log["SGS/group_success/pickup/occlusion_hard"] == 0.0
    assert log["SGS/group_success/grasped/clean"] == pytest.approx(TARGET)
    assert log["SGS/success_rate/air"] == pytest.approx((1.0 + TARGET) / 2)
    assert log["SGS/success_rate/occlusion_hard"] == pytest.approx(3 * TARGET / 4)
    assert log["SGS/cells_visited_frac"] == pytest.approx(4 / 16)
    # The gravity curriculum's number: the mean over cells, unvisited cells at their group's rate.
    assert term.success_rate.mean() == pytest.approx((2 * 1.0 + 2 * 0.0 + 12 * TARGET) / 16)


def _runner_and_env(term):
    from uwlab_rl.rsl_rl.runner import AtomicOnPolicyRunner

    get = lambda name: SimpleNamespace(func=term)  # noqa: E731
    env = SimpleNamespace(unwrapped=SimpleNamespace(event_manager=SimpleNamespace(get_term_cfg=get)))
    runner = object.__new__(AtomicOnPolicyRunner)
    runner.env, runner.current_learning_iteration = env, 7
    runner.alg = SimpleNamespace(save=lambda: {}, load=lambda *a, **k: None)
    runner.logger = SimpleNamespace(save_model=lambda *a: None)
    return runner


def _trained(seed: int, num_slots: int = 8, configs=("clean", "occlusion_hard")):
    term = _sampler(num_slots, 4, configs)
    term._bind(_env(4, _degradation(4, configs)))
    generator = torch.Generator().manual_seed(seed)
    cells = torch.randint(0, term.num_cells, (40,), generator=generator)
    term.record_outcomes(cells, (torch.rand(40, generator=generator) < 0.5).float())
    return term


def test_checkpoint_round_trip_keeps_each_ranks_own_table(monkeypatch, tmp_path, capsys):
    from rsl_rl.runners import OnPolicyRunner

    monkeypatch.setattr(
        OnPolicyRunner, "load", lambda self, path, *args, **kwargs: torch.load(path, weights_only=False)["infos"]
    )
    path = tmp_path / "model_7.pt"
    trained = {0: _trained(0), 1: _trained(1)}
    assert not torch.equal(trained[0].counts.visits, trained[1].counts.visits)
    # Rank 0 writes the checkpoint; rank 1 writes its own table next to it.
    monkeypatch.setenv("RANK", "0")
    _runner_and_env(trained[0]).save(str(path))
    monkeypatch.setenv("RANK", "1")
    _runner_and_env(trained[1])._save_rank_table(str(path))
    assert (tmp_path / "rank_1" / "sgs_model_7.pt").is_file() and not list(tmp_path.rglob("*.tmp"))
    assert list(torch.load(path, weights_only=False)["infos"]["env_curriculum"]["sgs_cells"]) == [0]

    for rank in (0, 1):
        monkeypatch.setenv("RANK", str(rank))
        fresh = _sampler(8, 4, ("clean", "occlusion_hard"))
        fresh._bind(_env(4, _degradation(4, ("clean", "occlusion_hard"))))
        _runner_and_env(fresh).load(str(path))
        assert f"SGS_TABLE_RESTORED rank={rank}" in capsys.readouterr().out
        for name, saved in trained[rank].counts.state_dict().items():
            torch.testing.assert_close(getattr(fresh.counts, name), saved)
        torch.testing.assert_close(fresh.success_rate, trained[rank].success_rate)
        torch.testing.assert_close(fresh.estimator.group_rate(), trained[rank].estimator.group_rate())
        # The resumed sampler continues exactly: the same new outcome gives the same estimates.
        for term in (fresh, trained[rank]):
            term.record_outcomes(torch.tensor([3]), torch.tensor([1.0]))
        torch.testing.assert_close(fresh.success_rate, trained[rank].success_rate)


@pytest.mark.parametrize(
    "rank, kwargs, reason",
    [
        (0, {"num_slots": 8}, "has shape (16,), expected (32,)"),
        (0, {"configs": ("clean", "blur_noise_easy")}, "saved vision configs"),
        (2, {}, "no table saved for this rank"),
    ],
)
def test_checkpoint_mismatch_warns_loudly_and_keeps_the_fresh_table(
    monkeypatch, tmp_path, capsys, rank, kwargs, reason
):
    from rsl_rl.runners import OnPolicyRunner

    monkeypatch.setattr(
        OnPolicyRunner, "load", lambda self, path, *args, **kwargs: torch.load(path, weights_only=False)["infos"]
    )
    path = tmp_path / "model_7.pt"
    _runner_and_env(_trained(0, **kwargs)).save(str(path))
    monkeypatch.setenv("RANK", str(rank))
    fresh = _sampler(16, 4, ("clean", "occlusion_hard"))
    _runner_and_env(fresh).load(str(path))
    warnings = [line for line in capsys.readouterr().out.splitlines() if "SGS TABLE NOT RESTORED" in line]
    assert len(warnings) == 1 and warnings[0].startswith(f"WARNING: SGS TABLE NOT RESTORED for rank {rank}")
    assert reason in warnings[0]
    assert fresh.counts.visits.sum() == 0 and fresh.counts.group_visits.sum() == 0


def test_checkpoint_from_before_the_cell_table_warns(monkeypatch, tmp_path, capsys):
    from uwlab_rl.rsl_rl.runner import _restore_curriculum_state

    fresh = _sampler(8, 4, None)
    env = _runner_and_env(fresh).env.unwrapped
    _restore_curriculum_state(env, {"sgs_success_rate": torch.full((8,), 0.3)})
    assert "WARNING: SGS TABLE NOT RESTORED for rank 0 (no table saved for this rank)" in capsys.readouterr().out


@pytest.mark.parametrize(
    "task", ["UW-Rectangular-Peg-Insert-Ur7e-Pomdp-v0", "UW-Rectangular-Peg-Insert-Ur7e-Pomdp-RGB-v0"]
)
def test_registered_task_sets_the_kernel_constants(task):
    import importlib

    module, name = gym.spec(task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(module), name)()
    params = cfg.events.reset_positioning.params
    assert params["sgs_target"] == 0.66
    assert params["sgs_kappa"] == 5.0
    assert params["sgs_temperature"] == 2.0
    assert params["sgs_eps"] == 1e-5
    assert params["sgs_prior_visits"] == 4.0 and params.get("sgs_estimator", "table") == "table"
    vision = task.endswith("RGB-v0")
    assert params.get("sgs_vision_term") == ("dino.features" if vision else None)
    if vision:  # the term the sampler reads the enabled configs from
        assert set(cfg.observations.dino.features.params["degradation"]["weights"]) == set(CONFIGS)
    # The kernel's defaults, which the other tasks use, are unchanged.
    import inspect

    defaults = inspect.signature(events.beta_sampling_probs).parameters
    assert (defaults["kappa"].default, defaults["temperature"].default) == (1.0, 2.0)
    from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_env_cfg import (
        NISTRectangularPeg16RelOSCSim2RealEnvCfg,
    )

    base = NISTRectangularPeg16RelOSCSim2RealEnvCfg().events.reset_positioning.params
    assert base["sgs_eps"] == 1e-4 and "sgs_kappa" not in base and "sgs_vision_term" not in base
