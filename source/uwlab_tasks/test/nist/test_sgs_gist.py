# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks for the learned (GIST-style) success estimator of the reset sampler."""

import torch
import torch.nn.functional as F
from types import SimpleNamespace

import pytest

from uwlab_tasks.manager_based.manipulation.nist.mdp import events
from uwlab_tasks.manager_based.manipulation.nist.mdp.vision_degradation import CONFIGS
from uwlab_tasks.manager_based.manipulation.nist.utils.cell_success import (
    CellSuccessCounts,
    GistEstimator,
    PrequentialScore,
    TableEstimator,
)
from uwlab_tasks.manager_based.manipulation.nist.utils.state_buffer import StateBuffer

FAMILIES = ["air", "assembled", "grasped", "pickup"]
TARGET = 0.66
STATE_DIM = 6


def _bank(num_states: int, seed: int = 0) -> StateBuffer:
    """A full bank: dimension 0 decides success in the synthetic rule, dimension 5 is constant."""
    generator = torch.Generator().manual_seed(seed)
    bank = StateBuffer(num_states, STATE_DIM, "cpu")
    states = torch.randn(num_states, STATE_DIM, generator=generator)
    states[:, 5] = 0.3
    bank.add(states)
    bank.set_tags(torch.arange(num_states), torch.arange(num_states) % len(FAMILIES))
    bank.keypoints[:] = torch.arange(num_states) % 3
    return bank


def _estimator(num_states: int = 64, num_configs: int = 3, **options) -> tuple[GistEstimator, StateBuffer]:
    counts = CellSuccessCounts(num_states * num_configs, len(FAMILIES) * num_configs, 100, 1000, "cpu")
    tags = torch.arange(num_states) % len(FAMILIES)
    counts.cell_group = (tags.unsqueeze(1) * num_configs + torch.arange(num_configs)).flatten()
    options = {"num_families": len(FAMILIES), "config_width": len(CONFIGS), "batch_size": 512, **options}
    estimator, bank = GistEstimator(counts, TARGET, 4.0, **options), _bank(num_states)
    estimator.bind(bank, num_states, torch.arange(num_configs) * 2)  # configs 0, 2, 4 of the ten
    return estimator, bank


def _sampler(estimator: str, num_slots: int = 32, num_envs: int = 16, configs=("clean", "occlusion_hard"), **options):
    """The reset sampler on CPU without an environment, over a real bank."""
    term = object.__new__(events.reset_accumulator)
    term.precollecting_phase = False
    term.sgs, term.sgs_eps, term.sgs_target, term.monitor_history_len = True, 1e-5, TARGET, 100
    term.buffer_size, term.names, term.readback_asset_pair = num_slots, FAMILIES, None
    term.vision_term = None  # the configs are cells here, but no degradation object is attached
    config_ids = [CONFIGS.index(name) for name in configs]
    term._init_sampler(num_slots, num_envs, config_ids, "cpu", estimator=estimator, estimator_options=options)
    term.buffer = _bank(num_slots)
    return term


def _env(num_envs: int):
    env = SimpleNamespace(device="cpu", num_envs=num_envs, extras={}, success=torch.zeros(num_envs))
    env.termination_manager = SimpleNamespace(get_term=lambda name: env.success)
    env.common_step_counter = 0
    return env


def _step(term, env, outcome_of_cell, generator) -> None:
    """One environment step in which every env finishes its episode and resets."""
    env.common_step_counter += 1
    cells = term.cell_of(term.sampled_slots, term.sampled_configs).clamp_min(0)
    env.success = (torch.rand(env.num_envs, generator=generator) < outcome_of_cell[cells]).float()
    term(env, torch.arange(env.num_envs), None)


@pytest.fixture(autouse=True)
def _no_simulator(monkeypatch):
    monkeypatch.setattr(events, "set_reset_state", lambda *args, **kwargs: None)
    torch.manual_seed(0)


def test_descriptor_parts_and_factorised_first_layer_equal_concatenation():
    estimator, bank = _estimator(num_states=64, num_configs=3, chunk_states=24)  # chunks of 24, 24, 16 states
    # 5 varying state dimensions (the constant one is dropped), 4 families, 3 keypoints; all 10 vision configs.
    assert estimator.state_features.shape == (64, 5 + 4 + 3)
    assert estimator.config_features.shape == (3, 10) and estimator.descriptor_width == 22
    standardised = estimator.state_features[:, :5]
    torch.testing.assert_close(standardised.mean(0), torch.zeros(5), atol=1e-5, rtol=0)
    assert standardised.abs().max() <= 5.0
    torch.testing.assert_close(estimator.state_features[:, 5:9], F.one_hot(bank.tags, 4).float())
    torch.testing.assert_close(estimator.state_features[:, 9:], F.one_hot(bank.keypoints, 3).float())
    assert estimator.config_features.argmax(1).tolist() == [0, 2, 4]

    # The explicit (cells, width) descriptor matrix, cell = slot * C + config, through each member's plain MLP.
    descriptor = torch.cat(
        [estimator.state_features.repeat_interleave(3, dim=0), estimator.config_features.repeat(64, 1)], dim=1
    )
    w1, b1, w2, b2, w3, b3 = (p.detach() for p in estimator.params)
    assert w1.shape == (5, 22, 128) and w2.shape == (5, 128, 128) and w3.shape == (5, 128, 1)
    assert not torch.allclose(w1[0], w1[1])  # independent initialisation
    probs = torch.stack([
        torch.sigmoid(F.silu(F.silu(descriptor @ w1[k] + b1[k]) @ w2[k] + b2[k]) @ w3[k] + b3[k]).squeeze(-1)
        for k in range(5)
    ])
    mean, std = estimator.predict_all()
    assert mean.shape == std.shape == (192,)
    torch.testing.assert_close(mean, probs.mean(0), atol=1e-6, rtol=0)
    torch.testing.assert_close(std, probs.std(0), atol=1e-6, rtol=0)
    cells = torch.arange(192)
    torch.testing.assert_close(torch.sigmoid(estimator._logits(cells // 3, cells % 3)), probs, atol=1e-6, rtol=0)


def _rule(estimator: GistEstimator, bank: StateBuffer, sign: float = 1.0) -> torch.Tensor:
    """Success probability of every cell: rises with state dimension 0 and falls with the config index."""
    config_shift = torch.linspace(1.5, -1.5, estimator.num_configs)
    return torch.sigmoid(sign * 2.5 * bank.data[:, 0:1] + config_shift).flatten()


def test_ensemble_learns_a_rule_and_beats_the_table_on_rarely_visited_cells():
    estimator, bank = _estimator(num_states=2000, num_configs=4, min_episodes=512, refresh_steps=4)
    truth, generator = _rule(estimator, bank), torch.Generator().manual_seed(1)
    score = {"gist": PrequentialScore(10**6, "cpu"), "table": PrequentialScore(10**6, "cpu")}
    for step in range(1, 241):  # 240 steps of 64 episodes over 8000 cells: about two visits per cell
        cells = torch.randint(0, 8000, (64,), generator=generator)
        outcomes = (torch.rand(64, generator=generator) < truth[cells]).float()
        rare = estimator.counts.visits[cells] <= 1
        if estimator.member_std is not None:  # score both on the same episodes, once the ensemble predicts
            score["gist"].add(estimator.predict()[cells][rare], outcomes[rare])
            score["table"].add(estimator.table.predict()[cells][rare], outcomes[rare])
        estimator.counts.update(cells, outcomes)
        estimator.update(cells, outcomes)
        estimator.advance(step)
    gist, table = score["gist"].values(), score["table"].values()
    noise = (truth * (1 - truth)).mean()  # the Brier score of the true probabilities
    print(
        f"SYNTHETIC_RULE episodes={score['gist'].count} gist_brier={gist['SGS/estimator_brier']:.4f}"
        f" table_brier={table['SGS/estimator_brier']:.4f} oracle_brier={noise:.4f}"
        f" gist_logloss={gist['SGS/estimator_logloss']:.4f} table_logloss={table['SGS/estimator_logloss']:.4f}"
    )
    assert score["gist"].count > 5000
    assert gist["SGS/estimator_brier"] < table["SGS/estimator_brier"] - 0.03
    assert gist["SGS/estimator_brier"] < noise + 0.02
    assert gist["SGS/estimator_logloss"] < table["SGS/estimator_logloss"]
    # The members agree where there is data, and the prediction over all cells is close to the rule.
    assert (estimator.predict() - truth).abs().mean() < 0.08 and estimator.member_std.mean() < 0.1


def test_predict_is_the_table_estimate_until_min_episodes_and_refreshes_on_schedule():
    num_envs = 16
    gist = _sampler("gist", num_envs=num_envs, min_episodes=200, refresh_steps=5, updates=2)
    table = _sampler("table", num_envs=num_envs)
    refreshes = []
    trained = gist.estimator.refresh
    gist.estimator.refresh = lambda: (refreshes.append(env_g.common_step_counter), trained())[1]
    env_g, env_t = _env(num_envs), _env(num_envs)
    truth = torch.linspace(0.1, 0.9, gist.num_cells)
    generators = [torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)]
    cached = None
    for step in range(1, 41):
        torch.manual_seed(step)
        _step(gist, env_g, truth, generators[0])
        torch.manual_seed(step)
        _step(table, env_t, truth, generators[1])
        if gist.estimator.member_std is None:
            # Warm-up: the same estimates, so the same sampling probabilities and the same draws in both arms.
            torch.testing.assert_close(gist.success_rate, table.success_rate)
            torch.testing.assert_close(gist.last_sampling_probs, table.last_sampling_probs)
            assert torch.equal(gist.sampled_slots, table.sampled_slots)
            last_warm_up = step
        elif step not in refreshes:  # between refreshes the cache is returned untouched
            assert gist.success_rate is cached
        cached = gist.success_rate
    # The first step only starts the schedule; then every 5th step. 16 episodes a step from step 2 on reach 200
    # at step 14, so the refresh at step 16 is the first that trains.
    assert refreshes == list(range(6, 41, 5))
    assert last_warm_up == 15 and gist.estimator.refreshes == 7
    assert gist.estimator.buffer_fill == 16 * 39
    assert not torch.allclose(gist.success_rate, table.success_rate)
    # Both arms log the same prequential keys; the learned one adds its own.
    keys = {"SGS/estimator_brier", "SGS/estimator_logloss", "SGS/estimator_mean_pred", "SGS/estimator_mean_outcome"}
    extra = {"SGS/gist_train_loss", "SGS/gist_ensemble_std_mean", "SGS/gist_buffer_fill"}
    assert keys <= set(env_t.extras["log"]) and not extra & set(env_t.extras["log"])
    assert keys | extra <= set(env_g.extras["log"])
    assert env_g.extras["log"]["SGS/gist_buffer_fill"] == 16 * 39
    assert env_g.extras["log"]["SGS/gist_train_loss"] > 0 and env_g.extras["log"]["SGS/gist_ensemble_std_mean"] > 0


def test_prequential_score_uses_the_prediction_made_before_the_outcome():
    term = _sampler("table", num_slots=8)
    term._bind(_env(4))
    cells = torch.tensor([0, 1, 2, 3])
    term.record_outcomes(cells, torch.tensor([1.0, 1.0, 0.0, 0.0]))  # every cell was predicted at the target
    values = term.score.values()
    assert values["SGS/estimator_mean_pred"] == pytest.approx(TARGET)
    assert values["SGS/estimator_mean_outcome"] == pytest.approx(0.5)
    assert values["SGS/estimator_brier"] == pytest.approx(((1 - TARGET) ** 2 + TARGET**2) / 2)
    expected = -(torch.tensor(TARGET).log() + torch.tensor(1 - TARGET).log()) / 2
    assert values["SGS/estimator_logloss"] == pytest.approx(float(expected))
    # The window keeps the most recent episodes only, and the log loss clamps certain predictions.
    score = PrequentialScore(4, "cpu")
    score.add(torch.tensor([0.5, 0.5, 0.5]), torch.tensor([1.0, 1.0, 1.0]))
    score.add(torch.tensor([0.0, 0.0, 0.0]), torch.tensor([1.0, 1.0, 1.0]))
    assert score.values()["SGS/estimator_mean_pred"] == pytest.approx(0.125)
    assert score.values()["SGS/estimator_logloss"] == pytest.approx((3 * 4.60517 + 0.693147) / 4, rel=1e-4)


def test_predictions_are_clamped():
    estimator, _ = _estimator(num_states=64, num_configs=2, min_episodes=64, updates=200)
    generator = torch.Generator().manual_seed(0)
    cells = torch.randint(0, 128, (2048,), generator=generator)
    estimator.update(cells, (cells % 2 == 0).float())  # config 0 always succeeds, config 1 never
    assert estimator.refresh()
    raw, _ = estimator.predict_all()
    assert raw.max() > 0.99 and raw.min() < 0.01
    prediction = estimator.predict().view(64, 2)
    assert prediction.max() == 0.99 and prediction.min() == pytest.approx(0.01)
    assert (prediction[:, 0] > 0.95).all() and (prediction[:, 1] < 0.05).all()


def test_predictions_follow_a_flipped_rule_within_fifteen_refreshes():
    estimator, bank = _estimator(num_states=500, num_configs=2, min_episodes=256, tau=4.0, buffer=100_000)
    generator = torch.Generator().manual_seed(2)

    def refreshes(truth: torch.Tensor, count: int) -> None:
        for _ in range(count):
            cells = torch.randint(0, 1000, (256,), generator=generator)
            estimator.update(cells, (torch.rand(256, generator=generator) < truth[cells]).float())
            estimator.refresh()

    before, after = _rule(estimator, bank), _rule(estimator, bank, sign=-1.0)
    refreshes(before, 40)
    assert (estimator.predict() - before).abs().mean() < 0.1
    assert (estimator.predict() - after).abs().mean() > 0.3
    # 10,240 old episodes stay in the buffer; with tau = 4 refreshes the 15 x 256 new ones carry 98% of the weight.
    refreshes(after, 15)
    error_new, error_old = (estimator.predict() - after).abs().mean(), (estimator.predict() - before).abs().mean()
    print(f"RULE_FLIP after 15 refreshes: error to new rule {error_new:.3f}, to old rule {error_old:.3f}")
    assert error_new < 0.12 and error_old > 0.3
    # The sampling weights themselves: an episode's weight falls by e every tau refreshes.
    stamps = estimator.buffer_stamps[: estimator.buffer_fill]
    weights = torch.exp(-(estimator.refreshes - stamps).float() / estimator.tau)
    assert weights[stamps >= 40].sum() / weights.sum() > 0.97


def test_training_runs_inside_inference_mode():
    # Resets run inside the rollout's ``torch.inference_mode()``.
    with torch.inference_mode():
        term = _sampler("gist", min_episodes=32, refresh_steps=2, updates=2)
        env, generator = _env(16), torch.Generator().manual_seed(0)
        for _ in range(8):
            _step(term, env, torch.full((term.num_cells,), 0.5), generator)
    assert term.estimator.member_std is not None and term.estimator.refreshes == 3


def _runner(term):
    from uwlab_rl.rsl_rl.runner import AtomicOnPolicyRunner

    get = lambda name: SimpleNamespace(func=term)  # noqa: E731
    runner = object.__new__(AtomicOnPolicyRunner)
    runner.env = SimpleNamespace(unwrapped=SimpleNamespace(event_manager=SimpleNamespace(get_term_cfg=get)))
    runner.current_learning_iteration = 7
    runner.alg = SimpleNamespace(save=lambda: {}, load=lambda *a, **k: None)
    runner.logger = SimpleNamespace(save_model=lambda *a: None)
    return runner


OPTIONS = {"min_episodes": 64, "refresh_steps": 3, "updates": 3, "buffer": 300}


def _trained(estimator: str, seed: int):
    term = _sampler(estimator, seed=seed, **(OPTIONS if estimator == "gist" else {}))
    env, generator = _env(16), torch.Generator().manual_seed(seed)
    truth = torch.linspace(0.1, 0.9, term.num_cells)
    for _ in range(30):  # 464 episodes: the 300-episode ring buffer has wrapped
        _step(term, env, truth, generator)
    return term, env, truth, generator


@pytest.fixture
def _plain_checkpoints(monkeypatch):
    from rsl_rl.runners import OnPolicyRunner

    monkeypatch.setattr(
        OnPolicyRunner, "load", lambda self, path, *args, **kwargs: torch.load(path, weights_only=False)["infos"]
    )


def test_checkpoint_round_trip_per_rank_gives_identical_predictions(monkeypatch, tmp_path, capsys, _plain_checkpoints):
    path = tmp_path / "model_7.pt"
    trained = {rank: _trained("gist", seed=rank) for rank in (0, 1)}
    assert not torch.equal(trained[0][0].success_rate, trained[1][0].success_rate)
    monkeypatch.setenv("RANK", "0")
    _runner(trained[0][0]).save(str(path))
    monkeypatch.setenv("RANK", "1")
    _runner(trained[1][0])._save_rank_table(str(path))
    for rank in (0, 1):
        term, env, truth, generator = trained[rank]
        monkeypatch.setenv("RANK", str(rank))
        fresh = _sampler("gist", seed=99, **OPTIONS)  # another initialisation: everything comes from the file
        fresh._bind(_env(16))
        _runner(fresh).load(str(path))
        assert f"SGS_TABLE_RESTORED rank={rank}" in capsys.readouterr().out
        saved, restored = term.estimator, fresh.estimator
        assert torch.equal(fresh.success_rate, term.success_rate)
        assert torch.equal(restored.member_std, saved.member_std)
        assert (restored.episodes, restored.refreshes) == (saved.episodes, saved.refreshes) == (464, 9)
        for name in ("buffer_cells", "buffer_outcomes", "buffer_stamps"):
            assert torch.equal(getattr(restored, name), getattr(saved, name))
        for a, b in zip(restored.params, saved.params):
            assert torch.equal(a, b) and a.requires_grad
        # The resumed estimator continues exactly: same optimiser moments and random stream, so the same model
        # after more training on the same outcomes (the resumed run's step count restarts at zero).
        fresh.sampled_slots.copy_(term.sampled_slots)
        fresh.sampled_configs.copy_(term.sampled_configs)
        fresh_env, fresh_generator = _env(16), torch.Generator()
        fresh_generator.set_state(generator.get_state())
        env.common_step_counter = 0
        term.estimator._next_refresh = None
        for step in range(7):
            torch.manual_seed(step)
            _step(term, env, truth, generator)
            torch.manual_seed(step)
            _step(fresh, fresh_env, truth, fresh_generator)
        assert restored.refreshes == saved.refreshes == 11
        torch.testing.assert_close(fresh.success_rate, term.success_rate, atol=1e-6, rtol=0)


@pytest.mark.parametrize("saved, resumed", [("table", "gist"), ("gist", "table")])
def test_resuming_with_the_other_estimator_raises(tmp_path, _plain_checkpoints, saved, resumed):
    path = tmp_path / "model_7.pt"
    _runner(_trained(saved, seed=0)[0]).save(str(path))
    fresh = _sampler(resumed, **(OPTIONS if resumed == "gist" else {}))
    fresh._bind(_env(16))
    with pytest.raises(RuntimeError, match=f"sgs_estimator='{saved}'; this run uses '{resumed}'"):
        _runner(fresh).load(str(path))
    assert fresh.counts.visits.sum() == 0 and fresh.estimator.predict() is not None


def test_gist_state_that_does_not_fit_raises(tmp_path, _plain_checkpoints):
    term = _trained("gist", seed=0)[0]
    state = term.sgs_state_dict()
    # A checkpoint that names gist but carries no model, and one from an ensemble of another width.
    fresh = _sampler("gist", **OPTIONS)
    fresh._bind(_env(16))
    with pytest.raises(RuntimeError, match="holds no gist estimator state"):
        fresh.load_sgs_state_dict({**state, "estimator_state": {}})
    wide = _sampler("gist", hidden=64, **OPTIONS)
    wide._bind(_env(16))
    with pytest.raises(RuntimeError, match="parameter shapes"):
        wide.load_sgs_state_dict(state)
    # A table checkpoint written before estimators had state still resumes with the table.
    table = _trained("table", seed=0)[0]
    old = {k: v for k, v in table.sgs_state_dict().items() if k != "estimator_state"}
    fresh_table = _sampler("table")
    fresh_table._bind(_env(16))
    assert fresh_table.load_sgs_state_dict(old) is None
    torch.testing.assert_close(fresh_table.success_rate, table.success_rate)


def test_estimator_draws_nothing_from_the_global_random_stream():
    torch.manual_seed(123)
    expected = torch.rand(4)
    torch.manual_seed(123)
    estimator, _ = _estimator(num_states=64, num_configs=2, min_episodes=64, updates=3, seed=7)
    estimator.update(torch.arange(128), (torch.arange(128) % 2).float())
    assert estimator.refresh()
    assert torch.equal(torch.rand(4), expected)
    # The seed alone decides the model; two ranks with different seeds differ.
    again, _ = _estimator(num_states=64, num_configs=2, min_episodes=64, updates=3, seed=7)
    other, _ = _estimator(num_states=64, num_configs=2, min_episodes=64, updates=3, seed=8)
    for twin in (again, other):
        twin.update(torch.arange(128), (torch.arange(128) % 2).float())
        twin.refresh()
    assert torch.equal(again.predict(), estimator.predict()) and not torch.equal(other.predict(), estimator.predict())


def test_table_estimator_is_unchanged_by_the_shared_interface():
    counts = CellSuccessCounts(8, 4, 100, 1000, "cpu")
    table = TableEstimator(counts, TARGET, 4.0, num_families=4, config_width=10, seed=3)
    assert table.state_dict() == {} and table.log_values() == {} and table.advance(5) is False
    table.load_state_dict({})
    torch.testing.assert_close(table.predict(), torch.full((8,), TARGET))
