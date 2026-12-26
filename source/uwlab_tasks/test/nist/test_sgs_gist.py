# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks for the learned (GIST, arXiv 2612.22333) success estimator of the reset sampler."""

import math
import torch
import torch.nn.functional as F
from types import SimpleNamespace

import pytest

from uwlab_tasks.manager_based.manipulation.nist.mdp import events
from uwlab_tasks.manager_based.manipulation.nist.mdp.vision_degradation import CONFIGS
from uwlab_tasks.manager_based.manipulation.nist.utils.cell_success import (
    GIST_PREDICTION_FLOOR,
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
    options.setdefault("steps_per_update", 1)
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
    if estimator == "gist":
        options.setdefault("steps_per_update", 1)
    term._init_sampler(num_slots, num_envs, config_ids, "cpu", estimator=estimator, estimator_options=options)
    term.buffer = _bank(num_slots)
    return term


def _env(num_envs: int):
    env = SimpleNamespace(device="cpu", num_envs=num_envs, extras={}, success=torch.zeros(num_envs))
    env.termination_manager = SimpleNamespace(get_term=lambda name: env.success)
    env.common_step_counter = 0
    return env


def _step(term, env, outcome_of_cell, generator, **params) -> None:
    """One environment step in which every env finishes its episode and resets."""
    env.common_step_counter += 1
    cells = term.cell_of(term.sampled_slots, term.sampled_configs).clamp_min(0)
    env.success = (torch.rand(env.num_envs, generator=generator) < outcome_of_cell[cells]).float()
    term(env, torch.arange(env.num_envs), None, **params)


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
    # The paper's ensemble: 5 members of 3 hidden layers of 256 units, ReLU, sigmoid output.
    w1, b1, w2, b2, w3, b3, w4, b4 = (p.detach() for p in estimator.params)
    assert w1.shape == (5, 22, 256) and w2.shape == w3.shape == (5, 256, 256) and w4.shape == (5, 256, 1)
    assert not torch.allclose(w1[0], w1[1])  # independent initialisation
    assert estimator.optimizer.defaults["lr"] == 3e-4 and isinstance(estimator.optimizer, torch.optim.Adam)
    assert (estimator.capacity, estimator.tau, estimator.refresh_updates) == (1_000_000, 100.0, 5)
    assert (estimator.grad_steps, estimator.warmup_updates, estimator.kernel_eps) == (20, 20, 1e-8)
    assert GistEstimator(estimator.counts, TARGET, 4.0, steps_per_update=32).batch_size == 4096
    probs = []
    for k in range(5):
        hidden = F.relu(descriptor @ w1[k] + b1[k])
        hidden = F.relu(F.relu(hidden @ w2[k] + b2[k]) @ w3[k] + b3[k])
        probs.append(torch.sigmoid(hidden @ w4[k] + b4[k]).squeeze(-1))
    probs = torch.stack(probs)
    mean, std = estimator.predict_all()
    assert mean.shape == std.shape == (192,)
    torch.testing.assert_close(mean, probs.mean(0), atol=1e-6, rtol=0)
    torch.testing.assert_close(std, probs.std(0), atol=1e-6, rtol=0)
    cells = torch.arange(192)
    torch.testing.assert_close(torch.sigmoid(estimator._logits(cells // 3, cells % 3)), probs, atol=1e-6, rtol=0)
    # One row of cells per member, as the training minibatches are.
    rows = torch.stack([cells.roll(k) for k in range(5)])
    per_member = torch.sigmoid(estimator._logits(rows // 3, rows % 3))
    torch.testing.assert_close(per_member, torch.stack([probs[k].roll(k) for k in range(5)]), atol=1e-6, rtol=0)


def test_the_clock_needs_the_rollout_length():
    counts = CellSuccessCounts(8, 4, 100, 1000, "cpu")
    with pytest.raises(ValueError, match="sgs_gist_steps_per_update"):
        GistEstimator(counts, TARGET, 4.0)


def _rule(estimator: GistEstimator, bank: StateBuffer, sign: float = 1.0) -> torch.Tensor:
    """Success probability of every cell: rises with state dimension 0 and falls with the config index."""
    config_shift = torch.linspace(1.5, -1.5, estimator.num_configs)
    return torch.sigmoid(sign * 2.5 * bank.data[:, 0:1] + config_shift).flatten()


def test_ensemble_learns_a_rule_and_beats_the_table_on_rarely_visited_cells():
    # The paper's estimator settings (5 x 3x256 ReLU, Adam 3e-4, batch 4096, K = 20, R = 5, warm-up 20, tau 100).
    estimator, bank = _estimator(num_states=2000, num_configs=4, batch_size=4096)
    truth, generator = _rule(estimator, bank), torch.Generator().manual_seed(1)
    score = {"gist": PrequentialScore(10**6, "cpu"), "table": PrequentialScore(10**6, "cpu")}
    for step in range(1, 301):  # 300 updates of 64 episodes over 8000 cells: about 2.4 visits per cell
        estimator.advance(step)
        cells = torch.randint(0, 8000, (64,), generator=generator)
        outcomes = (torch.rand(64, generator=generator) < truth[cells]).float()
        rare = estimator.counts.visits[cells] <= 1
        if estimator.active:  # score both on the same episodes, once the ensemble predicts
            score["gist"].add(estimator.predict()[cells][rare], outcomes[rare])
            score["table"].add(estimator.table.predict()[cells][rare], outcomes[rare])
        estimator.counts.update(cells, outcomes)
        estimator.update(cells, outcomes)
    gist, table = score["gist"].values(), score["table"].values()
    noise = (truth * (1 - truth)).mean()  # the Brier score of the true probabilities
    print(
        f"SYNTHETIC_RULE episodes={score['gist'].count} gist_brier={gist['SGS/estimator_brier']:.4f}"
        f" table_brier={table['SGS/estimator_brier']:.4f} oracle_brier={noise:.4f}"
        f" gist_logloss={gist['SGS/estimator_logloss']:.4f} table_logloss={table['SGS/estimator_logloss']:.4f}"
    )
    assert score["gist"].count > 5000 and estimator.refreshes == 59
    assert gist["SGS/estimator_brier"] < table["SGS/estimator_brier"] - 0.03
    assert gist["SGS/estimator_brier"] < noise + 0.02
    assert gist["SGS/estimator_logloss"] < table["SGS/estimator_logloss"]
    # The members agree where there is data, and the prediction over all cells is close to the rule.
    assert (estimator.predict() - truth).abs().mean() < 0.08 and estimator.member_std.mean() < 0.1


def _paper_kernel(p: float, eps: float = 1e-8) -> float:
    """Unnormalised Eq. 9 and 10 with q = 0.66, kappa = 5, T = 2."""
    return (((p + eps) ** (5 * 0.66)) * ((1 - p + eps) ** (5 * 0.34)) + eps) ** 0.5


def test_paper_kernel_values_and_resolution_at_low_success():
    values = [0.001, 0.01, 0.03, 0.10, 0.66, 0.99]
    p = torch.tensor(values)
    probs = events.gist_sampling_probs(p, TARGET, 5.0, 2.0, 1e-8)
    expected = torch.tensor([_paper_kernel(v) for v in values], dtype=torch.float64)
    assert probs.dtype == torch.float32 and probs.sum() == pytest.approx(1.0, abs=1e-6)
    torch.testing.assert_close(probs.double(), expected / expected.sum(), rtol=1e-5, atol=0)
    # Hand-computed weights relative to the peak at the target rate.
    relative = (probs / probs[4]).tolist()
    assert relative == pytest.approx([5.0e-4, 2.52e-3, 1.486e-2, 0.1016, 1.0, 0.0974], rel=0.02)
    assert probs[2] / probs[1] == pytest.approx(6.0, rel=0.03)  # w(0.03) / w(0.01) = sqrt(3^3.3 * (0.97/0.99)^1.7)
    assert probs[1] / probs[0] > 4.5  # 1% and 0.1% success are no longer the same weight
    assert probs.argmax() == 4
    # The sampler's own kernel, which the table estimator keeps, floors all three low cells to one weight.
    old = events.beta_sampling_probs(p, TARGET, 5.0, 2.0, 1e-5)
    assert old[0] == old[1] and old[2] / old[1] < 1.1
    # The exponents are the same in both: a - 1 = kappa q and b - 1 = kappa (1 - q). Away from the floor the two
    # kernels therefore agree up to the normalisation.
    high = torch.tensor([0.2, 0.5, 0.66, 0.9])
    new, old = events.gist_sampling_probs(high, TARGET, 5.0, 2.0, 1e-8), events.beta_sampling_probs(
        high, TARGET, 5.0, 2.0, 1e-8
    )
    torch.testing.assert_close(new, old, rtol=1e-4, atol=0)


def _old_table_probs(term, kappa: float = 1.0, temperature: float = 2.0, eps: float = 1e-5) -> torch.Tensor:
    """The table path of origin/pr51-base written out: shrunk per-cell estimate, then the floored Beta kernel."""
    counts, m = term.counts, 4.0
    group_total = counts.group_visits + m
    group_rate = (counts.group_successes + m * TARGET) / group_total.clamp_min(1e-12)
    group_rate = torch.where(group_total > 0, group_rate, torch.full_like(group_rate, TARGET))
    prior, total = group_rate[counts.cell_group], counts.visits + m
    rates = torch.where(total > 0, (counts.successes + m * prior) / total.clamp_min(1e-12), prior)
    a, b = 1.0 + kappa * TARGET, 1.0 + kappa * (1.0 - TARGET)
    w = ((rates + eps).pow(a - 1.0) * (1.0 - rates + eps).pow(b - 1.0)).clamp_min(eps)
    return torch.softmax(torch.log(w + eps) / max(1.0, temperature), dim=0)


@pytest.mark.parametrize("kappa", [1.0, 5.0])
def test_table_path_sampling_probabilities_are_unchanged(kappa):
    term = _sampler("table", num_slots=32, num_envs=16)  # prior_visits = 4, as in the task
    env, generator = _env(16), torch.Generator().manual_seed(3)
    truth = torch.cat([torch.zeros(8), torch.linspace(0.0, 1.0, term.num_cells - 16), torch.ones(8)])
    assert term.estimator.kernel_eps is None and term.estimator.uniform_sampling is False
    for step in range(60):
        env.common_step_counter += 1
        cells = term.cell_of(term.sampled_slots, term.sampled_configs).clamp_min(0)
        env.success = (torch.rand(16, generator=generator) < truth[cells]).float()
        term(env, torch.arange(16), None, sgs_target=TARGET, sgs_kappa=kappa, sgs_temperature=2.0)
        # Bit for bit from the first reset on: no warm-up, the sampler's eps, the clamp and the log offset.
        assert torch.equal(term.last_sampling_probs, _old_table_probs(term, kappa))
    assert (term.counts.visits > 0).sum() > 40 and term.success_rate.min() < 0.2
    assert "SGS/gist_frac_pred_below_3pct" not in env.extras["log"]
    effective = env.extras["log"]["SGS/sampling_effective_cells"]
    entropy = -(term.last_sampling_probs * term.last_sampling_probs.log()).sum()
    assert effective == pytest.approx(float(entropy.exp()), rel=1e-5) and 1.0 < effective < term.num_cells
    # A fixed input with the task's kernel settings, against numbers from the origin/pr51-base formula.
    fixed = events.beta_sampling_probs(torch.tensor([0.001, 0.01, 0.03, 0.10, 0.66, 0.99]), TARGET, 5.0, 2.0, 1e-5)
    reference = [0.01750785, 0.01750785, 0.01750785, 0.08109976, 0.78849268, 0.07788408]
    torch.testing.assert_close(fixed, torch.tensor(reference), rtol=1e-6, atol=0)


def test_warm_up_is_uniform_for_exactly_twenty_updates_then_the_ensemble_samples():
    num_envs, steps_per_update = 16, 4
    gist = _sampler("gist", num_envs=num_envs, steps_per_update=steps_per_update, grad_steps=2, hidden=32)
    refreshes = []
    trained = gist.estimator.refresh
    gist.estimator.refresh = lambda: (refreshes.append(env_g.common_step_counter), trained())[1]
    env_g = _env(num_envs)
    truth = torch.linspace(0.02, 0.98, gist.num_cells)
    generator = torch.Generator().manual_seed(5)
    uniform = torch.full((gist.num_cells,), 1.0 / gist.num_cells)
    cached, uniform_updates = None, set()
    for step in range(1, 26 * steps_per_update + 1):
        update = (step - 1) // steps_per_update  # the rollout this step belongs to
        _step(gist, env_g, truth, generator, sgs_target=TARGET, sgs_kappa=5.0)
        assert gist.estimator.ppo_update == update
        if update < 20:
            # Warm-up: uniform draws whatever the estimates are, which are the table's (for the gravity curriculum).
            assert torch.equal(gist.last_sampling_probs, uniform) and gist.estimator.uniform_sampling
            assert torch.equal(gist.success_rate, gist.estimator.table.predict())
            assert not torch.allclose(gist.success_rate, uniform * 0 + TARGET) or step == 1
            assert env_g.extras["log"]["SGS/sampling_effective_cells"] == pytest.approx(gist.num_cells, rel=1e-5)
            uniform_updates.add(update)
        else:
            assert not gist.estimator.uniform_sampling and gist.success_rate is gist.estimator._mean
            expected = events.gist_sampling_probs(gist.estimator._mean, TARGET, 5.0, 2.0, 1e-8)
            assert torch.equal(gist.last_sampling_probs, expected)
            assert not torch.allclose(gist.last_sampling_probs, uniform)
            if step not in refreshes:  # between refreshes the cache is returned untouched
                assert gist.success_rate is cached
            assert env_g.extras["log"]["SGS/sampling_effective_cells"] < gist.num_cells
        cached = gist.success_rate
    assert uniform_updates == set(range(20))
    # The ensemble trains at the first step of every fifth update, also during warm-up.
    assert refreshes == [u * steps_per_update + 1 for u in (5, 10, 15, 20, 25)] and gist.estimator.refreshes == 5
    assert gist.estimator.buffer_fill == num_envs * (26 * steps_per_update - 1)
    # Both arms log the same prequential keys; the learned one adds its own.
    keys = {"SGS/estimator_brier", "SGS/estimator_logloss", "SGS/estimator_mean_pred", "SGS/estimator_mean_outcome"}
    keys.add("SGS/sampling_effective_cells")
    extra = {"SGS/gist_train_loss", "SGS/gist_ensemble_std_mean", "SGS/gist_buffer_fill"}
    extra.add("SGS/gist_frac_pred_below_3pct")
    table, env_t = _sampler("table", num_envs=num_envs), _env(num_envs)
    for _ in range(3):
        _step(table, env_t, truth, generator)
    assert keys <= set(env_t.extras["log"]) and not extra & set(env_t.extras["log"])
    assert keys | extra <= set(env_g.extras["log"])
    log = env_g.extras["log"]
    assert log["SGS/gist_buffer_fill"] == gist.estimator.buffer_fill
    assert log["SGS/gist_train_loss"] > 0 and log["SGS/gist_ensemble_std_mean"] > 0
    assert log["SGS/gist_frac_pred_below_3pct"] == pytest.approx(float((gist.estimator._mean < 0.03).float().mean()))


def test_warm_up_ends_at_the_first_refresh_at_or_after_it():
    # Algorithm 1: the curriculum is recomputed at a refresh, so with R = 5 a warm-up of 7 updates ends at update 10.
    term = _sampler("gist", steps_per_update=2, warmup_updates=7, grad_steps=1, hidden=16)
    env, generator = _env(16), torch.Generator().manual_seed(0)
    first = None
    for step in range(1, 25):
        _step(term, env, torch.full((term.num_cells,), 0.5), generator)
        if first is None and not term.estimator.uniform_sampling:
            first = term.estimator.ppo_update
    assert first == 10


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


def test_predictions_are_clamped_to_one_in_ten_thousand():
    estimator, _ = _estimator(num_states=64, num_configs=2, grad_steps=200, learning_rate=3e-3, hidden=64)
    generator = torch.Generator().manual_seed(0)
    cells = torch.randint(0, 128, (2048,), generator=generator)
    estimator.update(cells, (cells % 2 == 0).float())  # config 0 always succeeds, config 1 never
    assert estimator.refresh()
    with torch.no_grad():  # a far more confident ensemble than 200 steps give
        estimator.params[-2].mul_(100.0)
        estimator.params[-1].mul_(100.0)
    estimator._cache()
    raw, _ = estimator.predict_all()
    assert raw.max() > 1 - GIST_PREDICTION_FLOOR and raw.min() < GIST_PREDICTION_FLOOR == 1e-4
    estimator.active = True
    prediction = estimator.predict().view(64, 2)
    assert prediction.max() == pytest.approx(1 - 1e-4, abs=1e-7) and prediction.min() == pytest.approx(1e-4)
    assert prediction.min() >= 1e-4 and prediction.max() < 1.0
    assert (prediction[:, 0] > 0.99).all() and (prediction[:, 1] < 0.01).all()
    assert estimator.log_values()["SGS/gist_frac_pred_below_3pct"] == 0.5


def _two_eras(steps_per_update: int, old_update: int = 0, new_update: int = 300, **options):
    """One cell with 900 failures finished in ``old_update`` and 100 successes finished in ``new_update``."""
    options = {"grad_steps": 300, "learning_rate": 1e-2, "hidden": 16, "batch_size": 4096, **options}
    estimator, _ = _estimator(num_states=1, num_configs=1, steps_per_update=steps_per_update, **options)
    estimator.sync(old_update * steps_per_update + 1)
    estimator.update(torch.zeros(900, dtype=torch.long), torch.zeros(900))
    estimator.sync(new_update * steps_per_update + 1)
    estimator.update(torch.zeros(100, dtype=torch.long), torch.ones(100))
    return estimator


@pytest.mark.parametrize("steps_per_update", [1, 8, 32])
def test_recency_scale_is_in_ppo_updates(steps_per_update):
    estimator = _two_eras(steps_per_update)
    assert estimator.ppo_update == 300 and estimator.buffer_stamps[:1000].unique().tolist() == [0, 300]
    assert estimator.refresh() and estimator.refreshes == 1
    # The cell's descriptor is constant, so the ensemble fits the weighted mean outcome. With w = exp(-age / tau),
    # tau = 100 updates and ages of 300 and 0 updates that is 100 / (100 + 900 e^-3) = 0.69. It would be 1.00 with
    # tau in environment steps (for 8 or 32 steps an update), 0.10 without weights, and does not depend on the
    # number of refreshes.
    expected = 100 / (100 + 900 * math.exp(-3.0))
    assert estimator.predict_all()[0].item() == pytest.approx(expected, abs=0.04)


def test_minibatches_are_uniform_with_replacement_and_the_loss_carries_the_recency_weight(monkeypatch):
    # Two bank states: 900 old episodes on state 0 and 100 recent ones on state 1.
    estimator, _ = _estimator(num_states=2, num_configs=1, grad_steps=30, batch_size=4096, hidden=16, tau=100.0)
    estimator.update(torch.zeros(900, dtype=torch.long), torch.zeros(900))
    estimator.sync(301)
    estimator.update(torch.ones(100, dtype=torch.long), torch.ones(100))
    drawn, losses = [], []
    logits_of, bce = estimator._logits, F.binary_cross_entropy_with_logits

    def spy_logits(slots, configs):
        drawn.append(slots.clone())
        return logits_of(slots, configs)

    def spy_loss(logits, targets, reduction):
        losses.append(bce(logits, targets, reduction=reduction).detach())
        return bce(logits, targets, reduction=reduction)

    with monkeypatch.context() as patch:
        patch.setattr(estimator, "_logits", spy_logits)
        patch.setattr(F, "binary_cross_entropy_with_logits", spy_loss)
        estimator.refresh()
    drawn = torch.stack(drawn)  # (grad_steps, members, batch): the bank state of every drawn episode
    assert drawn.shape == (30, 5, 4096)  # more draws than the 1000 episodes: with replacement
    # Uniform over the buffer: a tenth of every minibatch is recent (recency-proportional draws would give 69%).
    recent = drawn.float().mean(-1)
    assert recent.mean() == pytest.approx(0.1, abs=0.005) and recent.min() > 0.07 and recent.max() < 0.13
    assert not torch.equal(drawn[0, 0], drawn[0, 1])  # each member draws its own minibatch
    # Eq. 8 per member: sum(w * bce) / sum(w) within the minibatch, with w = exp(-age / tau).
    weights = torch.where(drawn == 1, 1.0, math.exp(-3.0))
    per_member = torch.stack([(w * loss).sum(1) / w.sum(1) for w, loss in zip(weights, losses)])
    assert estimator.train_loss.item() == pytest.approx(per_member.mean().item(), rel=1e-5)
    unweighted = torch.stack([loss.mean(1) for loss in losses]).mean()
    assert abs(unweighted.item() - estimator.train_loss.item()) > 0.01


def test_episodes_are_stamped_with_the_update_they_finish_in():
    term = _sampler("gist", steps_per_update=4, grad_steps=1, hidden=16)
    env, generator = _env(16), torch.Generator().manual_seed(0)
    for _ in range(13):
        _step(term, env, torch.full((term.num_cells,), 0.5), generator)
    # Step 1 has no finished episode; steps 2 to 4 are update 0, 5 to 8 update 1, 9 to 12 update 2, 13 update 3.
    stamps = term.estimator.buffer_stamps[: term.estimator.buffer_fill].view(12, 16)
    assert stamps[:, 0].tolist() == [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3] and (stamps == stamps[:, :1]).all()
    assert term.estimator.env_steps == 13 and term.estimator.ppo_update == 3


def test_training_runs_inside_inference_mode():
    # Resets run inside the rollout's ``torch.inference_mode()``.
    with torch.inference_mode():
        term = _sampler("gist", steps_per_update=2, refresh_updates=1, warmup_updates=2, grad_steps=2, hidden=16)
        env, generator = _env(16), torch.Generator().manual_seed(0)
        for _ in range(8):
            _step(term, env, torch.full((term.num_cells,), 0.5), generator)
    assert term.estimator.member_std is not None and term.estimator.refreshes == 3 and term.estimator.active


def _runner(term):
    from uwlab_rl.rsl_rl.runner import AtomicOnPolicyRunner

    get = lambda name: SimpleNamespace(func=term)  # noqa: E731
    runner = object.__new__(AtomicOnPolicyRunner)
    runner.env = SimpleNamespace(unwrapped=SimpleNamespace(event_manager=SimpleNamespace(get_term_cfg=get)))
    runner.current_learning_iteration = 7
    runner.alg = SimpleNamespace(save=lambda: {}, load=lambda *a, **k: None)
    runner.logger = SimpleNamespace(save_model=lambda *a: None)
    return runner


# Three environment steps an update, a refresh every second update and a warm-up of four updates.
OPTIONS = {"steps_per_update": 3, "refresh_updates": 2, "warmup_updates": 4, "grad_steps": 3, "buffer": 300}
OPTIONS.update({"hidden": 32, "batch_size": 128})


def _trained(estimator: str, seed: int, steps: int = 30):
    term = _sampler(estimator, seed=seed, **(OPTIONS if estimator == "gist" else {}))
    env, generator = _env(16), torch.Generator().manual_seed(seed)
    truth = torch.linspace(0.1, 0.9, term.num_cells)
    for _ in range(steps):  # 30 steps are 464 episodes: the 300-episode ring buffer has wrapped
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
        fresh_env, fresh_generator = _env(16), torch.Generator()
        fresh(fresh_env, torch.arange(16), None)  # the first reset of the new process, before the checkpoint loads
        assert fresh.estimator.uniform_sampling and fresh.estimator.ppo_update == 0
        _runner(fresh).load(str(path))
        assert f"SGS_TABLE_RESTORED rank={rank}" in capsys.readouterr().out
        saved, restored = term.estimator, fresh.estimator
        assert torch.equal(fresh.success_rate, term.success_rate)
        assert torch.equal(restored.member_std, saved.member_std)
        # 30 steps of 3 are updates 0 to 9; refreshes at updates 2, 4, 6 and 8, the curriculum from update 4.
        assert (restored.episodes, restored.refreshes) == (saved.episodes, saved.refreshes) == (464, 4)
        assert restored.env_steps == saved.env_steps == 30 and restored.ppo_update == saved.ppo_update == 9
        assert restored.last_refresh_update == saved.last_refresh_update == 8
        assert restored.active and not restored.uniform_sampling  # the resumed run is past its warm-up
        for name in ("buffer_cells", "buffer_outcomes", "buffer_stamps"):
            assert torch.equal(getattr(restored, name), getattr(saved, name))
        assert restored.buffer_stamps.max() == 9
        for a, b in zip(restored.params, saved.params):
            assert torch.equal(a, b) and a.requires_grad
        # The resumed estimator continues exactly: same clock, optimiser moments and random stream, so the same
        # model after more training on the same outcomes, although the resumed process counts steps from zero.
        fresh.sampled_slots.copy_(term.sampled_slots)
        fresh.sampled_configs.copy_(term.sampled_configs)
        fresh_generator.set_state(generator.get_state())
        for step in range(7):
            torch.manual_seed(step)
            _step(term, env, truth, generator)
            torch.manual_seed(step)
            _step(fresh, fresh_env, truth, fresh_generator)
            assert torch.equal(fresh.last_sampling_probs, term.last_sampling_probs)
            assert not torch.allclose(fresh.last_sampling_probs, fresh._uniform_probs)  # never back to warm-up
        assert (env.common_step_counter, fresh_env.common_step_counter) == (37, 7)
        assert restored.env_steps == saved.env_steps == 37 and restored.ppo_update == saved.ppo_update == 12
        assert restored.refreshes == saved.refreshes == 6
        assert torch.equal(restored.buffer_stamps, saved.buffer_stamps)
        torch.testing.assert_close(fresh.success_rate, term.success_rate, atol=1e-6, rtol=0)


def test_resume_inside_warm_up_finishes_the_same_warm_up(tmp_path, _plain_checkpoints):
    path = tmp_path / "model_7.pt"
    term, env, truth, generator = _trained("gist", seed=0, steps=6)  # two of the four warm-up updates
    assert term.estimator.ppo_update == 1 and term.estimator.uniform_sampling
    _runner(term).save(str(path))
    fresh = _sampler("gist", seed=5, **OPTIONS)
    fresh_env = _env(16)
    fresh(fresh_env, torch.arange(16), None)
    _runner(fresh).load(str(path))
    assert fresh.estimator.env_steps == 6 and fresh.estimator.uniform_sampling
    uniform = []
    for _ in range(9):  # run steps 7 to 15: updates 2, 3 and 4
        _step(fresh, fresh_env, truth, generator)
        uniform.append(fresh.estimator.uniform_sampling)
    assert uniform == [True] * 6 + [False] * 3


def test_checkpoint_counts_the_steps_since_the_last_reset():
    # A checkpoint is written at the end of an update; no environment may have reset in the update's last steps.
    term, env, _, _ = _trained("gist", seed=0, steps=28)
    term._env = env
    env.common_step_counter = 30
    assert term.estimator.env_steps == 28
    state = term.sgs_state_dict()["estimator_state"]
    assert state["env_steps"] == 30 and state["steps_per_update"] == 3 and state["active"] is True
    assert term.estimator.ppo_update == 9  # the tenth update has ended; the eleventh starts with the next step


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
    wide = _sampler("gist", **{**OPTIONS, "hidden": 64})
    wide._bind(_env(16))
    with pytest.raises(RuntimeError, match="parameter shapes"):
        wide.load_sgs_state_dict(state)
    # A checkpoint of the estimator that counted refreshes instead of PPO updates, and another rollout length.
    old = {k: v for k, v in state["estimator_state"].items() if k not in ("env_steps", "steps_per_update")}
    with pytest.raises(RuntimeError, match="predates the PPO-update clock"):
        fresh.load_sgs_state_dict({**state, "estimator_state": old})
    longer = _sampler("gist", **{**OPTIONS, "steps_per_update": 4})
    longer._bind(_env(16))
    with pytest.raises(RuntimeError, match="3 environment steps per PPO update, this run counts 4"):
        longer.load_sgs_state_dict(state)
    assert longer.estimator.env_steps == 0 and not longer.estimator.active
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
    options = {"num_states": 64, "num_configs": 2, "grad_steps": 3, "hidden": 32}
    estimator, _ = _estimator(**options, seed=7)
    estimator.update(torch.arange(128), (torch.arange(128) % 2).float())
    assert estimator.refresh()
    assert torch.equal(torch.rand(4), expected)
    # The seed alone decides the model; two ranks with different seeds differ.
    again, _ = _estimator(**options, seed=7)
    other, _ = _estimator(**options, seed=8)
    for twin in (again, other):
        twin.update(torch.arange(128), (torch.arange(128) % 2).float())
        twin.refresh()
    assert torch.equal(again.predict_all()[0], estimator.predict_all()[0])
    assert not torch.equal(other.predict_all()[0], estimator.predict_all()[0])


def test_table_estimator_is_unchanged_by_the_shared_interface():
    counts = CellSuccessCounts(8, 4, 100, 1000, "cpu")
    table = TableEstimator(counts, TARGET, 4.0, num_families=4, config_width=10, seed=3, steps_per_update=32)
    assert table.state_dict() == {} and table.log_values() == {} and table.advance(5) is False
    assert table.sync(5) is None and table.kernel_eps is None and table.uniform_sampling is False
    table.load_state_dict({})
    torch.testing.assert_close(table.predict(), torch.full((8,), TARGET))


def _run_past_warm_up(term, steps: int = 18, seed: int = 5, **params):
    """Steps of the ``OPTIONS`` clock: updates 0 to 3 are warm-up, the kernel samples from update 4 (step 13)."""
    env, generator = _env(16), torch.Generator().manual_seed(seed)
    truth = torch.linspace(0.02, 0.98, term.num_cells)
    torch.manual_seed(seed)  # the cells are drawn from the global stream
    history = []
    for _ in range(steps):
        _step(term, env, truth, generator, **params)
        history.append((term.estimator.uniform_sampling, term.last_sampling_probs.clone()))
    return env, history


def test_uniform_floor_mixes_the_gist_kernel_with_uniform_draws():
    floor, params = 0.1, {"sgs_target": TARGET, "sgs_kappa": 5.0, "sgs_temperature": 2.0}
    term = _sampler("gist", seed=1, uniform_floor=floor, **OPTIONS)
    assert term.sgs_gist_uniform_floor == floor and not hasattr(term.estimator, "uniform_floor")
    env, history = _run_past_warm_up(term, **params)
    uniform = torch.full((term.num_cells,), 1.0 / term.num_cells)
    assert [warm for warm, _ in history] == [True] * 12 + [False] * 6
    for warm, probs in history[:12]:  # the warm-up is plain uniform: the floor only acts on the kernel
        assert torch.equal(probs, uniform)
    kernel = events.gist_sampling_probs(term.estimator._mean, TARGET, 5.0, 2.0, 1e-8)
    assert torch.equal(term.last_sampling_probs, (1.0 - floor) * kernel + floor / term.num_cells)
    # A sharp prediction, where the kernel alone starves the cells far from the target.
    term.estimator.refresh = lambda: False
    term.estimator._mean = torch.linspace(1e-4, 1.0 - 1e-4, term.num_cells)
    term._estimate = None
    _step(term, env, torch.full((term.num_cells,), 0.5), torch.Generator().manual_seed(0), **params)
    kernel = events.gist_sampling_probs(term.estimator._mean, TARGET, 5.0, 2.0, 1e-8)
    probs = term.last_sampling_probs
    assert torch.equal(probs, (1.0 - floor) * kernel + floor / term.num_cells)
    assert probs.sum() == pytest.approx(1.0, abs=1e-6)
    assert probs.min() >= floor / term.num_cells * (1.0 - 1e-6) and kernel.min() < 0.01 * floor / term.num_cells
    assert probs.argmax() == kernel.argmax()
    # The logged effective number of cells is that of the distribution the cells were drawn from.
    effective = float(env.extras["log"]["SGS/sampling_effective_cells"])
    assert effective == pytest.approx(float(torch.exp(-torch.xlogy(probs, probs).sum())), rel=1e-6)
    assert effective > float(torch.exp(-torch.xlogy(kernel, kernel).sum()))

    # A floor of zero, given or not, is the kernel itself at every step.
    plain = _run_past_warm_up(_sampler("gist", seed=1, **OPTIONS), **params)[1]
    zero_term = _sampler("gist", seed=1, uniform_floor=0.0, **OPTIONS)
    zero = _run_past_warm_up(zero_term, **params)[1]
    assert all(torch.equal(a[1], b[1]) for a, b in zip(plain, zero))
    assert torch.equal(
        zero_term.last_sampling_probs, events.gist_sampling_probs(zero_term.estimator._mean, TARGET, 5.0, 2.0, 1e-8)
    )
    assert not torch.equal(plain[-1][1], history[-1][1])
    for bad in (1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="sgs_gist_uniform_floor"):
            _sampler("gist", uniform_floor=bad, **OPTIONS)


def test_gist_target_moves_only_the_gist_kernel():
    params = {"sgs_target": TARGET, "sgs_kappa": 5.0, "sgs_temperature": 2.0}
    term = _sampler("gist", seed=1, target=0.5, **OPTIONS)
    assert term.sgs_gist_target == 0.5 and term.sgs_target == TARGET
    assert term.estimator.table.target == TARGET  # the prior of unvisited groups stays at sgs_target
    _run_past_warm_up(term, **params)
    mean = term.estimator._mean
    assert torch.equal(term.last_sampling_probs, events.gist_sampling_probs(mean, 0.5, 5.0, 2.0, 1e-8))
    assert not torch.equal(term.last_sampling_probs, events.gist_sampling_probs(mean, TARGET, 5.0, 2.0, 1e-8))
    # Unset, the gist kernel uses sgs_target.
    default = _sampler("gist", seed=1, **OPTIONS)
    assert default.sgs_gist_target is None
    _run_past_warm_up(default, **params)
    expected = events.gist_sampling_probs(default.estimator._mean, TARGET, 5.0, 2.0, 1e-8)
    assert torch.equal(default.last_sampling_probs, expected)
    with pytest.raises(ValueError, match="sgs_gist_target"):
        _sampler("gist", target=1.5, **OPTIONS)


def test_table_arm_ignores_the_gist_floor_and_target():
    # The table estimator with both gist options set samples bit for bit as on origin/pr51-base, and as without them.
    with_options = _sampler("table", uniform_floor=0.5, target=0.2)
    without = _sampler("table")
    assert with_options.estimator.target == TARGET
    env_a, env_b = _env(16), _env(16)
    generators = [torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)]
    truth = torch.linspace(0.0, 1.0, without.num_cells)
    for step in range(40):
        for term, env, generator in ((with_options, env_a, generators[0]), (without, env_b, generators[1])):
            torch.manual_seed(step)
            _step(term, env, truth, generator, sgs_target=TARGET, sgs_kappa=5.0, sgs_temperature=2.0)
        assert torch.equal(with_options.last_sampling_probs, without.last_sampling_probs)
        assert torch.equal(with_options.last_sampling_probs, _old_table_probs(with_options, 5.0))
    assert not torch.allclose(without.last_sampling_probs, without._uniform_probs)


@pytest.mark.parametrize("steps_before_load", [0, 5])
def test_switch_from_a_table_checkpoint_to_gist_is_opt_in_and_warms_up_from_the_resume(
    monkeypatch, tmp_path, capsys, _plain_checkpoints, steps_before_load
):
    path = tmp_path / "model_700.pt"
    table = {rank: _trained("table", seed=rank, steps=40)[0] for rank in (0, 1)}
    monkeypatch.setenv("RANK", "0")
    _runner(table[0]).save(str(path))
    monkeypatch.setenv("RANK", "1")
    _runner(table[1])._save_rank_table(str(path))
    truth = torch.linspace(0.1, 0.9, table[0].num_cells)
    for rank in (0, 1):
        monkeypatch.setenv("RANK", str(rank))
        saved = table[rank]
        # Without the opt-in the load still raises and changes nothing.
        refused = _sampler("gist", seed=9, **OPTIONS)
        refused._bind(_env(16))
        with pytest.raises(RuntimeError, match="sgs_estimator='table'; this run uses 'gist'"):
            _runner(refused).load(str(path))
        assert refused.counts.visits.sum() == 0 and refused.estimator_switch is None

        fresh = _sampler("gist", seed=9, **OPTIONS)
        fresh.sgs_allow_estimator_switch = True
        env, generator = _env(16), torch.Generator().manual_seed(rank)
        fresh._env = env
        fresh(env, torch.arange(16), None)  # the first reset of the new process, before the checkpoint loads
        for _ in range(steps_before_load):  # the clock must restart at the load, wherever this process's steps are
            _step(fresh, env, truth, generator)
        capsys.readouterr()
        _runner(fresh).load(str(path))
        out = capsys.readouterr().out
        assert f"SGS_ESTIMATOR_SWITCHED table->gist rank={rank}" in out and f"SGS_TABLE_RESTORED rank={rank}" in out
        assert fresh.estimator_switch == "table->gist"
        # The counts are the checkpoint's; the estimator is new: no model, an empty buffer and update 0.
        for name, value in saved.counts.state_dict().items():
            assert torch.equal(getattr(fresh.counts, name), value)
        estimator = fresh.estimator
        assert (estimator.episodes, estimator.buffer_fill, estimator.refreshes) == (0, 0, 0)
        assert (estimator.env_steps, estimator.ppo_update, estimator.last_refresh_update) == (0, 0, 0)
        assert estimator.member_std is None and estimator.uniform_sampling and not estimator.active
        # During the warm-up the estimate (which the gravity curriculum reads) is the restored table's.
        assert torch.equal(fresh.success_rate, saved.success_rate)

        # OPTIONS: 3 steps an update, a refresh every 2 updates, a warm-up of 4 updates. From the resume point the
        # draws are uniform for exactly 4 updates (12 steps), with refreshes at updates 2, 4, 6 and 8 after it.
        refreshes, trained = [], estimator.refresh
        estimator.refresh = lambda: (refreshes.append(estimator.ppo_update), trained())[1]
        uniform = []
        for step in range(1, 28):
            _step(fresh, env, truth, generator, sgs_target=TARGET, sgs_kappa=5.0)
            assert estimator.env_steps == step and estimator.ppo_update == (step - 1) // 3
            uniform.append(estimator.uniform_sampling)
            assert torch.equal(fresh.last_sampling_probs, fresh._uniform_probs) == (step <= 12)
        assert uniform == [True] * 12 + [False] * 15
        assert refreshes == [2, 4, 6, 8] and estimator.refreshes == 4
        assert estimator.episodes == 16 * 27 and int(estimator.buffer_stamps[:300].max()) == 8
        assert env.common_step_counter == steps_before_load + 27

        # The switched run checkpoints and resumes as an ordinary gist run, without the opt-in.
        again_path = tmp_path / f"again_{rank}" / "model_727.pt"
        again_path.parent.mkdir()
        monkeypatch.setenv("RANK", "0")
        _runner(fresh).save(str(again_path))
        again = _sampler("gist", seed=4, **OPTIONS)
        again(_env(16), torch.arange(16), None)
        _runner(again).load(str(again_path))
        assert again.estimator_switch is None and again.estimator.active
        assert (again.estimator.env_steps, again.estimator.last_refresh_update) == (27, 8)
        assert torch.equal(again.success_rate, fresh.success_rate)


def test_switch_opt_in_covers_only_table_to_gist(tmp_path, _plain_checkpoints):
    path = tmp_path / "model_7.pt"
    _runner(_trained("gist", seed=0)[0]).save(str(path))
    fresh = _sampler("table")
    fresh.sgs_allow_estimator_switch = True
    fresh._bind(_env(16))
    with pytest.raises(RuntimeError, match="sgs_estimator='gist'; this run uses 'table'"):
        _runner(fresh).load(str(path))
    assert fresh.counts.visits.sum() == 0 and fresh.estimator_switch is None
    # A gist estimator that has already trained cannot be switched under.
    table_path = tmp_path / "table" / "model_7.pt"
    table_path.parent.mkdir()
    _runner(_trained("table", seed=0)[0]).save(str(table_path))
    late = _trained("gist", seed=0)[0]
    late.sgs_allow_estimator_switch = True
    visits = late.counts.visits.clone()
    with pytest.raises(RuntimeError, match="already trained"):
        _runner(late).load(str(table_path))
    assert torch.equal(late.counts.visits, visits) and late.estimator.active


@pytest.mark.parametrize("estimator, switch", [("table", False), ("gist", True)])
def test_rank_without_saved_state_starts_empty(monkeypatch, tmp_path, capsys, _plain_checkpoints, estimator, switch):
    # A checkpoint of a 3-rank table run (rank 0 inside it, ranks 1 and 2 beside it) resumed on 5 ranks.
    path = tmp_path / "model_700.pt"
    for rank in (0, 1, 2):
        monkeypatch.setenv("RANK", str(rank))
        runner = _runner(_trained("table", seed=rank)[0])
        runner.save(str(path)) if rank == 0 else runner._save_rank_table(str(path))
    for rank in range(5):
        monkeypatch.setenv("RANK", str(rank))
        fresh = _sampler(estimator, **(OPTIONS if estimator == "gist" else {}))
        fresh.sgs_allow_estimator_switch = switch
        fresh(_env(16), torch.arange(16), None)
        capsys.readouterr()
        _runner(fresh).load(str(path))
        out = capsys.readouterr().out
        if rank < 3:
            assert f"SGS_TABLE_RESTORED rank={rank}" in out and "SGS_NO_SAVED_STATE" not in out
            assert (f"SGS_ESTIMATOR_SWITCHED table->gist rank={rank}" in out) == switch
            assert fresh.counts.visits.sum() > 0
        else:
            assert f"SGS_NO_SAVED_STATE rank={rank}; starting empty" in out
            assert "SGS_TABLE_RESTORED" not in out and "SGS_ESTIMATOR_SWITCHED" not in out
            assert fresh.counts.visits.sum() == 0 and fresh.counts.group_visits.sum() == 0
            assert fresh.estimator_switch is None
            torch.testing.assert_close(fresh.success_rate, torch.full((fresh.num_cells,), TARGET))
        if estimator == "gist":  # every rank, restored or not, starts the gist warm-up at update 0
            assert fresh.estimator.uniform_sampling and fresh.estimator.ppo_update == 0
            assert fresh.estimator.buffer_fill == 0
            env, history = _run_past_warm_up(fresh)
            assert [warm for warm, _ in history] == [True] * 12 + [False] * 6
