# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Success bookkeeping and estimates for the reset sampler's cells.

A cell is one (reset-bank state, vision config) pair and a group is one (reset family, vision config) pair.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

PREDICTION_FLOOR = 0.01
"""The logged log loss clamps every estimator's predictions to ``[floor, 1 - floor]``."""

GIST_PREDICTION_FLOOR = 1e-4
"""The learned estimator's cached predictions are clamped to ``[floor, 1 - floor]``."""


class CellSuccessCounts:
    """Recent successes and visits of every cell and of every group, two floats each.

    Counts are plain sums until a cell (group) has ``history_len`` (``group_horizon``) visits. From then on both are
    scaled back to that many visits before each new outcome counts, so the rate is an average over about that many
    recent episodes. Memory is 8 bytes per cell whatever the history length.
    """

    def __init__(self, num_cells: int, num_groups: int, history_len: int, group_horizon: int, device):
        self.history_len, self.group_horizon = float(history_len), float(group_horizon)
        self.successes = torch.zeros(num_cells, device=device)
        self.visits = torch.zeros(num_cells, device=device)
        self.group_successes = torch.zeros(num_groups, device=device)
        self.group_visits = torch.zeros(num_groups, device=device)
        # Group of each cell. All zeros until the sampler knows the family of every bank state; harmless before
        # then, since no group has outcomes yet.
        self.cell_group = torch.zeros(num_cells, dtype=torch.long, device=device)

    @staticmethod
    def _add(successes: torch.Tensor, visits: torch.Tensor, index: torch.Tensor, outcomes: torch.Tensor, cap: float):
        successes.index_add_(0, index, outcomes)
        visits.index_add_(0, index, torch.ones_like(outcomes))
        seen = visits[index]
        # Repeated indices write the same value, so the result does not depend on the order within the batch.
        successes[index] = successes[index] * (cap / seen).clamp(max=1.0)
        visits[index] = seen.clamp(max=cap)

    def update(self, cells: torch.Tensor, outcomes: torch.Tensor) -> None:
        """Record the outcomes (0 or 1) of finished episodes that ran ``cells``; repeated cells are allowed."""
        outcomes = outcomes.to(self.successes)
        self._add(self.successes, self.visits, cells, outcomes, self.history_len)
        self._add(self.group_successes, self.group_visits, self.cell_group[cells], outcomes, self.group_horizon)

    def state_dict(self) -> dict[str, torch.Tensor]:
        names = ("successes", "visits", "group_successes", "group_visits")
        return {name: getattr(self, name).detach().cpu().clone() for name in names}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> str | None:
        """Restore :meth:`state_dict`. Returns what does not fit, leaving the counts untouched, or None."""
        for name in ("successes", "visits", "group_successes", "group_visits"):
            if name not in state:
                return f"no '{name}'"
            if state[name].shape != getattr(self, name).shape:
                return f"'{name}' has shape {tuple(state[name].shape)}, expected {tuple(getattr(self, name).shape)}"
        for name in ("successes", "visits", "group_successes", "group_visits"):
            getattr(self, name).copy_(state[name].to(getattr(self, name)))
        return None


class TableEstimator:
    """Per-cell success estimate from the counts, pulled toward the cell's group rate.

    ``estimate = (successes_cell + m * group_rate) / (visits_cell + m)`` with ``m = prior_visits``: an unvisited cell
    sits at its group's rate and ``m = 0`` gives the plain per-cell mean. The group rate is
    ``(successes_group + m * target) / (visits_group + m)``, so it is the target before the group has outcomes.

    This is the sampler's estimator interface. Another estimator (chosen by ``sgs_estimator``) is built with the same
    arguments, receives every finished episode through :meth:`update` and returns one prediction per cell from
    :meth:`predict`.
    """

    kernel_eps: float | None = None
    """None: the sampler applies its own kernel with ``sgs_eps``. A number selects the GIST kernel with that eps."""
    uniform_sampling = False
    """True while the sampler must draw cells uniformly instead of from the kernel."""

    def __init__(self, counts: CellSuccessCounts, target: float, prior_visits: float, **unused):
        self.counts, self.target, self.prior_visits = counts, float(target), float(prior_visits)

    def bind(self, bank, num_states: int, config_ids: torch.Tensor) -> None:
        """Called once the reset bank is complete; the table needs nothing from it."""

    def update(self, cells: torch.Tensor, outcomes: torch.Tensor) -> None:
        """The table reads the counts, which the sampler has already updated."""

    def advance(self, step: int) -> bool:
        """Called with the environment step count at every reset; True when the predictions changed."""
        return False

    def sync(self, step: int) -> None:
        """Called with the environment step count before a checkpoint is written."""

    def log_values(self) -> dict[str, torch.Tensor]:
        return {}

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        """Restore :meth:`state_dict`; raises when ``state`` does not fit."""

    def group_rate(self) -> torch.Tensor:
        """``(groups,)`` recent success rate of each group."""
        counts, m = self.counts, self.prior_visits
        total = counts.group_visits + m
        rate = (counts.group_successes + m * self.target) / total.clamp_min(1e-12)
        return torch.where(total > 0, rate, torch.full_like(rate, self.target))

    def predict(self) -> torch.Tensor:
        """``(cells,)`` estimated success of an episode started from each cell."""
        counts, m = self.counts, self.prior_visits
        prior = self.group_rate()[counts.cell_group]
        total = counts.visits + m
        return torch.where(total > 0, (counts.successes + m * prior) / total.clamp_min(1e-12), prior)


class PrequentialScore:
    """How well an estimator predicted the last ``window`` finished episodes, each scored before it was learned."""

    def __init__(self, window: int, device):
        self.window, self.count = int(window), 0
        self.predictions = torch.zeros(self.window, device=device)
        self.outcomes = torch.zeros(self.window, device=device)

    def add(self, predictions: torch.Tensor, outcomes: torch.Tensor) -> None:
        predictions, outcomes = predictions[-self.window :], outcomes[-self.window :].to(self.outcomes)
        index = (self.count + torch.arange(len(outcomes), device=self.outcomes.device)) % self.window
        self.predictions[index], self.outcomes[index] = predictions.to(self.predictions), outcomes
        self.count += len(outcomes)

    def values(self) -> dict[str, torch.Tensor]:
        """Brier score, log loss and the mean prediction next to the mean outcome; empty before any episode."""
        n = min(self.count, self.window)
        if n == 0:
            return {}
        p, y = self.predictions[:n], self.outcomes[:n]
        return {
            "SGS/estimator_brier": ((p - y) ** 2).mean(),
            "SGS/estimator_logloss": F.binary_cross_entropy(p.clamp(PREDICTION_FLOOR, 1.0 - PREDICTION_FLOOR), y),
            "SGS/estimator_mean_pred": p.mean(),
            "SGS/estimator_mean_outcome": y.mean(),
        }


class GistEstimator:
    """Success of a cell predicted from a descriptor of the cell by an MLP ensemble, as in GIST (arXiv 2612.22333).

    Cells with similar descriptors share evidence. The descriptor of cell (state, config) is the bank state's vector
    standardised over the bank (constant dimensions dropped, clipped to +-5), a one-hot of its reset family, a one-hot
    of its grasp keypoint and a one-hot of the vision config. It is never built per cell: the first layer is applied
    to the ``(states, d_s)`` state features and to the ``(configs, d_c)`` config features separately and the two are
    summed, which equals the layer applied to their concatenation.

    The ``members`` independently initialised MLPs (``layers`` hidden layers of ``hidden`` units, ReLU) are stacked
    along a leading dimension. Time is counted in PPO updates of ``steps_per_update`` environment steps: update ``u``
    is the ``u``-th rollout, and it continues across a resume. Finished episodes go into a ring buffer stamped with
    the update they finished in. At the first reset of every ``refresh_updates``-th update each member takes
    ``grad_steps`` Adam steps, each on its own minibatch drawn uniformly with replacement from the buffer, on the
    binary cross-entropy weighted by ``exp(-(u - stamp) / tau)`` and normalised per minibatch; then the mean member
    probability of every cell is cached, clamped to ``[1e-4, 1 - 1e-4]``.

    During the first ``warmup_updates`` updates the sampler draws cells uniformly (:attr:`uniform_sampling`) while
    the ensemble already trains, and :meth:`predict` returns the table estimate. From the first refresh at or after
    ``warmup_updates`` on, :meth:`predict` returns the cached ensemble prediction and the sampler applies the GIST
    kernel with ``eps``.

    Random numbers come from the estimator's own generator, so it does not shift the environment's random stream.
    """

    def __init__(
        self,
        counts: CellSuccessCounts,
        target: float,
        prior_visits: float,
        *,
        num_families: int = 1,
        config_width: int = 1,
        seed: int = 0,
        steps_per_update: int | None = None,
        buffer: int = 1_000_000,
        tau: float = 100.0,
        refresh_updates: int = 5,
        grad_steps: int = 20,
        warmup_updates: int = 20,
        batch_size: int = 4096,
        learning_rate: float = 3e-4,
        members: int = 5,
        hidden: int = 256,
        layers: int = 3,
        eps: float = 1e-8,
        chunk_states: int = 2048,
    ):
        if steps_per_update is None or int(steps_per_update) < 1:
            raise ValueError(
                "The gist estimator counts time in PPO updates: set sgs_gist_steps_per_update to the agent's"
                " num_steps_per_env"
            )
        if int(refresh_updates) < 1 or int(layers) < 1:
            raise ValueError("sgs_gist_refresh_updates and sgs_gist_layers must be at least 1")
        self.table = TableEstimator(counts, target, prior_visits)
        self.counts, self.device = counts, counts.successes.device
        self.num_families, self.config_width = int(num_families), int(config_width)
        self.steps_per_update = int(steps_per_update)
        self.capacity, self.tau, self.refresh_updates = int(buffer), float(tau), int(refresh_updates)
        self.grad_steps, self.warmup_updates, self.batch_size = int(grad_steps), int(warmup_updates), int(batch_size)
        self.learning_rate, self.members, self.hidden = float(learning_rate), int(members), int(hidden)
        self.layers, self.kernel_eps, self.chunk_states = int(layers), float(eps), int(chunk_states)
        with torch.inference_mode(False):  # resets run inside the rollout's inference mode; training cannot
            self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
            self.buffer_cells = torch.zeros(self.capacity, dtype=torch.long, device=self.device)
            self.buffer_outcomes = torch.zeros(self.capacity, device=self.device)
            self.buffer_stamps = torch.zeros(self.capacity, dtype=torch.long, device=self.device)
            self.train_loss = torch.zeros((), device=self.device)
        self.episodes = 0  # finished episodes received so far; the ring buffer holds the last ``capacity``
        self.refreshes = 0  # refreshes that trained
        self.env_steps = 0  # environment steps of the whole run, across resumes
        self.last_refresh_update = 0
        self.active = False  # True once the ensemble's prediction drives the sampler
        self._last_step = 0
        self._mean: torch.Tensor | None = None  # cached prediction; None until the ensemble has trained
        self._std: torch.Tensor | None = None
        self.params: list[torch.Tensor] | None = None

    def bind(self, bank, num_states: int, config_ids: torch.Tensor) -> None:
        """Build the descriptor parts from the complete reset bank and initialise the ensemble."""
        with torch.inference_mode(False):
            states = bank.data[:num_states].to(self.device, torch.float32).clone()
            mean, std = states.mean(0), states.var(0, unbiased=False).sqrt()
            varying = std > 1e-8
            standardised = ((states[:, varying] - mean[varying]) / std[varying]).clamp(-5.0, 5.0)
            tags = bank.tags[:num_states].to(self.device).clamp_min(0)
            keypoints = bank.keypoints[:num_states].to(self.device).clamp_min(0)
            family = F.one_hot(tags, self.num_families)
            keypoint = F.one_hot(keypoints, int(keypoints.max()) + 1)
            self.state_features = torch.cat([standardised, family.float(), keypoint.float()], dim=1)
            self.config_features = F.one_hot(config_ids.to(self.device), self.config_width).float()
            self.num_states, self.num_configs = num_states, len(config_ids)
            if self.num_states * self.num_configs != self.counts.visits.numel():
                raise RuntimeError("The reset bank and the vision configs do not span the sampler's cells")
            self.descriptor_width = self.state_features.shape[1] + self.config_features.shape[1]
            widths = [self.descriptor_width] + [self.hidden] * self.layers + [1]
            self.params = []
            for fan_in, fan_out in zip(widths[:-1], widths[1:]):
                # weight (members, in, out) and bias (members, 1, out) of each layer
                for shape in ((self.members, fan_in, fan_out), (self.members, 1, fan_out)):
                    values = torch.rand(shape, generator=self.generator, device=self.device) * 2.0 - 1.0
                    self.params.append((values * fan_in**-0.5).requires_grad_())
            self.optimizer = torch.optim.Adam(self.params, lr=self.learning_rate)
        print(
            f"SGS_GIST_DESCRIPTOR width={self.descriptor_width} state={standardised.shape[1]}"
            f" family={family.shape[1]} keypoint={keypoint.shape[1]} config={self.config_width}"
            f" members={self.members} hidden={self.layers}x{self.hidden}"
            f" steps_per_update={self.steps_per_update} refresh_updates={self.refresh_updates}"
            f" warmup_updates={self.warmup_updates} tau={self.tau:g} buffer={self.capacity}",
            flush=True,
        )

    def _head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Logits ``(members, n)`` from the first layer's pre-activation ``(members, n, hidden)``."""
        hidden = F.relu(hidden)
        for weight, bias in zip(self.params[2:-2:2], self.params[3:-2:2]):
            hidden = F.relu(hidden @ weight + bias)
        return (hidden @ self.params[-2] + self.params[-1]).squeeze(-1)

    def _logits(self, slots: torch.Tensor, configs: torch.Tensor) -> torch.Tensor:
        """``(members, n)`` logits of the cells (``slots``, ``configs``), each ``(n,)`` or one row per member."""
        w1, b1 = self.params[:2]
        split = self.state_features.shape[1]
        return self._head(
            self.state_features[slots] @ w1[:, :split] + self.config_features[configs] @ w1[:, split:] + b1
        )

    @torch.no_grad()
    def predict_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(cells,)`` mean and standard deviation over members of every cell's success probability, unclamped."""
        w1, b1 = self.params[:2]
        split = self.state_features.shape[1]
        from_state = self.state_features @ w1[:, :split]  # (members, states, hidden)
        from_config = self.config_features @ w1[:, split:] + b1  # (members, configs, hidden)
        mean = torch.empty(self.num_states, self.num_configs, device=self.device)
        std = torch.empty_like(mean)
        for start in range(0, self.num_states, self.chunk_states):
            hidden = from_state[:, start : start + self.chunk_states, None] + from_config[:, None]
            probs = torch.sigmoid(self._head(hidden.flatten(1, 2))).view(self.members, -1, self.num_configs)
            mean[start : start + self.chunk_states] = probs.mean(0)
            std[start : start + self.chunk_states] = probs.std(0) if self.members > 1 else 0.0
        return mean.flatten(), std.flatten()

    def _cache(self) -> None:
        mean, self._std = self.predict_all()
        self._mean = mean.clamp(GIST_PREDICTION_FLOOR, 1.0 - GIST_PREDICTION_FLOOR)

    @property
    def ppo_update(self) -> int:
        """Index of the PPO update whose rollout the latest counted environment step belongs to."""
        return max(self.env_steps - 1, 0) // self.steps_per_update

    @property
    def uniform_sampling(self) -> bool:
        """True during warm-up: the sampler draws cells uniformly."""
        return not self.active

    def update(self, cells: torch.Tensor, outcomes: torch.Tensor) -> None:
        """Append finished episodes to the ring buffer, stamped with the current PPO update."""
        cells, outcomes = cells[-self.capacity :], outcomes[-self.capacity :]
        index = (self.episodes + torch.arange(len(cells), device=self.device)) % self.capacity
        self.buffer_cells[index] = cells.to(self.device)
        self.buffer_outcomes[index] = outcomes.to(self.buffer_outcomes)
        self.buffer_stamps[index] = self.ppo_update
        self.episodes += len(cells)

    @property
    def buffer_fill(self) -> int:
        return min(self.episodes, self.capacity)

    def sync(self, step: int) -> None:
        """Count the environment steps up to ``step``; a step count below the last one has restarted from zero."""
        self.env_steps += step - self._last_step if step >= self._last_step else step
        self._last_step = step

    def restart(self, step: int) -> None:
        """Start from nothing at environment step ``step`` of this process: empty buffer, update 0, warm-up ahead.

        For a run that resumes a checkpoint without gist state (the sampler's opt-in estimator switch). The ensemble
        keeps its initialisation, so this must come before the first refresh.
        """
        self.episodes = self.refreshes = self.env_steps = self.last_refresh_update = 0
        self.active, self._last_step = False, int(step)
        self._mean = self._std = None
        with torch.inference_mode(False):
            self.train_loss = torch.zeros((), device=self.device)

    def advance(self, step: int) -> bool:
        """Refresh at the first call in every ``refresh_updates``-th PPO update; True if it trained."""
        self.sync(step)
        update = self.ppo_update
        if update // self.refresh_updates <= self.last_refresh_update // self.refresh_updates:
            return False
        self.last_refresh_update = update
        return self.refresh()

    def refresh(self) -> bool:
        """Train on the buffer and recompute the cached prediction; nothing to do while the buffer is empty."""
        fill, update = self.buffer_fill, self.ppo_update
        if fill == 0:
            return False
        with torch.inference_mode(False), torch.enable_grad():
            # One uniform minibatch per member and gradient step.
            index = torch.randint(
                fill, (self.grad_steps, self.members, self.batch_size), generator=self.generator, device=self.device
            )
            losses = []
            for rows in index:
                cells, outcomes = self.buffer_cells[rows], self.buffer_outcomes[rows]
                age = (update - self.buffer_stamps[rows]).float()
                # exp(-age / tau) up to a factor per minibatch, which the normalisation removes; this form cannot
                # underflow to an all-zero minibatch.
                weights = torch.exp(-(age - age.min(dim=1, keepdim=True).values) / self.tau)
                slots = torch.div(cells, self.num_configs, rounding_mode="floor")
                logits = self._logits(slots, cells % self.num_configs)
                loss = F.binary_cross_entropy_with_logits(logits, outcomes, reduction="none")
                loss = (weights * loss).sum(1) / weights.sum(1)  # one loss per member
                self.optimizer.zero_grad(set_to_none=True)
                loss.sum().backward()
                self.optimizer.step()
                losses.append(loss.detach().mean())
            if losses:
                self.train_loss = torch.stack(losses).mean()
            self._cache()
        self.refreshes += 1
        self.active = self.active or update >= self.warmup_updates
        return True

    def group_rate(self) -> torch.Tensor:
        return self.table.group_rate()

    def predict(self) -> torch.Tensor:
        """``(cells,)`` cached ensemble prediction, or the table estimate during warm-up."""
        return self._mean if self.active else self.table.predict()

    @property
    def member_std(self) -> torch.Tensor | None:
        """``(cells,)`` standard deviation over members at the last refresh; None before the first."""
        return self._std

    def log_values(self) -> dict[str, torch.Tensor]:
        """Training loss, buffer fill and two summaries of the ensemble's own prediction (zero before it trains)."""
        zero = torch.zeros((), device=self.device)
        return {
            "SGS/gist_train_loss": self.train_loss,
            "SGS/gist_ensemble_std_mean": self._std.mean() if self._std is not None else zero,
            "SGS/gist_buffer_fill": torch.tensor(float(self.buffer_fill), device=self.device),
            "SGS/gist_frac_pred_below_3pct": (self._mean < 0.03).float().mean() if self._mean is not None else zero,
        }

    def state_dict(self) -> dict:
        fill = self.buffer_fill
        optimizer = self.optimizer.state_dict()
        optimizer["state"] = {
            key: {name: value.detach().cpu().clone() if torch.is_tensor(value) else value for name, value in s.items()}
            for key, s in optimizer["state"].items()
        }
        return {
            "params": [p.detach().cpu().clone() for p in self.params],
            "optimizer": optimizer,
            "generator": self.generator.get_state(),
            "buffer_cells": self.buffer_cells[:fill].cpu().clone(),
            "buffer_outcomes": self.buffer_outcomes[:fill].cpu().clone(),
            "buffer_stamps": self.buffer_stamps[:fill].cpu().clone(),
            "episodes": self.episodes,
            "refreshes": self.refreshes,
            "env_steps": self.env_steps,
            "steps_per_update": self.steps_per_update,
            "last_refresh_update": self.last_refresh_update,
            "active": self.active,
            "trained": self._mean is not None,
            "train_loss": float(self.train_loss),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore :meth:`state_dict`; raises when ``state`` does not fit, leaving the estimator untouched."""
        if self.params is None:
            raise RuntimeError("The gist estimator restores only after the reset bank is bound")
        if not state or "params" not in state:
            raise RuntimeError("The checkpoint holds no gist estimator state")
        if "env_steps" not in state:
            raise RuntimeError("The checkpoint's gist estimator predates the PPO-update clock and cannot be resumed")
        shapes, expected = [tuple(p.shape) for p in state["params"]], [tuple(p.shape) for p in self.params]
        if shapes != expected:
            raise RuntimeError(f"Saved gist ensemble has parameter shapes {shapes}, expected {expected}")
        if int(state["steps_per_update"]) != self.steps_per_update:
            raise RuntimeError(
                f"Saved gist estimator counted {state['steps_per_update']} environment steps per PPO update, this"
                f" run counts {self.steps_per_update}"
            )
        fill = len(state["buffer_cells"])
        if fill > self.capacity or fill != min(state["episodes"], self.capacity):
            raise RuntimeError(f"Saved gist buffer holds {fill} episodes, which does not fit capacity {self.capacity}")
        if fill and int(state["buffer_cells"].max()) >= self.num_states * self.num_configs:
            raise RuntimeError("Saved gist buffer names cells outside the sampler's table")
        with torch.inference_mode(False):
            with torch.no_grad():
                for param, saved in zip(self.params, state["params"]):
                    param.copy_(saved.to(param))
            self.optimizer.load_state_dict(state["optimizer"])
            self.generator.set_state(state["generator"].cpu())  # a checkpoint loaded with map_location moves it
            for name in ("buffer_cells", "buffer_outcomes", "buffer_stamps"):
                getattr(self, name)[:fill] = state[name].to(getattr(self, name))
            self.train_loss = torch.tensor(state["train_loss"], device=self.device)
            self.episodes, self.refreshes = int(state["episodes"]), int(state["refreshes"])
            # The step count of this process (``_last_step``) stays: steps after the load add to the saved total.
            self.env_steps, self.last_refresh_update = int(state["env_steps"]), int(state["last_refresh_update"])
            self.active = bool(state["active"])
            self._mean = self._std = None
            if state["trained"]:
                self._cache()


SGS_ESTIMATORS = {"table": TableEstimator, "gist": GistEstimator}
"""Estimators the reset sampler can use, by their ``sgs_estimator`` name."""
