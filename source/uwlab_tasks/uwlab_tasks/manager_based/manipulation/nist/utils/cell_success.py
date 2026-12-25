# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Success bookkeeping and estimates for the reset sampler's cells.

A cell is one (reset-bank state, vision config) pair and a group is one (reset family, vision config) pair.
"""

from __future__ import annotations

import torch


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

    def __init__(self, counts: CellSuccessCounts, target: float, prior_visits: float):
        self.counts, self.target, self.prior_visits = counts, float(target), float(prior_visits)

    def update(self, cells: torch.Tensor, outcomes: torch.Tensor) -> None:
        """The table reads the counts, which the sampler has already updated."""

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


SGS_ESTIMATORS = {"table": TableEstimator}
"""Estimators the reset sampler can use, by their ``sgs_estimator`` name."""
