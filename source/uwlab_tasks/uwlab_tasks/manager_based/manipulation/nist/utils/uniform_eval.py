# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A fixed, uniform list of (reset state, vision config) cells for evaluation, and its success tables.

Training draws cells from a sampler that adapts to the policy, so the success it logs is measured on other cells for
every run. An evaluation instead fixes the cells up front: every (reset family, vision config) group gets the same
number of episodes, the list depends only on the reset bank's family tags and a seed, and every episode in the list
runs once to its end, however long it takes. :class:`CellSchedule` hands the list to environments as they reset
(through ``reset_accumulator.draw_cells``) and reads each finished episode's outcome where the sampler reads it.
"""

from __future__ import annotations

import hashlib
import math
import torch


def uniform_design(tags: torch.Tensor, num_families: int, num_configs: int, per_group: int, seed: int) -> torch.Tensor:
    """``(num_families * num_configs * per_group,)`` cells, ``per_group`` per (family, config) group, shuffled.

    ``tags`` is the family of every bank state. A cell is ``slot * num_configs + config``. Within a group the states
    are drawn without replacement, so no cell repeats. The result depends only on the arguments.
    """
    tags = tags.cpu()
    generator = torch.Generator().manual_seed(seed)
    cells = []
    for family in range(num_families):
        slots = (tags == family).nonzero(as_tuple=True)[0]
        if per_group > len(slots):
            raise ValueError(f"Family {family} has {len(slots)} states, fewer than {per_group} episodes per group")
        for config in range(num_configs):
            chosen = slots[torch.randperm(len(slots), generator=generator)[:per_group]]
            cells.append(chosen * num_configs + config)
    cells = torch.cat(cells)
    return cells[torch.randperm(len(cells), generator=generator)]


def design_sha256(cells: torch.Tensor) -> str:
    """Checksum of a design, to show that two evaluations ran the same list."""
    return hashlib.sha256(cells.cpu().to(torch.int64).numpy().tobytes()).hexdigest()


def wilson_interval(successes: int, trials: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion (95% by default); ``(0, 1)`` without trials."""
    if trials <= 0:
        return 0.0, 1.0
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


class CellSchedule:
    """Run a fixed list of cells once each and keep every episode's outcome.

    Install with :meth:`install`. Until :meth:`start` and after the list is used up, resets draw cells uniformly and
    those episodes are not counted. The sampler's estimates are frozen: outcomes are kept here and not recorded there.
    """

    def __init__(self, accumulator, cells: torch.Tensor, success_term: str = "success"):
        self.accumulator = accumulator
        self.success_term = success_term
        device = accumulator.sampled_slots.device
        self.cells = cells.to(device)
        self.env_episode = torch.full_like(accumulator.sampled_slots, -1)
        self.term_names: list[str] = []
        self._next = len(self.cells)  # not started
        self.start_calls = 0

    def install(self) -> None:
        self.accumulator.draw_cells = self._draw
        self.accumulator.record_outcomes = lambda cells, outcomes: None

    def start(self, term_names: list[str]) -> None:
        """Begin the list at its first cell; call right before resetting every environment."""
        n, device = len(self.cells), self.cells.device
        self.term_names = list(term_names)
        self.env_episode.fill_(-1)
        self._next = 0
        self.start_calls += 1
        self.finished = torch.zeros(n, dtype=torch.bool, device=device)
        self.success = torch.zeros(n, dtype=torch.bool, device=device)
        self.length = torch.zeros(n, dtype=torch.long, device=device)
        self.terms = torch.zeros(n, len(self.term_names), dtype=torch.bool, device=device)

    @property
    def num_finished(self) -> int:
        return int(self.finished.sum())

    @property
    def done(self) -> bool:
        return self._next >= len(self.cells) and bool(self.finished.all())

    def _draw(self, env, env_ids: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        # Outcomes of the episodes these environments just ended, read where and when the sampler reads them.
        previous = self.env_episode[env_ids]
        counted = previous >= 0
        if counted.any():
            episodes, ids = previous[counted], env_ids[counted]
            if self.finished[episodes].any():
                raise RuntimeError("An evaluation episode finished twice")
            self.finished[episodes] = True
            self.success[episodes] = env.termination_manager.get_term(self.success_term)[ids].bool()
            self.length[episodes] = env.episode_length_buf[ids].to(self.length.dtype)
            for column, name in enumerate(self.term_names):
                self.terms[episodes, column] = env.termination_manager.get_term(name)[ids].bool()
        # Next cells: the list in order, then uncounted uniform draws once it is used up.
        take = min(len(env_ids), len(self.cells) - self._next)
        cells = torch.multinomial(probs, len(env_ids), replacement=True)
        self.env_episode[env_ids] = -1
        if take > 0:
            episodes = torch.arange(self._next, self._next + take, device=cells.device)
            cells[:take] = self.cells[episodes]
            self.env_episode[env_ids[:take]] = episodes
            self._next += take
        return cells


def summarize(
    cells: torch.Tensor,
    tags: torch.Tensor,
    success: torch.Tensor,
    family_names: list[str],
    config_names: list[str],
) -> dict:
    """Success per (family, config) group and the family, config and overall marginals, each with its 95% interval."""
    cells, success = cells.cpu(), success.cpu().bool()
    num_configs = len(config_names)
    family = tags.cpu()[torch.div(cells, num_configs, rounding_mode="floor")]
    config = cells % num_configs

    def row(mask: torch.Tensor) -> dict:
        n, k = int(mask.sum()), int(success[mask].sum())
        low, high = wilson_interval(k, n)
        return {"episodes": n, "successes": k, "success": k / n if n else float("nan"), "ci95": [low, high]}

    groups = {
        f_name: {c_name: row((family == f) & (config == c)) for c, c_name in enumerate(config_names)}
        for f, f_name in enumerate(family_names)
    }
    return {
        "groups": groups,
        "families": {name: row(family == f) for f, name in enumerate(family_names)},
        "configs": {name: row(config == c) for c, name in enumerate(config_names)},
        "overall": row(torch.ones_like(success)),
    }


def markdown_table(summary: dict, title: str) -> str:
    """Family x config success table in percent with ``[low, high]`` 95% intervals and episode counts."""

    def cell(r: dict) -> str:
        return f"{100 * r['success']:.1f} [{100 * r['ci95'][0]:.1f}, {100 * r['ci95'][1]:.1f}] n={r['episodes']}"

    configs = list(summary["configs"])
    lines = [f"### {title}", "", "| family | " + " | ".join(configs) + " | all configs |"]
    lines.append("|" + "---|" * (len(configs) + 2))
    for family, by_config in summary["groups"].items():
        cells = [cell(by_config[c]) for c in configs] + [cell(summary["families"][family])]
        lines.append(f"| {family} | " + " | ".join(cells) + " |")
    cells = [cell(summary["configs"][c]) for c in configs] + [cell(summary["overall"])]
    lines.append("| all families | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
