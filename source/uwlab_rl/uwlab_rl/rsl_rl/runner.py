# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL on-policy runner with atomic checkpoints and environment curriculum state.

Usable with any manager-based task: the curriculum part only acts on the terms it finds
(a ``gravity`` curriculum term and a ``reset_positioning`` event term with ``sgs_state_dict``,
as in the NIST assembly tasks) and is skipped otherwise.

Each rank samples its own reset bank, so each rank keeps its own SGS table: rank 0's is inside the checkpoint under
its rank, and every other rank writes ``rank_<k>/sgs_<checkpoint name>.pt`` next to the checkpoint.
"""

import os
import torch
from pathlib import Path

from rsl_rl.runners import OnPolicyRunner


def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _sgs_sampler(env):
    """The environment's reset sampler, or None when it has none."""
    try:
        reset = env.event_manager.get_term_cfg("reset_positioning").func
    except (AttributeError, ValueError, KeyError):
        return None
    return reset if hasattr(reset, "sgs_state_dict") else None


def _sgs_sidecar(path: str | os.PathLike, rank: int) -> Path:
    """Where rank ``rank`` keeps the SGS table that belongs to checkpoint ``path``."""
    path = Path(path)
    return path.parent / f"rank_{rank}" / f"sgs_{path.name}"


def _curriculum_state(env) -> dict:
    """Gravity-curriculum progress and this rank's SGS cell table held by the environment."""
    state = {}
    try:
        gravity = env.curriculum_manager.cfg.gravity.func
        state["gravity_difficulties"] = gravity.current_adr_difficulties.detach().cpu().clone()
        state["gravity_frac"] = float(gravity.difficulty_frac)
    except (AttributeError, ValueError, KeyError):
        pass
    reset = _sgs_sampler(env)
    if reset is not None:
        state["sgs_cells"] = {_rank(): reset.sgs_state_dict()}
    return state


def _restore_curriculum_state(env, state: dict, path: str | os.PathLike | None = None) -> None:
    """Restore :func:`_curriculum_state`; ``path`` is the checkpoint, next to which other ranks keep their tables."""
    # the gravity term is None when playing with the curriculum disabled (env.curriculum.gravity=null)
    if "gravity_frac" in state and getattr(env.curriculum_manager.cfg, "gravity", None) is not None:
        gravity = env.curriculum_manager.cfg.gravity.func
        saved = state["gravity_difficulties"].to(gravity.current_adr_difficulties)
        if saved.shape == gravity.current_adr_difficulties.shape:
            gravity.current_adr_difficulties.copy_(saved)
        else:  # different environments per rank: keep the mean difficulty
            gravity.current_adr_difficulties.fill_(float(saved.mean()))
        gravity.difficulty_frac = float(state["gravity_frac"])
        gravity._publish_progress(env)
    reset = _sgs_sampler(env)
    if reset is not None and ("sgs_cells" in state or "sgs_success_rate" in state):
        rank = _rank()
        table = state.get("sgs_cells", {}).get(rank)
        if table is None and path is not None and _sgs_sidecar(path, rank).is_file():
            table = torch.load(_sgs_sidecar(path, rank), weights_only=False)
        problem = "no table saved for this rank" if table is None else reset.load_sgs_state_dict(table)
        if problem:
            print(f"WARNING: SGS TABLE NOT RESTORED for rank {rank} ({problem}); the sampler starts empty", flush=True)
            if table is None and "sgs_cells" in state:
                # A resume on more ranks than the checkpoint's run had: the extra ranks have nothing to restore.
                print(f"SGS_NO_SAVED_STATE rank={rank}; starting empty", flush=True)
        else:
            if getattr(reset, "estimator_switch", None):  # opt-in: counts restored, the new estimator starts fresh
                print(f"SGS_ESTIMATOR_SWITCHED {reset.estimator_switch} rank={rank}", flush=True)
            cells_visited = int((table["counts"]["visits"] > 0).sum())
            print(f"SGS_TABLE_RESTORED rank={rank} cells_visited={cells_visited}", flush=True)


class AtomicOnPolicyRunner(OnPolicyRunner):
    """Publish only complete checkpoints to background uploaders.

    Checkpoints also carry the environment's gravity curriculum and SGS success estimates
    (``infos["env_curriculum"]``), which RSL-RL does not save, so a resumed run continues at the
    same gravity instead of restarting the curriculum at zero.
    """

    def save(self, path: str, infos: dict | None = None) -> None:
        state = self.alg.save()
        state["iter"] = self.current_learning_iteration
        infos = dict(infos or {})
        env = getattr(self, "env", None)
        curriculum = _curriculum_state(env.unwrapped) if env is not None else {}
        if curriculum:
            infos["env_curriculum"] = curriculum
        state["infos"] = infos
        temporary = Path(path).with_suffix(".pt.tmp")
        torch.save(state, temporary)
        os.replace(temporary, path)
        self.logger.save_model(path, self.current_learning_iteration)

    def _save_rank_table(self, path: str) -> None:
        """Ranks other than 0 never write a checkpoint: they save their own SGS table next to rank 0's."""
        reset = _sgs_sampler(self.env.unwrapped)
        if reset is None:
            return
        target = _sgs_sidecar(path, _rank())
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".pt.tmp")
        torch.save(reset.sgs_state_dict(), temporary)
        os.replace(temporary, target)

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if _rank() == 0:
            super().learn(num_learning_iterations, init_at_random_ep_len)
            return
        log_dir = self.logger.log_dir

        def save_table(runner, it, *_):  # at the iterations where rank 0 saves ``model_<it>.pt``
            if log_dir is not None and it % self.cfg["save_interval"] == 0:
                self._save_rank_table(os.path.join(log_dir, f"model_{it}.pt"))

        self.iteration_callbacks.append(save_table)
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            self.iteration_callbacks.remove(save_table)
        if log_dir is not None and self.current_learning_iteration is not None:
            self._save_rank_table(os.path.join(log_dir, f"model_{self.current_learning_iteration}.pt"))

    def load(self, path: str, *args, **kwargs) -> dict:
        infos = super().load(path, *args, **kwargs)  # RSL-RL returns the checkpoint's ``infos``
        if infos and infos.get("env_curriculum"):
            _restore_curriculum_state(self.env.unwrapped, infos["env_curriculum"], path)
        return infos
