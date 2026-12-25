# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO with an auxiliary return-prediction loss on the actor's latent."""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO
from rsl_rl.algorithms.ppo import _normalize_advantages


class ReturnHeadPPO(PPO):
    """PPO whose actor also predicts the return from its own latent ``z``.

    The actor must offer ``predict_return()`` (see :class:`uwlab_rl.rsl_rl.map_model.MAPModel` with ``latent_dim``),
    which gives the return head's prediction for the batch of its latest forward pass. The loss becomes::

        surrogate + value_loss_coef * value + entropy_coef * entropy + return_head_coef * MSE(return head, returns)

    with the same ``returns`` the critic regresses on (``advantages + values`` from the rollout, not normalized).
    The gradient of the new term flows into ``z`` and the actor's trunk. The prediction is used for nothing else:
    advantages and bootstrapping still come from the critic alone.

    With an actor that has no return head this is plain PPO.
    """

    def __init__(self, actor, critic, storage, *args, return_head_coef: float | None = None, **kwargs) -> None:
        """``return_head_coef``: weight of the return-head loss; ``None`` takes ``value_loss_coef``."""
        super().__init__(actor, critic, storage, *args, **kwargs)
        self.has_return_head = getattr(self._raw_actor, "return_head", None) is not None
        self.return_head_coef = self.value_loss_coef if return_head_coef is None else return_head_coef
        if self.has_return_head and self.use_cuda_graph:
            raise ValueError("The return head does not support CUDA graph capture.")
        self._return_head_ev_total = torch.zeros((), device=self.device)

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        loss_dict, stats_dict = super().update()
        if self.has_return_head:
            num_updates = self.num_learning_epochs * self.num_mini_batches
            stats_dict["Return_head/explained_variance"] = float(self._return_head_ev_total) / num_updates
        return loss_dict, stats_dict

    def _run_updates(self) -> dict[str, torch.Tensor]:
        """RSL-RL 6.1.0's ``PPO._run_updates`` with the return-head term added (marked ``return head``)."""
        if not self.has_return_head:
            return super()._run_updates()
        totals = {key: torch.zeros((), device=self.device) for key in ("value", "surrogate", "entropy")}
        totals["return_head"] = torch.zeros((), device=self.device)  # return head
        self._return_head_ev_total = torch.zeros((), device=self.device)  # return head
        # RND loss
        if self.rnd:
            totals["rnd"] = torch.zeros((), device=self.device)
        # Symmetry loss
        if self.symmetry:
            totals["symmetry"] = torch.zeros((), device=self.device)

        # Get mini-batch generator
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over mini-batches
        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            # Check if we should normalize advantages per mini-batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = _normalize_advantages(batch.advantages, self.is_multi_gpu)

            # Perform symmetric augmentation if enabled
            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            # Optionally use mixed precision for the forward pass and loss computation
            with torch.amp.autocast(  # type: ignore
                device_type=torch.device(self.device).type, enabled=self.use_mixed_precision, dtype=torch.bfloat16
            ):
                # Recompute actions log prob and entropy for current batch of transitions
                # Note: We need to do this because we updated the policy with new parameters
                self.actor(
                    batch.observations,
                    masks=batch.masks,
                    hidden_state=batch.hidden_states[0],
                    stochastic_output=True,
                )
                actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
                # return head: read z of this forward pass before anything else runs the actor again
                return_prediction = self._raw_actor.predict_return()
                values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
                # Note: We only keep the following tensors for the original samples in case of symmetry augmentation
                distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
                entropy = self.actor.output_entropy[:original_batch_size]

                # Compute KL divergence and adapt the learning rate
                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                        self._adapt_learning_rate(kl.mean())

                # Surrogate loss
                ratio = torch.exp(actions_log_prob - batch.old_actions_log_prob.squeeze(-1))  # type: ignore
                surrogate = -batch.advantages.squeeze(-1) * ratio  # type: ignore
                surrogate_clipped = -batch.advantages.squeeze(-1) * torch.clamp(  # type: ignore
                    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
                )
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss
                if self.use_clipped_value_loss:
                    value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                    value_losses = (values - batch.returns).pow(2)
                    value_losses_clipped = (value_clipped - batch.returns).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (batch.returns - values).pow(2).mean()

                # Entropy loss
                entropy_loss = -entropy.mean()

                loss = surrogate_loss + self.value_loss_coef * value_loss + self.entropy_coef * entropy_loss

                # return head: plain MSE to the critic's return targets
                return_error = batch.returns - return_prediction  # type: ignore
                return_head_loss = return_error.pow(2).mean()
                loss = loss + self.return_head_coef * return_head_loss

                # RND loss
                rnd_loss = (
                    self.rnd.compute_loss(batch.observations[:original_batch_size], batch.masks)  # type: ignore
                    if self.rnd
                    else None
                )

                # Symmetry loss
                if self.symmetry:
                    symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                    if self.symmetry.use_mirror_loss:
                        loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            # Compute the gradients for PPO
            self.optimizer.zero_grad(set_to_none=not self.use_cuda_graph)
            loss.backward()
            # Compute the gradients for RND
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients for PPO
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # Apply the gradients for RND
            if self.rnd:
                self.rnd.optimizer.step()

            # Store the losses
            totals["value"] += value_loss.detach()
            totals["surrogate"] += surrogate_loss.detach()
            totals["entropy"] += entropy_loss.detach()
            # return head: its loss, and the share of the batch's return variance it explains
            with torch.no_grad():
                totals["return_head"] += return_head_loss.detach()
                explained = 1.0 - return_error.float().var() / batch.returns.float().var().clamp_min(1e-8)  # type: ignore
                self._return_head_ev_total += explained
            # RND loss
            if self.rnd:
                totals["rnd"] += rnd_loss.detach()  # type: ignore
            # Symmetry loss
            if self.symmetry:
                totals["symmetry"] += symmetry_loss.detach()

        return totals
