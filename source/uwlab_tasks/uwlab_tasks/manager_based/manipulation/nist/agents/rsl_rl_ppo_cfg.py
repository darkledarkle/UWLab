# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO config for nist (heteroscedastic Gaussian, plain PPO)."""

from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class RslRlMLPEncoderModelCfg(RslRlMLPModelCfg):
    """MLP model with per-observation-group encoders implemented in UWLab.

    ``encoder_cfg`` maps an obs-group name to that group's encoder MLP kwargs
    (``hidden_dims`` + ``output_dim``); listed groups are encoded then concatenated
    with the remaining (raw) groups before the main head.
    """

    class_name: str = "uwlab_rl.rsl_rl.encoder_model:MLPEncoderModel"
    encoder_cfg: dict = MISSING


@configclass
class NISTSim2RealPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Gaussian PPO with point-cloud and proprioceptive inputs."""

    num_steps_per_env = 32
    max_iterations = 15000
    save_interval = 200
    experiment_name = "nist_sim2real"
    logger = "wandb"
    wandb_project = "nist_sim2real"
    obs_groups = {
        "actor": ["proprio", "pointcloud"],
        "critic": ["proprio", "pointcloud"],
    }
    # Heteroscedastic Gaussian policy (state-dependent log-std MLP head).
    actor = RslRlMLPEncoderModelCfg(
        distribution_cfg=RslRlMLPModelCfg.HeteroscedasticGaussianDistributionCfg(
            init_std=1.0, std_type="log", std_range=(1e-3, 1e6)
        ),
        obs_normalization=True,
        hidden_dims=[512, 256, 128, 64],
        activation="elu",
        encoder_cfg={"pointcloud": {"hidden_dims": [256, 128], "output_dim": 16}},
    )
    critic = RslRlMLPEncoderModelCfg(
        obs_normalization=True,
        hidden_dims=[512, 256, 128, 64],
        activation="elu",
        encoder_cfg={"pointcloud": {"hidden_dims": [256, 128], "output_dim": 16}},
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=6e-3,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class NISTPomdpPPORunnerCfg(NISTSim2RealPPORunnerCfg):
    """PPO timing for the 20 Hz task, following AlphaNIST (25 Hz): short rollouts that lean on the critic."""

    num_steps_per_env = 32  # 1.6 s of experience per update
    experiment_name = "nist_pomdp"
    wandb_project = "nist_pomdp"

    # gamma keeps the 10 Hz horizon in seconds (0.99 per 0.1 s); lam is AlphaNIST's.
    algorithm = NISTSim2RealPPORunnerCfg().algorithm.replace(gamma=0.995, lam=0.90)


@configclass
class RslRlMAPModelCfg(RslRlMLPModelCfg):
    """Attention pooling of patch-feature groups plus a small transformer; see :class:`uwlab_rl.rsl_rl.map_model.MAPModel`."""

    class_name: str = "uwlab_rl.rsl_rl.map_model:MAPModel"
    visual_groups: list[str] = ["dino"]
    d_model: int = 64
    num_queries: int = 4
    num_heads: int = 4
    num_layers: int = 3
    ff_dim: int = 256
    conv_layers: list | None = None
    tcn_width: int = 32
    latent_dim: int | None = None
    """Width of the latent ``z`` the trunk ends in; the action head and a return head read only ``z``. ``None``
    builds neither: the action head reads the transformer readout."""
    return_head_hidden_dims: list[int] | None = None
    """Hidden layers of the return head; ``None`` is one layer of ``latent_dim``."""


@configclass
class RslRlReturnHeadPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO plus a return-prediction loss on the actor's latent; see :class:`uwlab_rl.rsl_rl.return_head_ppo.ReturnHeadPPO`."""

    class_name: str = "uwlab_rl.rsl_rl.return_head_ppo:ReturnHeadPPO"
    return_head_coef: float | None = None
    """Weight of ``MSE(return head, returns)``; ``None`` takes ``value_loss_coef``."""


@configclass
class NISTPomdpRGBPPORunnerCfg(NISTPomdpPPORunnerCfg):
    """The actor sees DINO patch features and a history of everything else it may know; the critic keeps the
    privileged point cloud and is told which vision config the episode runs."""

    obs_groups = {
        "actor": ["actor_history", "frame_pose", "dino"],
        "critic": ["proprio", "pointcloud", "vision_config"],
    }
    actor = RslRlMAPModelCfg(
        distribution_cfg=NISTSim2RealPPORunnerCfg().actor.distribution_cfg,
        obs_normalization=True,
        hidden_dims=[64],
        activation="elu",
        latent_dim=64,  # z is the 64-wide transformer readout, which also has to predict the return
    )
    algorithm = RslRlReturnHeadPpoAlgorithmCfg(
        **{k: v for k, v in NISTPomdpPPORunnerCfg().algorithm.to_dict().items() if k != "class_name"},
        return_head_coef=NISTPomdpPPORunnerCfg().algorithm.value_loss_coef,
    )


@configclass
class NISTPomdpRayPPORunnerCfg(NISTPomdpRGBPPORunnerCfg):
    """The RGB runner with per-patch ray depth in place of DINO features; the critic is told no vision config."""

    obs_groups = {
        "actor": ["actor_history", "rays"],
        "critic": ["proprio", "pointcloud"],
    }
    actor = NISTPomdpRGBPPORunnerCfg().actor.replace(visual_groups=["rays"])
