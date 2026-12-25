# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The POMDP rectangular peg task with the side and wrist RGB cameras.

Same physics, resets, rewards and state observations as the POMDP task; this adds the two calibrated cameras, the
workspace curtains, visual randomization and a DINOv3 patch-feature observation group.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from uwlab_tasks.manager_based.manipulation.omnireset import mdp as omnireset_mdp
from uwlab_tasks.manager_based.manipulation.rgb_dagger_env_cfg import use_ovrtx

from . import mdp as v2_mdp
from .rectangular_peg_env_cfg import NISTRectangularPeg16SceneCfg
from .rectangular_peg_pomdp_env_cfg import (
    NISTRectangularPeg16PomdpEnvCfg,
    PomdpObservationsCfg,
    RectangularPeg16PomdpEventsCfg,
)
from .rgb_dagger_cfg import NISTRGBDAggerSceneCfg, NISTVisualDREventsCfg

RENDERER = "newton_warp"
"""``"newton_warp"``: Warp ray caster on the physics arrays, fast enough for PPO on images. ``"ovrtx"``: PR 51's
ray-traced look, about 250 env steps/s on one GPU."""


# Solid colours for the Warp cameras, redrawn on every reset: (dark RGB, bright RGB, tint) per surface. Brightness is
# drawn between dark and bright and each channel then moves by up to tint. Kept narrow around the real setup: black
# mat and curtains, a blue board, a bare-metal peg.
WARP_COLOR_RANGES = {
    r"Table/visuals/vention_mat": ((0.02, 0.02, 0.02), (0.12, 0.12, 0.12), 0.01),
    r"Table/visuals/vention_metal": ((0.0, 0.20, 0.25), (0.05, 0.28, 0.33), 0.02),
    r"Curtain(Left|Back|Right)/geometry": ((0.02, 0.02, 0.02), (0.10, 0.10, 0.10), 0.01),
    # The real board's top plate is taped blue; its bolts and screws are bare steel. The range is centred so the
    # rendered board matches the real side-camera picture, sRGB (0.32, 0.63, 0.80).
    r"NistBoard/visuals/(nist_board|backstop)$": ((0.24, 0.56, 0.76), (0.44, 0.78, 0.96), 0.05),
    r"NistBoard/visuals/(bolt_|screw_)": ((0.82, 0.82, 0.82), (0.97, 0.97, 0.97), 0.02),
    r"RectangularPeg16MM/.*/visuals": ((0.55, 0.55, 0.57), (0.85, 0.85, 0.87), 0.02),
    r"Robot/(left|right)_inner_finger/visuals": ((0.10, 0.10, 0.10), (0.30, 0.30, 0.30), 0.02),
    r"Robot/robotiq_base_link/visuals/D415_to_Robotiq_Mount": ((0.10, 0.10, 0.10), (0.30, 0.30, 0.30), 0.02),
}


def _use_newton_warp(camera) -> None:
    camera.renderer_cfg = NewtonWarpRendererCfg(enable_shadows=True, enable_backface_culling=True)
    camera.update_latest_camera_pose = True  # the wrist camera follows the gripper


ACTOR_HISTORY_STEPS = 48  # 2.4 s at 20 Hz
# Per-episode, per-camera exposure: brightness gain range and the most each colour channel moves on top of it.
EXPOSURE = {"gain": (0.85, 1.15), "tint": 0.03}
DINO_IMAGE_SIZE = 128  # 8 x 8 patches per camera
SIDE_CAMERA_ZOOM = 1.25  # longer focal length at the same 128 px; on the real camera, a centred crop of 1 / 1.25
"""Square render size [px]: a 14 x 14 grid of 16 px patches per camera."""

# Each disturbance type has three levels; medium fills the gap between easy and hard.
# Blur + noise levels (blur width [px] of the 128 px image, noise std on a 0-1 image scale), drawn uniformly per
# episode. The widths are 3-5, 6-9 and 10-14 px of a 224 px image scaled to 128 px.
BLUR_NOISE_LEVELS = {
    "easy": {"sigma_px": (1.7, 2.9), "noise_std": (0.10, 0.20)},
    "medium": {"sigma_px": (3.4, 5.1), "noise_std": (0.20, 0.25)},
    "hard": {"sigma_px": (5.7, 8.0), "noise_std": (0.25, 0.35)},
}
# Occlusion levels: share of the image covered, summed over the side and wrist cameras and split at random per
# episode, so one view is usually much clearer than the other.
OCCLUSION_TOTALS = {"easy": 0.60, "medium": 0.80, "hard": 1.10}
# Each occluding shape is drawn at this share of the image area (then trimmed to the coverage still missing).
OCCLUSION_SHAPES = {"shape_area_range": (0.15, 0.40)}
# Intermittent frames: each camera, on its own schedule, alternates live stretches with frozen stretches [s] that hold
# its last frame. With ``never_return_prob`` one camera freezes at a random time and stays frozen.
INTERMITTENT_LEVELS = {
    "easy": {"frozen_s": (0.5, 2.0), "live_s": (0.5, 2.0), "never_return_prob": 0.0},
    "medium": {"frozen_s": (0.75, 3.0), "live_s": (0.5, 1.5), "never_return_prob": 0.05},
    "hard": {"frozen_s": (1.0, 4.0), "live_s": (0.5, 1.0), "never_return_prob": 0.15},
}
# Share of episodes per degradation config; an environment keeps its config for the whole episode.
DEGRADATION_WEIGHTS = {name: 1.0 for name in v2_mdp.vision_degradation.CONFIGS}


def _hand_pose() -> ObsTerm:
    return ObsTerm(
        func=omnireset_mdp.target_asset_pose_in_root_asset_frame,
        params={
            "target_asset_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
            "root_asset_cfg": SceneEntityCfg("robot"),
            "rotation_repr": "axis_angle",
        },
    )


@configclass
class PomdpRGBObservationsCfg(PomdpObservationsCfg):
    """State groups of the POMDP task plus frozen DINOv3 patch features of both cameras."""

    @configclass
    class DinoCfg(ObsGroup):
        features = ObsTerm(
            func=v2_mdp.dino_patch_features,
            params={
                "sensor_cfgs": [SceneEntityCfg("side_camera"), SceneEntityCfg("wrist_camera")],
                "exposure": EXPOSURE,
                "compile": "max-autotune-no-cudagraphs",  # about a third less backbone time, a minute at startup
                "degradation": {
                    "weights": DEGRADATION_WEIGHTS,
                    "blur_noise": BLUR_NOISE_LEVELS,
                    "occlusion": OCCLUSION_TOTALS,
                    "occlusion_shapes": OCCLUSION_SHAPES,
                    "intermittent": INTERMITTENT_LEVELS,
                },
                "pose_term": _hand_pose(),
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True  # one term: stays (N, cameras, patches, features)

    @configclass
    class ActorHistoryCfg(PomdpObservationsCfg.ProprioCfg):
        """Previous actions, joint positions, hand pose and wrist force/torque over the last ``ACTOR_HISTORY_STEPS``."""

        def __post_init__(self) -> None:
            super().__post_init__()
            self.history_length = ACTOR_HISTORY_STEPS
            self.flatten_history_dim = False  # (N, steps, channels), oldest first

    @configclass
    class FramePoseCfg(ObsGroup):
        """Hand pose when each camera's current frame was taken, for the current step only.

        Kept out of the history on purpose: a record of when frames arrived would let the policy time a frozen
        camera's return and wait for it. Defined after ``dino`` so it reads this step's camera state.
        """

        snapshot = ObsTerm(func=v2_mdp.camera_snapshot_pose)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class VisionConfigCfg(ObsGroup):
        """Which vision config the episode runs, one-hot. Privileged: read by the critic, never by the actor.

        Defined after ``dino``, whose term creates the degradation state this reads.
        """

        config = ObsTerm(func=v2_mdp.vision_config_one_hot)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    dino: DinoCfg = DinoCfg()
    actor_history: ActorHistoryCfg = ActorHistoryCfg()
    frame_pose: FramePoseCfg = FramePoseCfg()
    vision_config: VisionConfigCfg = VisionConfigCfg()


@configclass
class RectangularPeg16PomdpRGBSceneCfg(NISTRGBDAggerSceneCfg, NISTRectangularPeg16SceneCfg):
    """Task board scene plus the cameras and curtains."""


@configclass
class RectangularPeg16PomdpRGBEventsCfg(NISTVisualDREventsCfg, RectangularPeg16PomdpEventsCfg):
    """POMDP resets and physics randomization plus looks, sky light and camera-mount randomization."""


@configclass
class NISTRectangularPeg16PomdpRGBEnvCfg(NISTRectangularPeg16PomdpEnvCfg):
    scene: RectangularPeg16PomdpRGBSceneCfg = RectangularPeg16PomdpRGBSceneCfg(num_envs=128, env_spacing=2.0)
    observations: PomdpRGBObservationsCfg = PomdpRGBObservationsCfg()
    events: RectangularPeg16PomdpRGBEventsCfg = RectangularPeg16PomdpRGBEventsCfg()
    num_rerenders_on_reset: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        # One reset sampler over (reset state, vision config): it also chooses each episode's degradation config.
        self.events.reset_positioning.params["sgs_vision_term"] = "dino.features"
        for name in ("side_camera", "wrist_camera"):
            camera = getattr(self.scene, name)
            camera.height = camera.width = DINO_IMAGE_SIZE
            if name == "side_camera":
                camera.spawn.focal_length *= SIDE_CAMERA_ZOOM
            if RENDERER != "newton_warp":
                use_ovrtx(camera)
                continue
            _use_newton_warp(camera)
            # Newton Warp shares one ray field across envs: keep the mount jitter, fix the focal length.
            focal = float(camera.spawn.focal_length)
            getattr(self.events, f"randomize_{name}_mount").params["focal_length_range"] = (focal, focal)
        if RENDERER == "newton_warp":
            # Light the Warp cameras with the renderer's own light: the scene's dome and sun lights wash the shadows
            # off the board.
            self.scene.dome_light = self.scene.sun_light = None
            self.events.randomize_dome_light = self.events.resample_dome_light = None
            self.events.randomize_warp_colors = EventTerm(
                func=v2_mdp.randomize_newton_shape_colors, mode="reset", params={"surfaces": WARP_COLOR_RANGES}
            )
