# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The POMDP rectangular peg task with per-patch ray depth in place of DINO features.

Same physics, resets, rewards, state observations and actor history as the RGB task, and the same two cameras (pose,
focal length, mount jitter), but each camera renders only a 32 x 32 depth image. Cut into 8 x 8 blocks of 4 x 4 rays,
token ``i`` covers the image region of DINO patch ``i`` of the RGB task.
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from uwlab_tasks.manager_based.manipulation.rgb_dagger_env_cfg import WRIST_MOUNT_POSITION_DELTA, _camera_mount_event

from . import mdp as v2_mdp
from .rectangular_peg_pomdp_env_cfg import (
    NISTRectangularPeg16PomdpEnvCfg,
    PomdpObservationsCfg,
    RectangularPeg16PomdpEventsCfg,
)
from .rectangular_peg_pomdp_rgb_env_cfg import (
    SIDE_CAMERA_ZOOM,
    PomdpRGBObservationsCfg,
    RectangularPeg16PomdpRGBSceneCfg,
)

RAYS_PER_PATCH = 4  # rays per patch side: 4 x 4 rays cover one 16 px DINO patch of the 128 px RGB image
RAY_GRID = 8  # 8 x 8 patches per camera, as in the RGB task
RAY_IMAGE_SIZE = RAY_GRID * RAYS_PER_PATCH
"""Square depth image size [px] per camera: 32."""
MAX_DEPTH = 2.0
"""Depth [m] a miss or a far hit reads. The curtains close the workspace on three sides, 0.68 m either side of the
base and 0.15 m behind it; the open front lets rays out."""


@configclass
class PomdpRayObservationsCfg(PomdpObservationsCfg):
    """State groups of the POMDP task plus per-patch ray depth of both cameras."""

    @configclass
    class RaysCfg(ObsGroup):
        depth = ObsTerm(
            func=v2_mdp.ray_depth_patches,
            params={
                "sensor_cfgs": [SceneEntityCfg("side_camera"), SceneEntityCfg("wrist_camera")],
                "rays_per_patch": RAYS_PER_PATCH,
                "max_depth": MAX_DEPTH,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True  # one term: stays (N, cameras, patches, rays)

    rays: RaysCfg = RaysCfg()
    actor_history: PomdpRGBObservationsCfg.ActorHistoryCfg = PomdpRGBObservationsCfg.ActorHistoryCfg()


@configclass
class RectangularPeg16PomdpRayEventsCfg(RectangularPeg16PomdpEventsCfg):
    """POMDP resets and physics randomization plus camera-mount randomization."""

    randomize_side_camera_mount = _camera_mount_event("side_camera", 0.05, 2.0, 2.0)
    randomize_wrist_camera_mount = _camera_mount_event("wrist_camera", WRIST_MOUNT_POSITION_DELTA, 1.0, 1.0)


@configclass
class NISTRectangularPeg16PomdpRayEnvCfg(NISTRectangularPeg16PomdpEnvCfg):
    scene: RectangularPeg16PomdpRGBSceneCfg = RectangularPeg16PomdpRGBSceneCfg(num_envs=128, env_spacing=2.0)
    observations: PomdpRayObservationsCfg = PomdpRayObservationsCfg()
    events: RectangularPeg16PomdpRayEventsCfg = RectangularPeg16PomdpRayEventsCfg()
    num_rerenders_on_reset: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("side_camera", "wrist_camera"):
            camera = getattr(self.scene, name)
            camera.height = camera.width = RAY_IMAGE_SIZE
            camera.data_types = ["distance_to_camera"]  # hit distance along each ray
            if name == "side_camera":
                camera.spawn.focal_length *= SIDE_CAMERA_ZOOM
            camera.renderer_cfg = NewtonWarpRendererCfg(enable_textures=False, enable_backface_culling=True)
            camera.update_latest_camera_pose = True  # the wrist camera follows the gripper
            # Newton Warp shares one ray field across envs: keep the mount jitter, fix the focal length.
            focal = float(camera.spawn.focal_length)
            getattr(self.events, f"randomize_{name}_mount").params["focal_length_range"] = (focal, focal)
