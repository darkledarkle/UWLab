# SPDX-License-Identifier: BSD-3-Clause
"""Banked reset families for the keyed insertion pair and its round control."""

from copy import deepcopy

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg

from . import mdp
from .assembly_keypoints import ObjectGeometryCfg
from .env_cfg import (
    GRASPED_HOVER_POSE_RANGE,
    GRIPPER_GRASP_OFFSET,
    UR7E_GRIPPER_COUPLING,
    _UR7E_ARM_JOINTS,
    _UR7E_EE_BODY,
)
from .factory_profiles import KEYED_PEG_PROFILE
from .mdp.keyed_peg_resets import (
    drop_beside_board,
    pickup_on_flats,
    keyed_peg_reset_accumulator,
    pivot_hand_on_flats,
    place_at_slot,
    place_hand_on_flats,
    valid_flat_grasp,
)
from .rectangular_peg_pomdp_env_cfg import (
    HAND_SHIFT_RANGE,
    HAND_TOP_SIDE,
    IN_AIR_PEG_RANGE,
    MAX_GRASP_ANGLE,
    MAX_HAND_TILT,
)
from .task_board_env_cfg import make_task_board_reset_positioning


def make_keyed_peg_reset_positioning(
    held_geom: ObjectGeometryCfg, board_geom: ObjectGeometryCfg, *, rectangular_term: EventTerm, plain: bool = False
) -> EventTerm:
    term = make_task_board_reset_positioning(
        KEYED_PEG_PROFILE, (0.0, 1.5), held_geom, board_geom.assembled_offset,
        grasp_theta_range=held_geom.grasped_theta_range(),
    )
    term.func = keyed_peg_reset_accumulator
    params = term.params
    strategies = params["reset_term"].params["strategies"]
    assembled = strategies["start_assembled"][0]

    def step(func, **kwargs):
        return EventTerm(func=func, mode="reset", params=kwargs)

    def hand(*, on_board=False):
        return step(
            place_hand_on_flats,
            robot_ik_cfg=SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY),
            pose_range={},
            grasp_offset=held_geom.grasp_offset,
            touch_theta=held_geom.grasp_touch_theta_newton,
            gripper_coupling=UR7E_GRIPPER_COUPLING,
            ik_iterations=25,
            on_board=on_board,
            reset_assets=tuple(params["reset_assets"]),
        )

    def drop_or_air(pose_range, bottom_offset):
        return step(
            mdp.reset_object_pose_uniform, asset_cfg=SceneEntityCfg("rod"),
            support_cfg=SceneEntityCfg("ur5_metal_support"), pose_range=pose_range,
            bottom_offset=bottom_offset, xy_anchor_cfg=SceneEntityCfg("nistboard"),
        )

    strategies.clear()
    strategies["start_assembled"] = [assembled, hand()]
    if not plain:
        strategies["start_key_on_board"] = [step(place_at_slot, on_board=True), hand(on_board=True)]
    strategies["start_grasped"] = [
        step(
            place_at_slot, on_board=False, hover_range=GRASPED_HOVER_POSE_RANGE,
            seat_height=board_geom.assembled_offset.pos[2], grasp_offset=held_geom.grasp_offset,
        ),
        # Match the rod-first IK budget. At the rectangular hand-first hover budget
        # (10 iterations), none of 350 requested flat grips reached the sampled rod.
        hand(),
    ]
    strategies["start_in_air"] = [
        drop_or_air(IN_AIR_PEG_RANGE, held_geom.bottom_offset.pos),
        step(
            pivot_hand_on_flats,
            robot_ik_cfg=SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY),
            held_asset_cfg=SceneEntityCfg("rod"),
            keypoints=((held_geom.grasp_offset, held_geom.grasp_touch_theta_newton),),
            shares=(1.0,),
            gripper_grasp_offset=GRIPPER_GRASP_OFFSET,
            gripper_coupling=UR7E_GRIPPER_COUPLING,
            pose_range=HAND_SHIFT_RANGE,
            max_hand_tilt=MAX_HAND_TILT,
            max_grasp_angle=MAX_GRASP_ANGLE,
            top_side=HAND_TOP_SIDE,
            ik_iterations=25,
        ),
    ]
    drop, settle, pickup = deepcopy(rectangular_term.params["reset_term"].params["strategies"]["start_pickup"])
    strategies["start_pickup"] = [drop, settle, pickup]
    drop.func = drop_beside_board
    drop.params["height_reference_z"] = held_geom.bottom_offset.pos[2]
    del drop.params["xy_anchor_offset"]  # The bore is at the board's centre.
    settle.params["object_box"] = ((-0.008, -0.008, -0.026), (0.008 if plain else 0.012, 0.008, 0.026))
    pickup.func = pickup_on_flats
    pickup.params.update(
        keypoints=((held_geom.grasp_offset, held_geom.grasp_touch_theta_newton),),
        shares=(1.0,),
        keypoint_for_down_axis=(0, 0),
        rest_half_size=(0.008, 0.008),
    )
    params["acceptance_conditions"]["held_object_in_workspace"] = mdp.held_object_in_workspace
    params["acceptance_conditions"]["flat_grasp_reachable"] = valid_flat_grasp
    return term
