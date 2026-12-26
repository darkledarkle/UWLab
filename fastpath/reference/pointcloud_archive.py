"""Lossless state-task point-cloud storage for a complete PPO rollout.

Store the live ScenePointCloud inputs and correct a CPU prediction with the XOR of
the prediction and the actual float32 observation. No simulator is needed to decode.
"""
import hashlib

import numpy as np
import torch
from numcodecs import Blosc


class ScenePointCloudInputs:
    def __init__(self, env):
        config, = env.observation_manager._group_obs_term_cfgs["pointcloud"]
        self.term = config.func
        ids, robot_slots = self.term._robot_body_ids.unique(sorted=True, return_inverse=True)
        self.robot_ids = ids
        local = [self.term._robot_local, self.term._rod_local, self.term._board_local]
        slots = [robot_slots.cpu(), torch.full((len(local[1]),), len(ids)),
                 torch.full((len(local[2]),), len(ids) + 1)]
        self.geometry = dict(local=torch.cat(local).cpu(), slots=torch.cat(slots),
                             clip=config.clip, pose_slots=len(ids) + 3)
        self.poses = []

    def capture(self):
        import warp as wp
        from isaaclab.utils.math import quat_inv

        term = self.term
        robot = term.robot.data
        positions = wp.to_torch(robot.body_link_pos_w)
        orientations = wp.to_torch(robot.body_link_quat_w)
        links = torch.cat((positions[:, self.robot_ids], orientations[:, self.robot_ids]), dim=-1)
        parts = [links]
        for asset in (term.rod, term.board):
            data = asset.data
            pose = torch.cat((wp.to_torch(data.root_pos_w), wp.to_torch(data.root_quat_w)), dim=-1)
            parts.append(pose[:, None])
        if term._frame_body_idx is None:
            frame_pos, frame_quat = wp.to_torch(robot.root_pos_w), wp.to_torch(robot.root_quat_w)
        else:
            frame_pos = positions[:, term._frame_body_idx]
            frame_quat = orientations[:, term._frame_body_idx]
        # Store the exact inverse quaternion used by the observation, including GPU reduction rounding.
        parts.append(torch.cat((frame_pos, quat_inv(frame_quat)), dim=-1)[:, None])
        self.poses.append(torch.cat(parts, dim=1).cpu().numpy())


def cross(a, b):
    # A CUDA cross product may contract the first multiply with the subtraction.
    # A product of two float32 values is exactly representable in float64.
    # Each explicit cast fixes rounding; any difference from CUDA is in the XOR.
    i, j = (1, 2, 0), (2, 0, 1)
    return (a[..., i].astype(np.float64) * b[..., j] - a[..., j] * b[..., i]).astype(np.float32)


def rotate(q, v):
    xyz = q[..., :3]
    twice_cross = np.float32(2) * cross(xyz, v)
    return (v + q[..., 3:] * twice_cross) + cross(xyz, twice_cross)


def predict(geometry, poses):
    local = geometry["local"].numpy()
    slots = geometry["slots"].numpy()
    point_poses = poses[:, slots]
    world = rotate(point_poses[..., 3:], local[None]) + point_poses[..., :3]
    frame = poses[:, -1:, :]
    points = rotate(frame[..., 3:], world - frame[..., :3])
    if geometry["clip"] is not None:
        np.clip(points, *geometry["clip"], out=points)
    return np.ascontiguousarray(points.reshape(len(poses), -1))


def encode(points, inputs):
    actual = points.detach().contiguous().cpu().numpy()
    if actual.dtype != np.float32 or actual.shape[0] != len(inputs.poses):
        raise ValueError("Expected one pose frame per float32 observation frame")
    codec = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
    archive = dict(format="scene-pointcloud-xor-v1", shape=list(actual.shape), geometry=inputs.geometry,
                   pose_frames=[], corrections=[], sha256=hashlib.sha256(actual).hexdigest())
    for values, poses in zip(actual, inputs.poses, strict=True):
        expected_shape = (len(values), inputs.geometry["pose_slots"], 7)
        if poses.dtype != np.float32 or poses.shape != expected_shape:
            raise ValueError(f"Expected float32 pose frame {expected_shape}, got {poses.dtype} {poses.shape}")
        difference = values.view(np.uint32) ^ predict(inputs.geometry, poses).view(np.uint32)
        archive["pose_frames"].append(codec.encode(np.ascontiguousarray(poses)))
        archive["corrections"].append(codec.encode(difference))
    # Verify the actual serialized representation against the original tensor's digest.
    decode(archive)
    return archive


def decode(archive):
    if archive["format"] != "scene-pointcloud-xor-v1":
        raise ValueError(f"Unknown point-cloud archive format {archive['format']}")
    shape = tuple(archive["shape"])
    geometry = archive["geometry"]
    restored = np.empty(shape, dtype=np.float32)
    codec = Blosc()
    for out, packed_poses, packed_xor in zip(restored, archive["pose_frames"], archive["corrections"], strict=True):
        poses = np.frombuffer(codec.decode(packed_poses), np.float32).reshape(shape[1], geometry["pose_slots"], 7)
        correction = np.frombuffer(codec.decode(packed_xor), np.uint32).reshape(out.shape)
        np.bitwise_xor(predict(geometry, poses).view(np.uint32), correction, out=out.view(np.uint32))
    if hashlib.sha256(restored).hexdigest() != archive["sha256"]:
        raise ValueError("Decoded point cloud failed SHA-256 check against original PPO observations")
    return torch.from_numpy(restored)
