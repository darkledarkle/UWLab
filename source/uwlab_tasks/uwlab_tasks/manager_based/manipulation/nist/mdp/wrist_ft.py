# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wrist force/torque observation modelled on the UR e-Series flange sensor."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import warp as wp
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import ObservationTermCfg


@wp.kernel
def _external_wrench(
    reaction: wp.array2d(dtype=wp.spatial_vector),
    pose: wp.array2d(dtype=wp.transform),
    com: wp.array2d(dtype=wp.vec3),
    anchor: wp.array2d(dtype=wp.transform),
    mass: wp.array2d(dtype=float),
    com_world: wp.array2d(dtype=wp.vec3),
    body_origin: wp.array2d(dtype=wp.vec3),
    gravity: wp.array(dtype=wp.vec3),
    subtree: wp.array(dtype=int),
    joint: int,
    child: int,
    remove_payload_gravity: bool,
    out: wp.array2d(dtype=float),
):
    """Wrench the world applies to the tool, at the sensing joint, in the real controller's base axes."""
    e = wp.tid()
    link = pose[e, child]
    sensor = link * anchor[e, joint]
    origin = wp.transform_get_translation(sensor)
    # Newton reports the force and torque the parent link applies to the child, with the torque about the child's
    # centre of mass. Move the torque to the sensing joint.
    f = wp.spatial_top(reaction[e, child])
    t = wp.spatial_bottom(reaction[e, child]) + wp.cross(wp.transform_point(link, com[e, child]) - origin, f)
    if remove_payload_gravity:
        # The parent holds up everything outboard of the joint. Add each body's weight back so that only what the
        # world does to the tool remains, as the real sensor's payload compensation does.
        g = gravity[wp.min(e, gravity.shape[0] - 1)]
        joint_pos = body_origin[e, subtree[0]] + wp.quat_rotate(
            wp.transform_get_rotation(link), wp.transform_get_translation(anchor[e, joint])
        )
        for k in range(subtree.shape[0]):
            b = subtree[k]
            weight = mass[wp.min(e, mass.shape[0] - 1), b] * g
            f += weight
            t += wp.cross(com_world[e, b] - joint_pos, weight)
    # Into the robot base link's axes, then to the UR controller's base (rotated half a turn about z) and from
    # "parent on tool" to "world on tool": together that flips z only.
    axes = wp.transform_get_rotation(pose[e, 0])
    f = wp.quat_rotate_inv(axes, f)
    t = wp.quat_rotate_inv(axes, t)
    out[e, 0] = f[0]
    out[e, 1] = f[1]
    out[e, 2] = -f[2]
    out[e, 3] = t[0]
    out[e, 4] = t[1]
    out[e, 5] = -t[2]


class WristWrench:
    """Noise-free external wrench at one joint of the robot, shared by the force and torque observation terms."""

    def __init__(self, env: ManagerBasedEnv, sensor, joint: int, remove_payload_gravity: bool):
        backend = env.sim.backend_manager.backend
        solver = backend.solver
        mj = solver.mj_model
        labels = backend.model.body_label
        mapping = solver.mjc_body_to_newton.numpy().reshape(-1, mj.nbody)[0]
        child = int(sensor._joint_child.numpy()[joint])
        # The sensing joint's child link in the solver's body list, and every body attached beyond it.
        path = sensor._root_view.link_labels[child]
        first = next(i for i, b in enumerate(mapping) if b >= 0 and labels[b] == path)
        outboard = {first}
        for idx in range(first + 1, mj.nbody):
            if int(mj.body_parentid[idx]) in outboard:
                outboard.add(idx)
        self.device = env.device
        self.buffer = wp.zeros((env.num_envs, 6), dtype=float, device=self.device)
        self.values = wp.to_torch(self.buffer)
        self.inputs = [
            sensor._sim_bind_body_parent_f,
            sensor._sim_bind_body_q,
            sensor._sim_bind_body_com,
            sensor._sim_bind_joint_X_c,
            solver.mjw_model.body_mass,
            solver.mjw_data.xipos,
            solver.mjw_data.xpos,
            solver.mjw_model.opt.gravity,
            wp.array(sorted(outboard), dtype=int, device=self.device),
            joint,
            child,
            remove_payload_gravity,
        ]
        self._step = -1

    def read(self, step: int) -> torch.Tensor:
        """(num_envs, 6) = [force (N), torque (N m)], computed once per environment step."""
        if step != self._step:
            wp.launch(_external_wrench, dim=self.values.shape[0], inputs=self.inputs, outputs=[self.buffer], device=self.device)
            self._step = step
        return self.values


class wrist_ft_model(ManagerTermBase):
    """The UR flange force/torque sensor as its payload-compensated stream (``actual_TCP_force``) reports it.

    Per environment and axis, with ``w`` the external wrench at ``body_name``'s joint in the controller's base axes
    and ``t`` the episode time:

        y = g * (w - w_tare) + b + d * t + k * tau_wrist3 + eps,  clipped to ``clip``

    * ``w_tare``: the reading ``tare_time_s`` into the episode. The real deployment zeroes the sensor at the start
      pose. Until then the term reports no load (bias and noise only).
    * ``g`` gain ~ U(``gain_range``), ``b`` bias ~ N(0, ``bias_std``), ``d`` drift ~ N(0, ``drift_std``) per second,
      ``k`` ~ U(``coupling_range``) on torque z only (the real compensation leaves part of the last joint's motor
      torque in Tz). All are drawn per environment at reset.
    * ``eps`` ~ N(0, ``white_std``) per policy step.
    * With probability ``dropout_prob`` the output is zero for the whole episode.

    Newton's joint wrench sensor does not report fixed joints, so the wrench is read at ``wrist_3_joint``, one link
    inboard of the real flange sensor. Noise is drawn once per step and shared by every group that reads the term.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        p = cfg.params
        sensor = env.scene.sensors[p["sensor_cfg"].name]
        self.robot: Articulation = env.scene[(p.get("asset_cfg") or SceneEntityCfg("robot")).name]
        joint = sensor.find_bodies(p.get("body_name", "wrist_3_link"))[0][0]
        self.wrist_joint = self.robot.find_joints([p.get("wrist_joint", "wrist_3_joint")])[0][0]
        self.component = p["component"]
        if self.component not in ("force", "torque"):
            raise ValueError(f"component must be 'force' or 'torque', got {self.component!r}")
        self.channels = slice(0, 3) if self.component == "force" else slice(3, 6)
        self.white_std = float(p.get("white_std", 0.0))
        self.bias_std = float(p.get("bias_std", 0.0))
        self.drift_std = float(p.get("drift_std", 0.0))
        self.gain_range = tuple(p.get("gain_range", (1.0, 1.0)))
        self.coupling_range = tuple(p.get("coupling_range", (0.0, 0.0)))
        self.dropout_prob = float(p.get("dropout_prob", 0.0))
        self.clip = tuple(p.get("clip", (-float("inf"), float("inf"))))
        self.tare = bool(p.get("tare", True))
        self.tare_step = round(float(p.get("tare_time_s", 0.5)) / env.step_dt)
        # One wrench computation per sensing joint, shared by the force and torque terms of every group.
        compensate = bool(p.get("remove_payload_gravity", True))
        sources = env.__dict__.setdefault("_wrist_wrench_sources", {})
        key = (id(sensor), joint, compensate)
        if key not in sources:
            if getattr(env.cfg, "average_wrist_wrench", False):
                from .averaged_wrist import AveragedWristWrench

                source = AveragedWristWrench(env, sensor, joint, compensate)
                env._averaged_wrist_sources.append(source)
            else:
                source = WristWrench(env, sensor, joint, compensate)
            sources[key] = source
        self.source: WristWrench = sources[key]
        n, dev = env.num_envs, env.device
        self._tare = torch.zeros(n, 3, device=dev)
        self._needs_tare = torch.ones(n, dtype=torch.bool, device=dev)
        self._gain = torch.ones(n, 1, device=dev)
        self._bias = torch.zeros(n, 3, device=dev)
        self._drift = torch.zeros(n, 3, device=dev)
        self._coupling = torch.zeros(n, device=dev)
        self._dropout = torch.zeros(n, dtype=torch.bool, device=dev)
        self._out = torch.zeros(n, 3, device=dev)
        self._out_step = -1

    def reset(self, env_ids=None) -> None:
        dev = self._env.device
        ids = torch.arange(self._env.num_envs, device=dev)
        if env_ids is not None:
            ids = ids[env_ids]  # a slice or an index tensor
        m = len(ids)
        if m == 0:
            return
        self._needs_tare[ids] = True
        lo, hi = self.gain_range
        self._gain[ids] = lo + (hi - lo) * torch.rand(m, 1, device=dev)
        self._bias[ids] = self.bias_std * torch.randn(m, 3, device=dev)
        self._drift[ids] = self.drift_std * torch.randn(m, 3, device=dev)
        lo, hi = self.coupling_range
        self._coupling[ids] = lo + (hi - lo) * torch.rand(m, device=dev)
        self._dropout[ids] = torch.rand(m, device=dev) < self.dropout_prob
        self._out_step = -1

    def __call__(
        self,
        env: ManagerBasedEnv,
        sensor_cfg: SceneEntityCfg,
        component: str,
        body_name: str = "wrist_3_link",
        asset_cfg: SceneEntityCfg | None = None,
        wrist_joint: str = "wrist_3_joint",
        white_std: float = 0.0,
        bias_std: float = 0.0,
        drift_std: float = 0.0,
        gain_range: tuple[float, float] = (1.0, 1.0),
        coupling_range: tuple[float, float] = (0.0, 0.0),
        dropout_prob: float = 0.0,
        clip: tuple[float, float] = (-float("inf"), float("inf")),
        tare: bool = True,
        tare_time_s: float = 0.5,
        remove_payload_gravity: bool = True,
    ) -> torch.Tensor:
        """(num_envs, 3) modelled reading. The parameters are read at construction."""
        step = int(env.common_step_counter)
        if step == self._out_step:
            return self._out
        steps = env.episode_length_buf
        # The observation at reset is computed before the solver has produced joint forces for the new state.
        w = torch.where(steps[:, None] > 0, self.source.read(step)[:, self.channels], 0.0)
        if self.tare:
            now = self._needs_tare & (steps >= self.tare_step)
            self._tare[now] = w[now]
            self._needs_tare &= ~now
            w = torch.where(self._needs_tare[:, None], torch.zeros_like(w), w - self._tare)
        y = self._gain * w + self._bias + self._drift * (steps.float() * env.step_dt)[:, None]
        if self.component == "torque" and self.coupling_range[1] != 0.0:
            y[:, 2] += self._coupling * wp.to_torch(self.robot.data.applied_torque)[:, self.wrist_joint]
        if self.white_std > 0.0:
            y = y + self.white_std * torch.randn_like(y)
        y = torch.where(self._dropout[:, None], torch.zeros_like(y), y)
        self._out = y.clamp(*self.clip)
        self._out_step = step
        return self._out
