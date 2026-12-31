# SPDX-License-Identifier: BSD-3-Clause
"""Average compensated flange wrench samples before applying the policy-rate sensor model."""

import warp as wp

from .wrist_ft import WristWrench, _external_wrench


@wp.kernel
def _accumulate(
    sample: wp.array2d(dtype=float),
    count: wp.array(dtype=int),
    width: int,
    total: wp.array2d(dtype=float),
    published: wp.array2d(dtype=float),
):
    e = wp.tid()
    n = count[e]
    # Reset samplers can step the whole scene between the policy solves and the observation.
    if n >= width:
        return
    for axis in range(6):
        value = sample[e, axis]
        if n > 0:
            value += total[e, axis]
        total[e, axis] = value
        if n + 1 == width:
            published[e, axis] = value / float(width)
    count[e] = n + 1


class AveragedWristWrench(WristWrench):
    """Publish a six-axis mean only after every native solve for the current action."""

    def __init__(self, env, sensor, joint: int, remove_payload_gravity: bool):
        super().__init__(env, sensor, joint, remove_payload_gravity)
        self.manager = env.sim.backend_manager
        self.view = sensor._root_view
        self.width = env.cfg.decimation * self.manager.backend.num_substeps
        # Start disabled. Scene setup and reset collection can advance physics outside env.step().
        self.count = wp.full(env.num_envs, self.width, dtype=int, device=self.device)
        self.sample = wp.empty_like(self.buffer)
        self.total = wp.empty_like(self.buffer)
        self.manager.register_post_solver_substep_callback(self._record)

    def begin_step(self):
        self.count.zero_()

    def _record(self, contacts, observables, state, dt):
        if observables is None or observables.body_parent_f is None:
            raise RuntimeError("Averaging the wrist wrench requires BODY_PARENT_F at every solver substep.")
        # The observable and state buffers can both change between solves.
        reaction = self.view.get_attribute("body_parent_f", observables)[:, 0]
        pose = self.view.get_link_transforms(state)[:, 0]
        wp.launch(
            _external_wrench, dim=self.buffer.shape[0], inputs=[reaction, pose, *self.inputs[2:]],
            outputs=[self.sample], device=self.device,
        )
        wp.launch(
            _accumulate, dim=self.buffer.shape[0], inputs=[self.sample, self.count, self.width, self.total, self.buffer],
            device=self.device,
        )

    def read(self, step):
        return self.values

    def close(self):
        self.manager.unregister_post_solver_substep_callback(self._record)
