# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Skip the Newton Warp render of camera views whose frame is frozen this step.

The vision degradation of the RGB task (:class:`~..mdp.vision_degradation.VisionDegradation`) marks every
(env, camera) pair live or frozen each policy step. :class:`~..mdp.dino.dino_patch_features` encodes only the live
pairs and returns the held features of the frozen ones, so the pixels the stock task renders for a frozen pair are
never read. Inside :func:`frozen_renderer` those pairs cost no ray work: the stock Newton camera sensor is updated
with ``world_indices`` in which frozen worlds are ``WorldRenderFlag.DISABLE_PRESERVE``.

Nothing in the task or the renderer is edited; the stock objects are wrapped for the duration of the scope and
restored on exit. Enter the scope after the environment's first reset: that reset reads the cameras outside the
feature term, and any such raw read makes its view render in full for the rest of the scope.
"""

from __future__ import annotations

import torch
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import patch

import warp as wp
from newton.sensors import SensorCamera

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

DISABLE_PRESERVE = int(SensorCamera.WorldRenderFlag.DISABLE_PRESERVE)
"""World index that makes the Newton camera sensor leave a view's pixels as they are."""


class _Camera:
    """Masked-draw state of one camera sensor; ``column`` is its index in the feature term's ``sensor_cfgs``."""

    def __init__(self, sensor, column: int, world_ids: torch.Tensor):
        self.sensor = sensor
        self.data = sensor._render_data
        self.column = column
        self.world_ids = world_ids
        self.indices = torch.empty_like(world_ids)
        self.warp_indices = wp.from_torch(self.indices)
        self.occlusion = None
        self.low_res = None
        self.skip_frozen = True
        self.graph = None
        self.pending = None
        self.masked_draws = 0
        # (env, step) rows left out of the masked draws; kept on the device so counting never waits for the GPU.
        self.skipped_rows = torch.zeros((), device=world_ids.device, dtype=torch.long)
        # External readers may keep a reference to the public sensor output.
        # Once exposed, keep it fresh on subsequent steps, including if recording.
        self.raw_reader = bool(sensor._tensor_processors)

    def masked_draw(self, draw, live: torch.Tensor):
        """Run the stock ``draw`` for the worlds whose column of ``live`` is set; the others keep their pixels."""
        r = self.sensor._renderer
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.indices.device))
        with wp.ScopedStream(stream, sync_enter=True, sync_exit=True):
            # Partial draws have their own graph. Full draws always use the stock graph and kernel.
            # Without the frozen-view lever a second pass still splits the rows, but none are dropped.
            active = live[:, self.column] if self.skip_frozen else torch.ones_like(live[:, self.column])
            low_rows = None
            if self.low_res is not None:
                low = self.low_res.selected()
                low_rows = (active & low).nonzero(as_tuple=True)[0]
                active = active & ~low
            selection = nullcontext()
            if self.skip_frozen or self.low_res is not None:
                self.indices.copy_(torch.where(active, self.world_ids, DISABLE_PRESERVE))
                sensor = r.newton_sensor
                selection = patch.object(sensor, "update", partial(sensor.update, world_indices=self.warp_indices))
            with selection:
                with patch.object(self.data, "graph", self.graph):
                    paint = self.occlusion.draw(self) if self.occlusion is not None else nullcontext()
                    with paint:
                        result = draw(self.data)
                    self.graph = self.data.graph
                if low_rows is not None and low_rows.numel():
                    self.indices.fill_(DISABLE_PRESERVE)
                    self.indices[low_rows] = self.world_ids[low_rows]
                    self.low_res.draw(draw, low_rows)
        self.pending = live
        self.masked_draws += 1
        if self.skip_frozen:
            self.skipped_rows += live.shape[0] - live[:, self.column].sum()
        return result


class FrozenRenderer:
    """Renders only the (env, camera) pairs the DINO feature term reads; see :func:`frozen_renderer`."""

    def __init__(self, env: ManagerBasedEnv):
        (cfg,) = (c for c in env.observation_manager._group_obs_term_cfgs["dino"] if hasattr(c.func, "_features"))
        self.term = cfg.func
        self.env = env
        self.live = None
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)
        views = [env.scene.sensors[c.name] for c in cfg.params["sensor_cfgs"]]
        self.cameras = {cam: _Camera(cam, i, ids) for i, cam in enumerate(views)}
        self.names = {cam: c.name for cam, c in zip(views, cfg.params["sensor_cfgs"])}
        if env.video_recorders or env.recorder_manager.active_terms:
            # Recorders may cache a raw tensor alias before the fast scope starts.
            for camera in self.cameras.values():
                camera.raw_reader = True
        self.by_data = {v.data: v for v in self.cameras.values()}

    @contextmanager
    def consume(self, live: torch.Tensor):
        """Declare the exact (env, camera) rows the consumer inside this scope reads, ``(num_envs, cameras)`` bool."""
        if live.dtype != torch.bool or live.shape != (self.env.num_envs, len(self.cameras)):
            raise ValueError("Expected a boolean array of shape (worlds, cameras)")
        with patch.object(self, "live", live):
            yield

    def complete(self, camera) -> None:
        """Fill a partially rendered image at the resident scene and camera poses."""
        state = self.cameras[camera]
        if state.pending is not None:
            with patch.object(self, "live", None):
                camera._renderer.render(state.data)

    def draw(self, original, data):
        """Replacement of the renderer's ``render``: masked inside :meth:`consume`, the stock full frame otherwise."""
        state = self.by_data.get(data)
        if state is None:
            return original(data)
        if self.live is not None and not state.raw_reader:
            return state.masked_draw(original, self.live)
        result = original(data)
        state.pending = None
        return result

    def read(self, camera, original) -> None:
        """Replacement of the camera's ``_update_outdated_buffers``, which every read of ``camera.data`` runs."""
        state = self.cameras[camera]
        if self.live is None:
            state.raw_reader = True
        original()
        # Two observations can read the same sensor frame with different live
        # rows (e.g. a terminal observation). Resolve the first partial draw.
        if state.pending is not None and state.pending is not self.live:
            self.complete(camera)

    def install(self, stack: ExitStack) -> None:
        """Patch the renderers, the cameras and the feature term; ``stack`` undoes all of it when it closes."""
        for renderer in {c._renderer for c in self.cameras}:
            stack.enter_context(patch.object(renderer, "render", partial(self.draw, renderer.render)))
        for camera in self.cameras:
            stack.enter_context(
                patch.object(
                    camera, "_update_outdated_buffers", partial(self.read, camera, camera._update_outdated_buffers)
                )
            )
        term = self.term
        if term.degradation is None:
            return
        original_call = type(term).__call__
        original_advance = term.degradation.advance

        def call(instance, *args, **kwargs):
            if instance is not term or term.debug_images is not None:
                return original_call(instance, *args, **kwargs)
            with ExitStack() as scope:

                def advance(*args, **kwargs):
                    live = original_advance(*args, **kwargs)
                    scope.enter_context(self.consume(live))
                    return live

                scope.enter_context(patch.object(term.degradation, "advance", advance))
                return original_call(instance, *args, **kwargs)

        stack.enter_context(patch.object(type(term), "__call__", call))

    def status(self) -> dict:
        """Counters that show the masked path is in use. Reading them waits for the GPU once."""
        draws = {self.names[cam]: state.masked_draws for cam, state in self.cameras.items()}
        return {
            "masked_draws": sum(draws.values()),
            "masked_draws_by_view": draws,
            "skipped_rows": {self.names[cam]: int(state.skipped_rows) for cam, state in self.cameras.items()},
            "full_frame_views": sorted(self.names[cam] for cam, state in self.cameras.items() if state.raw_reader),
        }


@contextmanager
def frozen_renderer(env: ManagerBasedEnv, *, skip_occluded=False, skip_frozen=True, low_res=False):
    """Substitute a masked Warp camera only inside a live-feature consumption scope.

    While the feature term runs, each camera draws only the envs that are live in its column of the mask
    ``VisionDegradation.advance`` returned for this step, and the frozen envs keep the pixels they had. Any other
    read of ``camera.data`` gets a complete frame: a partial draw is completed at the same scene and camera poses
    before the read returns, and that view renders in full from then on. Views with tensor processors and, when a
    video recorder or recorder term is active, all views render in full from the start. On exit every partial frame
    is completed and all stock methods are restored.
    """
    impl = FrozenRenderer(env)
    with ExitStack() as hooks:
        for camera in impl.cameras.values():
            camera.skip_frozen = skip_frozen
            if low_res:
                from .low_res_blurred_render import LowResBlurredRender

                camera.low_res = LowResBlurredRender(camera.sensor, impl.term.degradation)
        if skip_occluded:
            from .occluded_rays import OccludedRays

            degradation = impl.term.degradation
            for camera in impl.cameras.values():
                camera.occlusion = OccludedRays(degradation)
            original_reset = degradation.reset

            def reset(ids):
                original_reset(ids)
                for camera in impl.cameras.values():
                    if not camera.raw_reader and ids.numel():
                        camera.occlusion.reset(ids)

            hooks.enter_context(patch.object(degradation, "reset", reset))
        impl.install(hooks)
        try:
            yield impl
        finally:
            for camera in impl.cameras:
                impl.complete(camera)
            wp.synchronize_device(env.device)


def unsupported_reason(env: ManagerBasedEnv, *, skip_occluded=False, low_res=False) -> str | None:
    """Why frozen views cannot be skipped in ``env``, or None when they can."""
    terms = [
        cfg
        for cfg in env.observation_manager._group_obs_term_cfgs.get("dino", [])
        if hasattr(cfg.func, "_features")
    ]
    if len(terms) != 1:
        return "the task has no single DINO feature term in a 'dino' observation group"
    term = terms[0].func
    if term.degradation is None:
        return "the DINO feature term has no vision degradation, so no view is ever frozen"
    if term.debug_images is not None:
        return "the DINO feature term keeps debug images (keep_images), which reads every view in full"
    cfg = term.degradation.cfg
    intermittent = any(float(w) > 0 for name, w in cfg.get("weights", {}).items() if "intermittent" in name)
    if not low_res and not skip_occluded and not intermittent and max(cfg.get("camera_period") or [1]) == 1:
        return "no intermittent vision config has a positive weight, so no view is ever frozen"
    for sensor_cfg in terms[0].params["sensor_cfgs"]:
        camera = env.scene.sensors[sensor_cfg.name]
        if not isinstance(getattr(camera._renderer, "newton_sensor", None), SensorCamera):
            return f"camera '{sensor_cfg.name}' is not rendered by the Newton Warp renderer"
        if (skip_occluded or low_res) and getattr(camera._render_data.outputs, "color_image", None) is None:
            return f"camera '{sensor_cfg.name}' has no RGBA render buffer"
        if low_res and (
            (camera._render_data.width, camera._render_data.height) != (128, 128)
            or camera._render_data._distortion is not None
            or set(camera.cfg.data_types) != {"rgb"}
        ):
            return f"camera '{sensor_cfg.name}' requires an undistorted 128 px RGB camera for low-resolution rendering"
        if camera._tensor_processors:
            return f"camera '{sensor_cfg.name}' has tensor processors, which read every view in full"
    if env.video_recorders or env.recorder_manager.active_terms:
        return "a video recorder or recorder term is active, which reads every view in full"
    return None


@contextmanager
def skip_frozen_view_render(
    env: ManagerBasedEnv, runner=None, report_interval: int = 0, *, skip_occluded=False, skip_frozen=True, low_res=False
):
    """:func:`frozen_renderer` for a training script: falls back to stock rendering and logs what it does.

    Prints ``FROZEN_VIEW_RENDER_SKIP=true`` when the masked renderer is installed, or ``=false reason=...`` and
    leaves the environment untouched when :func:`unsupported_reason` finds a reason. ``FROZEN_VIEW_MASKED_DRAWS=<n>``
    (masked camera draws so far, with the per-view counts) is printed on exit and, given an RSL-RL ``runner``, every
    ``report_interval`` iterations. A view listed under ``full_frame_views`` was read outside the feature term and
    renders in full.

    Args:
        env: The unwrapped environment, after its first reset.
        runner: RSL-RL runner whose ``iteration_callbacks`` carry the periodic report, or None.
        report_interval: Iterations between reports; 0 reports only on exit.
    """
    reason = unsupported_reason(env, skip_occluded=skip_occluded, low_res=low_res)
    if reason is not None:
        print(f"FROZEN_VIEW_RENDER_SKIP=false reason={reason}", flush=True)
        yield None
        return

    def report(impl: FrozenRenderer, suffix: str = "") -> None:
        status = impl.status()
        detail = " ".join(f"{key}={status[key]}" for key in ("masked_draws_by_view", "skipped_rows"))
        print(
            f"FROZEN_VIEW_MASKED_DRAWS={status['masked_draws']} {detail}"
            f" full_frame_views={status['full_frame_views']}{suffix}",
            flush=True,
        )

    with frozen_renderer(env, skip_occluded=skip_occluded, skip_frozen=skip_frozen, low_res=low_res) as impl:
        print(f"FROZEN_VIEW_RENDER_SKIP={str(skip_frozen).lower()}", flush=True)
        if low_res:
            print("LOW_RES_BLURRED_RENDER=true", flush=True)
        if skip_occluded:
            print("SKIP_OCCLUDED_RAYS=true", flush=True)

        def callback(_, iteration, *args):
            if iteration % report_interval == 0:
                report(impl, f" iteration={iteration}")

        periodic = runner is not None and report_interval > 0
        if periodic:
            runner.iteration_callbacks.append(callback)
        try:
            yield impl
        finally:
            if periodic:
                runner.iteration_callbacks.remove(callback)
            report(impl)
