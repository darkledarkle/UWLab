"""Render only the world/view pairs consumed by the RGB task's DINO observation."""
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
import warp as wp
from newton.sensors import SensorCamera


class _Camera:
    def __init__(self, sensor, column, world_ids):
        self.sensor = sensor
        self.data = sensor._render_data
        self.column = column
        self.world_ids = world_ids
        self.indices = torch.empty_like(world_ids)
        self.warp_indices = wp.from_torch(self.indices)
        self.graph = None
        self.pending = None
        self.masked_draws = 0
        # External readers may keep a reference to the public sensor output.
        # Once exposed, keep it fresh on subsequent steps, including if recording.
        self.raw_reader = bool(sensor._tensor_processors)

    def masked_draw(self, draw, live):
        r = self.sensor._renderer
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.indices.device)),
                             sync_enter=True, sync_exit=True):
            self.indices.copy_(torch.where(live[:, self.column], self.world_ids,
                                           int(SensorCamera.WorldRenderFlag.DISABLE_PRESERVE)))
            with patch.object(self.data, "graph", self.graph):
                sensor = r.newton_sensor
                with patch.object(sensor, "update", partial(sensor.update, world_indices=self.warp_indices)):
                    result = draw(self.data)
                self.graph = self.data.graph
        self.pending = live
        self.masked_draws += 1
        return result


class FrozenRenderer:
    def __init__(self, env):
        cfg, = [c for c in env.observation_manager._group_obs_term_cfgs["dino"]
                if hasattr(c.func, "_features")]
        self.term = cfg.func
        self.env = env
        self.live = None
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)
        views = [env.scene.sensors[c.name] for c in cfg.params["sensor_cfgs"]]
        self.cameras = {cam: _Camera(cam, i, ids) for i, cam in enumerate(views)}
        if env.video_recorders or env.recorder_manager.active_terms:
            # Recorders may cache a raw tensor alias before the fast scope starts.
            for camera in self.cameras.values():
                camera.raw_reader = True
        self.by_data = {v.data: v for v in self.cameras.values()}

    @contextmanager
    def consume(self, live):
        """Replay hook: declare the exact (world, camera) rows read by this consumer."""
        if live.dtype != torch.bool or live.shape != (self.env.num_envs, len(self.cameras)):
            raise ValueError("Expected a boolean array of shape (worlds, cameras)")
        with patch.object(self, "live", live):
            yield

    def complete(self, camera):
        """Fill a partially rendered image at the resident scene and camera poses."""
        state = self.cameras[camera]
        if state.pending is not None:
            with patch.object(self, "live", None):
                camera._renderer.render(state.data)

    def draw(self, original, data):
        state = self.by_data.get(data)
        if state is None:
            return original(data)
        if self.live is not None and not state.raw_reader:
            return state.masked_draw(original, self.live)
        result = original(data)
        state.pending = None
        return result

    def read(self, camera, original):
        state = self.cameras[camera]
        if self.live is None:
            state.raw_reader = True
        original()
        # Two observations can read the same sensor frame with different live
        # rows (e.g. a terminal observation). Resolve the first partial draw.
        if state.pending is not None and state.pending is not self.live:
            self.complete(camera)

    def install(self, stack):
        for renderer in {c._renderer for c in self.cameras}:
            stack.enter_context(patch.object(renderer, "render", partial(self.draw, renderer.render)))
        for camera in self.cameras:
            stack.enter_context(patch.object(camera, "_update_outdated_buffers",
                                             partial(self.read, camera, camera._update_outdated_buffers)))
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


@contextmanager
def frozen_renderer(env):
    """Substitute a masked Warp camera only inside a live-feature consumption scope."""
    impl = FrozenRenderer(env)
    with ExitStack() as hooks:
        impl.install(hooks)
        try:
            yield impl
        finally:
            for camera in impl.cameras:
                impl.complete(camera)
            wp.synchronize_device(env.device)
