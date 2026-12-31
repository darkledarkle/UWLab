# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks of which camera draws the frozen-view render skip masks, on stand-ins for the env and renderer.

The masked draw itself needs CUDA and the Newton renderer; ``_Camera.masked_draw`` is replaced by a recorder here.
"""

import torch
from types import SimpleNamespace

import pytest
from newton.sensors import SensorCamera

from uwlab_tasks.manager_based.manipulation.nist.utils import frozen_view_render as fvr

NUM_ENVS = 4
WEIGHTS = {"clean": 1.0, "intermittent_easy": 1.0}


class _Renderer:
    def __init__(self):
        self.newton_sensor = object.__new__(SensorCamera)
        self.full_draws = []

    def render(self, data):
        self.full_draws.append(data)


class _Sensor:
    def __init__(self, name):
        self.name, self._render_data, self._renderer, self._tensor_processors = name, object(), _Renderer(), []
        self.outdated = True

    def _update_outdated_buffers(self):
        if self.outdated:
            self._renderer.render(self._render_data)
        self.outdated = False

    @property
    def data(self):
        self._update_outdated_buffers()
        return self


class _Degradation:
    def __init__(self, weights):
        self.cfg = {"weights": weights}
        self.next_live = torch.ones(NUM_ENVS, 2, dtype=torch.bool)

    def advance(self, pose=None):
        return self.next_live


class _Term:
    def __init__(self, env, weights=WEIGHTS):
        self.env, self.degradation, self.debug_images = env, _Degradation(weights), None

    def _features(self, x):
        return x

    def __call__(self):
        live = None if self.degradation is None else self.degradation.advance()
        for sensor in self.env.scene.sensors.values():
            sensor.data
        return live


def _env(**term_kwargs):
    sensors = {name: _Sensor(name) for name in ("side_camera", "wrist_camera")}
    env = SimpleNamespace(
        num_envs=NUM_ENVS,
        device="cpu",
        scene=SimpleNamespace(sensors=sensors),
        video_recorders=[],
        recorder_manager=SimpleNamespace(active_terms=[]),
    )
    term = _Term(env, **term_kwargs)
    cfg = SimpleNamespace(func=term, params={"sensor_cfgs": [SimpleNamespace(name=name) for name in sensors]})
    env.observation_manager = SimpleNamespace(_group_obs_term_cfgs={"dino": [cfg]})
    return env, term, list(sensors.values())


@pytest.fixture
def masked(monkeypatch):
    """Record masked draws as ``(camera name, live mask)`` instead of running them."""
    draws = []

    def masked_draw(self, draw, live):
        draws.append((self.sensor.name, live))
        self.pending = live
        self.masked_draws += 1

    monkeypatch.setattr(fvr._Camera, "masked_draw", masked_draw)
    return draws


def _step(sensors):
    for sensor in sensors:
        sensor.outdated = True


def test_feature_term_draws_masked_with_its_live_rows_and_everything_is_restored(masked):
    env, term, sensors = _env()
    stock_call = _Term.__call__
    stock_methods = [(s._update_outdated_buffers.__func__, s._renderer.render.__func__) for s in sensors]
    with fvr.frozen_renderer(env) as impl:
        term.degradation.next_live = live = torch.tensor([[True, False]] * NUM_ENVS)
        assert term() is live
        assert [(name, mask is live) for name, mask in masked] == [("side_camera", True), ("wrist_camera", True)]
        assert all(not s._renderer.full_draws for s in sensors)
        assert impl.status()["masked_draws"] == 2 and impl.status()["full_frame_views"] == []
    # Leaving the scope completes both partial frames with one stock draw each.
    assert all(len(s._renderer.full_draws) == 1 for s in sensors)
    assert _Term.__call__ is stock_call and term.degradation.advance.__func__ is _Degradation.advance
    assert stock_methods == [(s._update_outdated_buffers.__func__, s._renderer.render.__func__) for s in sensors]
    assert all("render" not in vars(s._renderer) and "_update_outdated_buffers" not in vars(s) for s in sensors)


def test_raw_read_completes_the_frame_and_keeps_that_view_in_full(masked):
    env, term, (side, wrist) = _env()
    with fvr.frozen_renderer(env) as impl:
        term()
        side.data  # a reader outside the feature term
        assert len(side._renderer.full_draws) == 1 and not wrist._renderer.full_draws
        assert impl.status()["full_frame_views"] == ["side_camera"]
        masked.clear()
        _step((side, wrist))
        term()
        assert [name for name, _ in masked] == ["wrist_camera"]
        assert len(side._renderer.full_draws) == 2


def test_second_feature_call_on_the_same_frame_completes_it(masked):
    env, term, sensors = _env()
    with fvr.frozen_renderer(env) as impl:
        term()
        term.degradation.next_live = torch.zeros(NUM_ENVS, 2, dtype=torch.bool)
        term()  # same sensor frame, other live rows: no new draw is due, so the partial one is filled
        assert len(masked) == 2 and all(len(s._renderer.full_draws) == 1 for s in sensors)
        assert impl.status()["full_frame_views"] == []


def test_recorders_and_other_terms_get_full_frames(masked):
    env, term, sensors = _env()
    env.video_recorders = [object()]
    with fvr.frozen_renderer(env):
        term()
        assert not masked and all(len(s._renderer.full_draws) == 1 for s in sensors)
    env, term, sensors = _env()
    with fvr.frozen_renderer(env):
        _Term(env)()  # another instance of the term class is left alone
        assert not masked and all(len(s._renderer.full_draws) == 1 for s in sensors)


def test_consume_rejects_a_mask_of_the_wrong_shape_or_type(masked):
    env, _, _ = _env()
    impl = fvr.FrozenRenderer(env)
    for live in (torch.ones(NUM_ENVS, 3, dtype=torch.bool), torch.ones(NUM_ENVS, 2)):
        with pytest.raises(ValueError), impl.consume(live):
            pass


def test_unsupported_configurations_fall_back_to_stock_without_patching(masked, capsys):
    def reason(change):
        env, term, sensors = _env()
        change(env, term, sensors)
        text = fvr.unsupported_reason(env)
        with fvr.skip_frozen_view_render(env) as impl:
            assert (impl is None) == (text is not None)
            if text is not None:
                assert all("render" not in vars(s._renderer) for s in sensors)
        assert ("FROZEN_VIEW_RENDER_SKIP=false reason=" in capsys.readouterr().out) == (text is not None)
        return text

    assert reason(lambda env, term, sensors: None) is None
    assert "no single DINO" in reason(lambda env, term, s: env.observation_manager._group_obs_term_cfgs.clear())
    assert "no vision degradation" in reason(lambda env, term, s: setattr(term, "degradation", None))
    assert "keep_images" in reason(lambda env, term, s: setattr(term, "debug_images", []))
    assert "no intermittent" in reason(lambda env, term, s: term.degradation.cfg.update(weights={"clean": 1.0}))
    assert "Newton Warp" in reason(lambda env, term, s: setattr(s[1]._renderer, "newton_sensor", None))
    assert "tensor processors" in reason(lambda env, term, s: s[0]._tensor_processors.append(object()))
    assert "recorder" in reason(lambda env, term, s: env.recorder_manager.active_terms.append("x"))


def test_training_scope_reports_masked_draws_on_exit_and_at_the_interval(masked, capsys):
    env, term, sensors = _env()
    runner = SimpleNamespace(iteration_callbacks=[])
    with fvr.skip_frozen_view_render(env, runner, report_interval=2) as impl:
        assert impl is not None and len(runner.iteration_callbacks) == 1
        for iteration in range(3):
            _step(sensors)
            term()
            runner.iteration_callbacks[0](runner, iteration, {}, {})
    assert runner.iteration_callbacks == []
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("FROZEN_VIEW")]
    assert lines[0] == "FROZEN_VIEW_RENDER_SKIP=true"
    assert [line.split()[0] for line in lines[1:]] == [f"FROZEN_VIEW_MASKED_DRAWS={n}" for n in (2, 6, 6)]
    assert lines[1].endswith("iteration=0") and lines[2].endswith("iteration=2")


def test_half_rate_camera_is_reason_enough_to_skip():
    env, term, _ = _env(weights={"clean": 1.0})
    assert "no view is ever frozen" in fvr.unsupported_reason(env)
    term.degradation.cfg["camera_period"] = [2, 1]
    assert fvr.unsupported_reason(env) is None


def test_only_medium_and_hard_blur_use_the_second_pass_after_config_changes():
    from uwlab_tasks.manager_based.manipulation.nist.mdp.vision_degradation import CONFIGS
    from uwlab_tasks.manager_based.manipulation.nist.utils.low_res_blurred_render import LowResBlurredRender

    config = torch.arange(len(CONFIGS))
    render = LowResBlurredRender(SimpleNamespace(_render_data=SimpleNamespace(width=128)), SimpleNamespace(config=config))
    expected = torch.tensor([name in {"blur_noise_medium", "blur_noise_hard"} for name in CONFIGS])
    assert render.size == 64 and torch.equal(render.selected(), expected)
    config.copy_(config.flip(0))
    assert torch.equal(render.selected(), expected.flip(0))


def test_blur_draws_partition_live_rows_and_skip_empty_pass(monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr(fvr.torch.cuda, "current_stream", lambda device: None)
    monkeypatch.setattr(fvr.wp, "stream_from_torch", lambda stream: None)
    monkeypatch.setattr(fvr.wp, "ScopedStream", lambda *args, **kwargs: nullcontext())
    sensor = SimpleNamespace(
        _render_data=SimpleNamespace(graph=None),
        _renderer=SimpleNamespace(newton_sensor=SimpleNamespace(update=lambda: None)),
        _tensor_processors=[],
    )
    cam = fvr._Camera(sensor, 0, torch.arange(4, dtype=torch.int32))
    low = torch.tensor([False, True, False, True])
    calls = []
    cam.low_res = SimpleNamespace(
        selected=lambda: low,
        draw=lambda draw, rows: calls.append(("low", cam.indices.tolist(), rows.tolist())),
    )
    live = torch.tensor([[True], [True], [False], [False]])
    draw = lambda data: calls.append(("full", cam.indices.tolist()))
    cam.masked_draw(draw, live)
    disabled = fvr.DISABLE_PRESERVE
    assert calls == [("full", [0, disabled, disabled, disabled]), ("low", [disabled, 1, disabled, disabled], [1])]
    calls.clear()
    low.zero_()
    cam.masked_draw(draw, live)
    assert calls == [("full", [0, 1, disabled, disabled])]
