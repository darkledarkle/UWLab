# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the native substep and policy-window boundaries using Warp's CPU device."""

from types import SimpleNamespace

import pytest
import numpy as np
import warp as wp
from isaaclab.managers import SceneEntityCfg

from uwlab_tasks.manager_based.manipulation.nist.mdp.averaged_wrist import AveragedWristWrench


from uwlab_tasks.manager_based.manipulation.nist.mdp.wrist_ft import WristWrench, wrist_ft_model


class Scene(dict):
    pass


def array(value, dtype):
    return wp.array(np.asarray(value), dtype=dtype, device="cpu")


def readings(fz, tz, quaternion):
    reaction = array([[[[0] * 6, [0, 0, fz, 0, 0, tz]]]], wp.spatial_vector)
    identity_position = [0, 0, 0, *quaternion]
    poses = array([[[identity_position, identity_position]]], wp.transform)
    return SimpleNamespace(body_parent_f=reaction), SimpleNamespace(body_q=poses)


@pytest.mark.parametrize("average", [False, True])
def test_wrist_source_and_policy_window(average):
    # Signed samples after gravity compensation and the 180-degree base rotation on alternating solves.
    a = readings(1.0, 0.2, [0, 0, 0, 1])
    b = readings(7.0, 0.6, [1, 0, 0, 0])
    zeros = array([[[0, 0, 0], [0, 0, 0]]], wp.vec3)
    sensor = SimpleNamespace(
        find_bodies=lambda name: ([0], [name]),
        _joint_child=array([1], int),
        _root_view=SimpleNamespace(
            link_labels=["base", "wrist"],
            get_attribute=getattr_observable,
            get_link_transforms=lambda state: state.body_q,
        ),
        _sim_bind_body_parent_f=b[0].body_parent_f[:, 0],
        _sim_bind_body_q=b[1].body_q[:, 0],
        _sim_bind_body_com=zeros,
        _sim_bind_joint_X_c=array([[[0, 0, 0, 0, 0, 0, 1]]], wp.transform),
    )
    backend = SimpleNamespace(
        model=SimpleNamespace(body_label=["base", "wrist"]),
        num_substeps=8,
        solver=SimpleNamespace(
            mj_model=SimpleNamespace(nbody=2, body_parentid=[0, 0]),
            mjc_body_to_newton=array([0, 1], int),
            mjw_model=SimpleNamespace(body_mass=array([[0, 0.5]], float),
                                      opt=SimpleNamespace(gravity=array([[0, 0, -10]], wp.vec3))),
            mjw_data=SimpleNamespace(xipos=zeros, xpos=zeros),
        ),
    )
    callbacks = []
    manager = SimpleNamespace(backend=backend, register_post_solver_substep_callback=callbacks.append,
                              unregister_post_solver_substep_callback=callbacks.remove)
    scene = Scene(robot=SimpleNamespace(find_joints=lambda names: ([0], names)))
    scene.sensors = {"wrist_ft": sensor}
    env = SimpleNamespace(
        sim=SimpleNamespace(backend_manager=manager), cfg=SimpleNamespace(decimation=5, average_wrist_wrench=average),
        num_envs=1, device="cpu", step_dt=0.05, scene=scene, _averaged_wrist_sources=[],
    )
    force, torque = [
        wrist_ft_model(SimpleNamespace(params={"component": channel, "sensor_cfg": SceneEntityCfg("wrist_ft")}), env)
        for channel in ("force", "torque")
    ]
    source = force.source
    assert source is torque.source
    if not average:
        assert type(source) is WristWrench
        assert not callbacks and not env._averaged_wrist_sources
        np.testing.assert_allclose(source.read(1), [[0, 0, 2.0, 0, 0, 0.6]], atol=1e-6)
        return
    assert type(source) is AveragedWristWrench
    assert env._averaged_wrist_sources == [source]
    record, = callbacks
    record(None, *a, 0.00125)  # Setup solves precede the first action.
    source.begin_step()
    for idx in range(39):
        record(None, *(a if idx % 2 == 0 else b), 0.00125)
    np.testing.assert_array_equal(source.read(1), np.zeros((1, 6)))
    record(None, *b, 0.00125)
    # Fz [4, 2] N and Tz [-0.2, 0.6] Nm before averaging.
    expected = [[0, 0, 3.0, 0, 0, 0.2]]
    np.testing.assert_allclose(source.read(1), expected, atol=1e-6)
    for _ in range(40):
        record(None, *a, 0.00125)  # Extra reset-settling steps during this transition.
    np.testing.assert_allclose(source.read(1), expected, atol=1e-6)
    source.begin_step()
    record(None, *a, 0.00125)
    source.begin_step()  # Starting a new action discards a partial window.
    for _ in range(40):
        record(None, *b, 0.00125)
    np.testing.assert_allclose(source.read(2), [[0, 0, 2.0, 0, 0, 0.6]], atol=1e-6)
    source.close()
    assert not callbacks


def getattr_observable(name, observable):
    return getattr(observable, name)
