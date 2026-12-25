"""Native points must agree with independent MuJoCo kinematics and observations."""
import numpy as np
import pytest

from openmotion.bench.native_velocity_measurement import (
    bind_velocity_point, measure_velocity_point,
)

mujoco = pytest.importorskip('mujoco')


def make_model(sensor_name='local_linvel_pelvis', sensor_type='velocimeter',
               site_quat='1 0 0 0', other_body=False):
    site = f'<site name="native_imu" pos=".17 -.09 .13" quat="{site_quat}"/>'
    trunk_site = '' if other_body else site
    extra = f'<body name="other" pos=".4 0 0">{site}</body>' if other_body else ''
    return mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <body name="trunk" pos=".3 -.2 1.1"><freejoint/>
        <inertial pos="-.12 .07 .04" quat=".9238795325 .3826834324 0 0"
                  mass="2" diaginertia=".11 .21 .27"/>
        <geom type="sphere" size=".05"/>{trunk_site}{extra}
      </body></worldbody><sensor>
      <{sensor_type} name="{sensor_name}" site="native_imu"/>
      </sensor></mujoco>''')


def moving_data(model):
    data = mujoco.MjData(model)
    quat = np.array([.7, -.2, .4, .5])
    data.qpos[3:7] = quat / np.linalg.norm(quat)
    data.qvel[:] = [.31, -.47, .23, .6, -.8, .9]
    mujoco.mj_forward(model, data)
    return data


@pytest.mark.parametrize('deployment,sensor_name', [
    ('pg_unitree_g1', 'local_linvel_pelvis'),
    ('pg_booster_t1', 'local_linvel'),
])
def test_site_binding_records_actual_model_point(deployment, sensor_name):
    model = make_model(sensor_name)
    binding = bind_velocity_point(model, deployment, 'trunk')
    assert binding['body_id'] == model.body('trunk').id
    assert binding['body_name'] == 'trunk'
    assert binding['kind'] == 'site'
    assert binding['point_id'] == model.site('native_imu').id
    assert binding['point_name'] == 'native_imu'
    assert binding['sensor_name'] == sensor_name
    assert binding['axis_frame'] == 'trunk_body'
    np.testing.assert_allclose(binding['local_offset_m'], [.17, -.09, .13])


@pytest.mark.parametrize('deployment,sensor_name', [
    ('pg_unitree_g1', 'local_linvel_pelvis'),
    ('pg_booster_t1', 'local_linvel'),
    ('microduck_velocity_v1', 'unused_sensor'),
])
def test_velocity_matches_point_jacobian_and_independent_native_observation(deployment, sensor_name):
    model = make_model(sensor_name)
    data = moving_data(model)
    binding = bind_velocity_point(model, deployment, 'trunk')
    result = measure_velocity_point(model, data, binding)
    body = model.body('trunk').id
    rotation = data.xmat[body].reshape(3, 3)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros_like(jacp)
    mujoco.mj_jacBodyCom(model, data, jacp, jacr, body)
    com_world_velocity = jacp @ data.qvel
    omega_world = jacr @ data.qvel
    np.testing.assert_allclose(result['com_velocity_world'], com_world_velocity, atol=1e-12)
    np.testing.assert_allclose(result['com_velocity_body'], rotation.T @ com_world_velocity, atol=1e-12)
    np.testing.assert_allclose(result['angular_velocity_world'], omega_world, atol=1e-12)
    np.testing.assert_allclose(result['com_world'], data.xipos[body], atol=1e-12)
    np.testing.assert_allclose(result['body_rotation_world'], rotation, atol=1e-12)
    if deployment == 'microduck_velocity_v1':
        assert binding['kind'] == 'body_origin'
        assert binding['point_id'] == body
        assert binding['point_name'] == 'trunk'
        assert binding['sensor_name'] is None
        np.testing.assert_array_equal(binding['local_offset_m'], np.zeros(3))
        point_world = data.xpos[body]
        mujoco.mj_jacBody(model, data, jacp, jacr, body)
        independent_native = rotation.T @ data.qvel[:3]
    else:
        site = model.site('native_imu').id
        point_world = data.site_xpos[site]
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        independent_native = data.sensor(sensor_name).data.copy()
    expected = rotation.T @ (jacp @ data.qvel)
    np.testing.assert_allclose(result['point_world'], point_world, atol=1e-12)
    np.testing.assert_allclose(result['native_velocity_body'], expected, atol=1e-12)
    np.testing.assert_allclose(result['native_sensor_velocity_body'], independent_native, atol=1e-12)
    np.testing.assert_allclose(result['native_velocity_body'], independent_native, atol=1e-12)
    assert np.linalg.norm(expected - result['com_velocity_body']) > .05


def test_measurement_does_not_mutate_state_or_run_control_callback():
    model = make_model()
    data = moving_data(model)
    binding = bind_velocity_point(model, 'pg_unitree_g1', 'trunk')
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    before = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, before, spec)
    cached = {name: getattr(data, name).copy() for name in
              ('xpos', 'xipos', 'xmat', 'site_xpos', 'sensordata', 'cvel')}
    calls = []
    def callback(model, data):
        calls.append(True)
    previous = mujoco.get_mjcb_control()
    mujoco.set_mjcb_control(callback)
    try:
        measure_velocity_point(model, data, binding)
        assert mujoco.get_mjcb_control() is callback
    finally:
        mujoco.set_mjcb_control(previous)
    after = np.empty_like(before)
    mujoco.mj_getState(model, data, after, spec)
    np.testing.assert_array_equal(after, before)
    for name, value in cached.items():
        np.testing.assert_array_equal(getattr(data, name), value)
    assert calls == []


@pytest.mark.parametrize('kwargs', [
    {'site_quat': '.9238795325 0 0 .3826834324'},
    {'other_body': True},
    {'sensor_type': 'gyro'},
    {'sensor_name': 'wrong_sensor'},
])
def test_binding_rejects_incompatible_native_sensor(kwargs):
    with pytest.raises(ValueError):
        bind_velocity_point(make_model(**kwargs), 'pg_unitree_g1', 'trunk')


def test_binding_rejects_unknown_deployment_and_missing_body():
    model = make_model()
    with pytest.raises(ValueError):
        bind_velocity_point(model, 'unregistered_robot', 'trunk')
    with pytest.raises(ValueError):
        bind_velocity_point(model, 'pg_unitree_g1', 'missing')


@pytest.mark.parametrize('joint', ['', '<joint type="hinge"/>'])
def test_root_origin_binding_requires_free_root_joint(joint):
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <body name="trunk">{joint}<geom type="sphere" size=".1"/></body>
      </worldbody></mujoco>''')
    with pytest.raises(ValueError, match='free root'):
        bind_velocity_point(model, 'microduck_velocity_v1', 'trunk')


def test_measurements_own_their_arrays():
    model = make_model()
    data = moving_data(model)
    result = measure_velocity_point(model, data,
                                   bind_velocity_point(model, 'pg_unitree_g1', 'trunk'))
    snapshots = {name: value.copy() for name, value in result.items()}
    data.qpos[:3] += [1., 2., 3.]
    data.qvel[:] *= -2.
    mujoco.mj_forward(model, data)
    for name, expected in snapshots.items():
        np.testing.assert_array_equal(result[name], expected)
