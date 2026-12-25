"""Physical signal origins and opt-in controller observation contracts."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openmotion.observations import ObservationField, ObservationSpec, validate_controller_observation
from openmotion.runtime import RobotSession, check_controller_compatibility, JointCommand

mujoco = pytest.importorskip("mujoco")
ROOT = Path(__file__).resolve().parents[1]


def robot():
    path = ROOT / "examples/general/contributor_roundtrip/body.xml"
    xml = path.read_text().replace('<freejoint/>', '<freejoint/><inertial pos=".12 0 .04" mass="2" diaginertia=".02 .03 .04"/>')
    result = RobotSession(path, model_xml=xml, dt=.006, settle_time=0)
    result.reset(reset_mode="native_keyframe")
    return result


def test_body_origin_and_com_velocity_are_distinct_physical_points():
    r = robot(); m, d = r.env.model, r.env.data
    # A rotated trunk with an offset inertial COM makes a point mix-up visible.
    d.qpos[3:7] = [np.cos(.4), 0, 0, np.sin(.4)]
    d.qvel[:6] = [.1, .2, .3, .4, -.2, 1.]
    mujoco.mj_forward(m, d)
    obs = r.observe(); b = r.env.profile.trunk_body
    rotation = d.xmat[b].reshape(3, 3)
    origin = np.zeros((3, m.nv)); com = np.zeros_like(origin)
    mujoco.mj_jacBody(m, d, origin, None, b)
    mujoco.mj_jacBodyCom(m, d, com, None, b)
    np.testing.assert_allclose(obs['base_vel'], origin @ d.qvel)
    np.testing.assert_allclose(obs['linear_velocity_origin_body'], rotation.T @ (origin @ d.qvel))
    np.testing.assert_allclose(obs['linear_velocity_body'], rotation.T @ (com @ d.qvel))
    assert np.linalg.norm(obs['linear_velocity_body']-obs['linear_velocity_origin_body']) > .05
    r.observation_spec.validate(obs)


@pytest.mark.parametrize('key,value', [('unit','cm/s'),('frame','world'),('point','trunk_origin'),
                                      ('source','imu_estimator'),('clock','wall'),('shape',(6,))])
def test_semantic_mismatch_refused_without_stepping(key,value):
    r=robot(); field=next(f for f in r.observation_spec.fields if f.name=='linear_velocity_body')
    ctrl=SimpleNamespace(required_observation_spec=ObservationSpec((replace(field,**{key:value}),)))
    before=r.env.data.qpos.copy(); before_t=r.env.data.time
    with pytest.raises(ValueError,match='Observation semantics differ'):
        check_controller_compatibility(ctrl,r)
    np.testing.assert_array_equal(r.env.data.qpos,before)
    assert r.env.data.time==before_t


def test_unknown_field_and_joint_order_are_not_inferred():
    r=robot()
    f=ObservationField('camera',(3,),'1','camera','optical_center','rgb_sensor')
    with pytest.raises(ValueError,match='unavailable'):
        r.observation_spec.require(ObservationSpec((f,)))
    f=next(f for f in r.observation_spec.fields if f.name=='joint_pos')
    with pytest.raises(ValueError,match='ordered joint_names'):
        ObservationSpec((f,))
    with pytest.raises(ValueError,match='joint order'):
        r.observation_spec.require(ObservationSpec((f,),('different_joint',)))


@pytest.mark.parametrize('value',[np.zeros(4),np.array([0,np.nan,0]),np.array(['0','1','2']),True])
def test_controller_numeric_contract_rejects_bad_input(value):
    r=robot(); f=next(f for f in r.observation_spec.fields if f.name=='base_pos')
    c=SimpleNamespace(required_observation_spec=ObservationSpec((f,)))
    obs=r.observe();obs['base_pos']=value
    with pytest.raises(ValueError,match='finite numeric'):
        validate_controller_observation(c,obs)


def test_opt_in_does_not_change_legacy_physics():
    a,b=robot(),robot()
    for r in (a,b):
        r.env.kp[:]=.3
        r.env.kd[:]=.03
    c=SimpleNamespace(required_observation_spec=a.observation_spec)
    check_controller_compatibility(c,a)
    check_controller_compatibility(SimpleNamespace(),b)
    for _ in range(40):
        validate_controller_observation(c,a.observe())
        cmd=JointCommand(np.array([.02]),a.joint_names)
        a.step(cmd);b.step(cmd)
        np.testing.assert_array_equal(a.env.data.qpos,b.env.data.qpos)
        np.testing.assert_array_equal(a.env.data.qvel,b.env.data.qvel)


@pytest.mark.parametrize('bad',[False,True])
def test_schema2_real_plugin_contract_before_physics_and_at_inference(tmp_path,monkeypatch,bad):
    import json
    from test_joint_actions import fixture,plugin,config
    from openmotion import runtime,tasks,plugins,experiments_v2
    controllers=dict(runtime._CONTROLLERS); registry=tasks.snapshot_tasks(); cache=dict(plugins._PLUGIN_CACHE)
    try:
        fixture(tmp_path,'torque')
        text=plugin('torque')
        text='from openmotion.observations import ObservationField, ObservationSpec\n'+text
        spec=("    required_observation_spec=ObservationSpec((ObservationField('base_pos',(3,),"
              +repr('cm' if bad else 'm')+",'world','trunk_origin','mujoco_state'),))\n")
        text=text.replace('class PhysicalController:\n','class PhysicalController:\n'+spec)
        (tmp_path/'plugin.py').write_text(text)
        actual=experiments_v2.validate_controller_observation; checks=[]; steps=[]
        def checked(c,o):
            actual(c,o);checks.append(float(o['t']))
        original=mujoco.mj_step
        def stepped(*a,**kw):
            steps.append(1);return original(*a,**kw)
        monkeypatch.setattr(experiments_v2,'validate_controller_observation',checked)
        monkeypatch.setattr(mujoco,'mj_step',stepped)
        output=tmp_path/'run'
        if bad:
            with pytest.raises(ValueError,match='Observation semantics differ'):
                experiments_v2.run_experiment_v2(config(),output,root=tmp_path)
            assert not output.exists() and not steps and not checks
        else:
            experiments_v2.run_experiment_v2(config(),output,root=tmp_path)
            rows=[json.loads(x) for x in (output/'runs.jsonl').read_text().splitlines()]
            assert all(r['status']=='completed' for r in rows)
            assert len(checks)==40 and len(steps)==120
    finally:
        runtime._CONTROLLERS.clear();runtime._CONTROLLERS.update(controllers)
        tasks.restore_tasks(registry)
        plugins._PLUGIN_CACHE.clear();plugins._PLUGIN_CACHE.update(cache)
