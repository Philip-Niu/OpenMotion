import math
import numpy as np
from openmotion.bench.native_benchmark import termination,success,wilson,canonical_hash,perturb_reset
from openmotion.bench.native_geometry import ground_height

def test_terminal_priority_and_success():
    assert termination(finite=False,contact=True,clearance=0,tilt=2,H=1)=='nonfinite'
    assert termination(finite=True,contact=False,clearance=.6,tilt=.2,H=1) is None
    assert not success(False,9,0,0,'flat')
    assert success(True,2,1,.79,'flat')
    assert not success(True,2,0,.8,'flat')

def test_wilson_and_hash():
    low,high=wilson(20,20)
    assert .83<low<.85 and high==1
    assert canonical_hash(dict(a=1,b=2))==canonical_hash(dict(b=2,a=1))

def test_ground_height_steps_and_ramp():
    scene=dict(height_m=1,origin_xy=[0,0],terrain='steps',geometries=[dict(pos=[1,0,.12],size=[.3,2,.12])])
    assert ground_height(scene,1,0)==.24
    assert ground_height(scene,1,3)==0
    scene.update(terrain='ramp',terrain_parameters=dict(ramp_angle_rad=math.radians(8)))
    assert np.isclose(ground_height(scene,2,0),1.2*math.tan(math.radians(8)))

def test_seed_arrays_are_real_and_repeatable():
    import pytest
    mj=pytest.importorskip('mujoco')
    m=mj.MjModel.from_xml_string('<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom size=".1"/><body><joint name="hinge" range="-1 1"/><geom size=".1" pos="0 0 .3"/></body></body></worldbody></mujoco>')
    def sample(seed):
        d=mj.MjData(m);r=perturb_reset(m,d,['hinge'],1.,seed);return d.qpos.copy(),d.qvel.copy(),r
    a=sample(100);b=sample(100);c=sample(101)
    assert np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1])
    assert not np.array_equal(a[0],c[0]) and not np.array_equal(a[1],c[1])


def test_protocol_and_freeze_fail_closed():
    import pytest
    from openmotion.bench.native_benchmark import validate_protocol,validate_freeze,EXECUTION_CONTRACT
    validate_protocol({'native_execution':EXECUTION_CONTRACT})
    with pytest.raises(ValueError):validate_protocol({})
    with pytest.raises(ValueError):validate_freeze({'source':'old'},{'source':'new'})

def test_exception_keeps_trace_and_initial(tmp_path):
    import pytest,json
    mj=pytest.importorskip('mujoco')
    from openmotion.bench.native_benchmark import run_trial
    class Session:
        contract=dict(qualification_status='qualified',trunk_body='torso',forbidden_contact_bodies=['torso'],controlled_joint_names=['hinge'],command_range=[0,1],asset_paths=[])
        def __init__(self):
            self.model=mj.MjModel.from_xml_string('<mujoco><worldbody><geom name="floor" type="plane" size="0 0 .1"/><body name="torso" pos="0 0 1"><freejoint/><geom size=".1"/><body><joint name="hinge"/><geom size=".1" pos="0 0 .3"/></body></body></worldbody></mujoco>')
            self.data=mj.MjData(self.model)
        def install_scene(self,*args):return dict(height_m=1.,origin_xy=[0,0],terrain='flat',geometries=[],ground_geom_names=['floor'])
        def reset(self):mj.mj_resetData(self.model,self.data)
        def set_command(self,*args):pass
        def tick(self):raise RuntimeError('injected infrastructure failure')
    result=run_trial(lambda spec:Session(),{'id':'fake'},'flat',100,tmp_path,{},horizon=.02)
    assert result['status']=='infrastructure_error'
    assert 'initial' in result and result['trace_samples']==1
    assert (tmp_path/'fake__flat__100.npz').exists()
    assert json.loads((tmp_path/'fake__flat__100.json').read_text())['initial']==result['initial']


def test_appended_scene_preserves_native_mapping_and_pairs():
    import pytest
    from types import SimpleNamespace
    mj=pytest.importorskip('mujoco')
    from openmotion.bench.native_geometry import make_native_scene
    xml='<mujoco><worldbody><geom name="floor" type="plane" size="0 0 .1"/><body name="torso" pos="0 0 1"><freejoint/><geom size=".1"/><body><joint name="hinge"/><geom name="foot" size=".1" pos="0 0 .3"/></body></body></worldbody><contact><pair geom1="floor" geom2="foot"/></contact></mujoco>'
    def scene(seed):
        m=mj.MjModel.from_xml_string(xml)
        env=SimpleNamespace(model=m,data=mj.MjData(m),model_xml=xml,model_assets={},profile=SimpleNamespace(standing_qpos=m.qpos0.copy(),trunk_body=1))
        robot=SimpleNamespace(env=env)
        result=make_native_scene(robot,'rough',seed)
        assert env.model.nq==m.nq and env.model.nv==m.nv
        assert np.array_equal(env.model.jnt_qposadr,m.jnt_qposadr)
        assert env.model.npair==121
        return result
    a,b,c=scene(100),scene(100),scene(101)
    assert a==b and a['geometries']!=c['geometries']
    assert len(a['geometries'])==120


def test_scratch_measurement_preserves_live_and_callback():
    import pytest
    mj=pytest.importorskip('mujoco')
    from openmotion.bench.native_benchmark import measurement_data
    m=mj.MjModel.from_xml_string('<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom size=".1"/></body></worldbody></mujoco>')
    d=mj.MjData(m);count=[0]
    def callback(model,data):count[0]+=1
    mj.set_mjcb_control(callback)
    try:
        mj.mj_step(m,d)
        before=np.empty(mj.mj_stateSize(m,mj.mjtState.mjSTATE_INTEGRATION))
        mj.mj_getState(m,d,before,mj.mjtState.mjSTATE_INTEGRATION)
        derived=d.xpos.copy();calls=count[0]
        measured=measurement_data(m,d)
        after=before.copy();mj.mj_getState(m,d,after,mj.mjtState.mjSTATE_INTEGRATION)
        assert np.array_equal(before,after) and np.array_equal(derived,d.xpos)
        assert count[0]==calls and mj.get_mjcb_control() is callback
        assert np.isclose(measured.xpos[1,2],d.qpos[2])
        assert measured.xpos[1,2]!=derived[1,2]
    finally:mj.set_mjcb_control(None)

def test_scene_physical_invariant_detects_mass_and_gain():
    import pytest
    mj=pytest.importorskip('mujoco')
    from openmotion.bench.native_geometry import assert_native_physics_unchanged
    xml='<mujoco><worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody><actuator><motor joint="j"/></actuator></mujoco>'
    a=mj.MjModel.from_xml_string(xml);b=mj.MjModel.from_xml_string(xml)
    assert_native_physics_unchanged(a,b)
    b.body_mass[1]*=2
    with pytest.raises(ValueError,match='body_mass'):assert_native_physics_unchanged(a,b)
    b=mj.MjModel.from_xml_string(xml);b.actuator_gainprm[0,0]*=2
    with pytest.raises(ValueError,match='actuator_gainprm'):assert_native_physics_unchanged(a,b)


def test_cli_process_workers_preserve_planned_rejections(tmp_path,monkeypatch):
    import json
    from openmotion.bench.native_benchmark import main,EXECUTION_CONTRACT
    module=tmp_path/'test_native_reject_factory.py'
    module.write_text("class Session:\n    contract={'qualification_status':'pending','asset_paths':[]}\ndef factory(spec):return Session()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    registry=tmp_path/'registry.json';protocol=tmp_path/'protocol.json';out=tmp_path/'results'
    registry.write_text(json.dumps({'deployments':[{'id':'rejected'}]}))
    protocol.write_text(json.dumps({'native_execution':EXECUTION_CONTRACT}))
    main(['--registry',str(registry),'--protocol',str(protocol),'--factory','test_native_reject_factory:factory','--output',str(out),'--workers','2','--seeds','100','--terrains','flat','rough'])
    assert json.loads((out/'manifest.json').read_text())['planned_trials']==2
    summary=json.loads((out/'summary.json').read_text())
    assert all(c['rejected']==1 and c['planned_n']==1 for c in summary.values())
    assert len(list(out.glob('rejected__*.json')))==2


def test_scene_explicit_runtime_armature_restore_recomputes_constants():
    import pytest
    from types import SimpleNamespace
    mj=pytest.importorskip('mujoco')
    from openmotion.bench.native_geometry import make_native_scene
    xml='<mujoco><worldbody><geom name="floor" type="plane" size="0 0 .1"/><body pos="0 0 1"><freejoint/><geom size=".1"/><body><joint name="hinge"/><geom size=".1" pos="0 0 .3"/></body></body></worldbody></mujoco>'
    m=mj.MjModel.from_xml_string(xml);m.dof_armature[-1]=.1;mj.mj_setConst(m,mj.MjData(m))
    def restore(new):
        new.dof_armature[:]=m.dof_armature
        mj.mj_setConst(new,mj.MjData(new))
        return ['dof_armature','mj_setConst']
    env=SimpleNamespace(model=m,data=mj.MjData(m),model_xml=xml,model_assets={},profile=SimpleNamespace(standing_qpos=m.qpos0.copy(),trunk_body=1),restore_native_parameters=restore)
    scene=make_native_scene(SimpleNamespace(env=env),'flat',100)
    assert scene['native_runtime_parameters_restored']==['dof_armature','mj_setConst']
    assert np.array_equal(env.model.dof_invweight0,m.dof_invweight0)
