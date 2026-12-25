"""Physical typed-action execution and relocated contribution roundtrips."""
import json
from pathlib import Path
import shutil
import sys
import subprocess
import os

import numpy as np
import pytest
import yaml

from openmotion import plugins, runtime, tasks
from openmotion.bodies import build_body_runtime, validate_body_descriptor, BodyDescriptorError
from openmotion.bundles import check_bundle, export_bundle, run_bundle
from openmotion.bench.compare import load_experiment, CompareError, compare_experiments
from openmotion.experiments_v2 import run_experiment_v2
from openmotion.runtime import JointAction, JointCommand, register_controller

mujoco = pytest.importorskip('mujoco')
ROOT = Path(__file__).resolve().parents[1]
XML = (ROOT/'examples/general/contributor_roundtrip/body.xml').read_text()

@pytest.fixture(autouse=True)
def restore_registry():
    controllers = dict(runtime._CONTROLLERS)
    registry = tasks.snapshot_tasks()
    cache = dict(plugins._PLUGIN_CACHE)
    modules = set(sys.modules)
    yield
    runtime._CONTROLLERS.clear(); runtime._CONTROLLERS.update(controllers)
    tasks.restore_tasks(registry)
    plugins._PLUGIN_CACHE.clear(); plugins._PLUGIN_CACHE.update(cache)
    for key in set(sys.modules)-modules:
        if key.startswith('openmotion_external_'): sys.modules.pop(key, None)


def fixture(tmp_path, mode='torque', gear=2., limited=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    actuator = (f'<motor name="hinge_motor" joint="hinge" gear="{gear}"'+
                (' ctrllimited="true" ctrlrange="-.1 .1"' if limited else '')+'/>' if mode=='torque' else
                '<velocity name="hinge_motor" joint="hinge" kv=".03"'+
                (' ctrllimited="true" ctrlrange="-.1 .1"' if limited else '')+'/>')
    xml = XML.replace('<option', '<compiler angle="radian"/><option', 1).replace('<motor name="hinge_motor" joint="hinge" gear="1"/>',actuator)
    (tmp_path/'body.xml').write_text(xml)
    data = {'schema':'openmotion-body-v2','id':'typed_hinge','model':{'path':'body.xml'},
            'units':{'length':'m','angle':'rad','angular_velocity':'rad/s','time':'s'},
            'action':{'type':'joint-'+mode,'transmission':'direct-motor' if mode=='torque' else 'velocity-servo',
                      'unit':'N.m' if mode=='torque' else 'rad/s','base':'floating','joints':['hinge']},
            'reset':{'keyframe':'home'}}
    (tmp_path/'body.yaml').write_text(yaml.safe_dump(data))
    return data

@pytest.mark.parametrize('gear',[2.,-2.])
@pytest.mark.parametrize('limited',[False,True])
def test_direct_joint_torque_has_correct_gear_limits_and_no_pd(tmp_path,gear,limited):
    data=fixture(tmp_path,gear=gear,limited=limited)
    robot=build_body_runtime(data,base_dir=tmp_path,dt=.006,settle_time=0).session
    robot.reset(reset_mode='native_keyframe')
    requested=.8
    robot.step(JointAction('torque',np.array([requested]),robot.joint_names))
    expected=np.clip(requested/gear,-.1,.1) if limited else requested/gear
    assert robot.env.data.ctrl[0]==pytest.approx(expected)
    assert robot.env.data.qfrc_actuator[robot.env.joint_dof_adr()[0]]==pytest.approx(expected*gear)
    assert robot.env.data.qvel[robot.env.joint_dof_adr()[0]]>0
    assert robot.physical_elapsed_s==pytest.approx(.006)
    # At a displaced joint, zero torque must not pull toward home through PD.
    robot.reset(reset_mode='native_keyframe')
    robot.env.data.qpos[robot.env.joint_qpos_adr()[0]]=.3
    mujoco.mj_forward(robot.env.model,robot.env.data)
    robot.step(JointAction('torque',np.zeros(1),robot.joint_names))
    assert np.array_equal(robot.env.data.ctrl,np.zeros(1))
    assert robot.env.data.qfrc_actuator[robot.env.joint_dof_adr()[0]]==0
    assert robot.env.data.qpos[robot.env.joint_qpos_adr()[0]]==pytest.approx(.3,abs=1e-12)

@pytest.mark.parametrize('target',[.4,-.4])
@pytest.mark.parametrize('limited',[False,True])
def test_velocity_servo_is_a_velocity_target(tmp_path,target,limited):
    data=fixture(tmp_path,'velocity',limited=limited)
    robot=build_body_runtime(data,base_dir=tmp_path,dt=.006,settle_time=0).session
    robot.reset(reset_mode='native_keyframe')
    robot.env.data.qpos[robot.env.joint_qpos_adr()[0]]=.2
    mujoco.mj_forward(robot.env.model,robot.env.data)
    for _ in range(20):robot.step(JointAction('velocity',np.array([target]),robot.joint_names))
    expected=np.clip(target,-.1,.1) if limited else target
    assert robot.env.data.ctrl[0]==pytest.approx(expected)
    assert np.sign(robot.env.data.qvel[robot.env.joint_dof_adr()[0]])==np.sign(target)
    assert robot.env.actuator_contract=='velocity'

@pytest.mark.parametrize('mode',['torque','velocity'])
def test_mode_joint_shape_finiteness_refuse_before_physics(tmp_path,mode):
    robot=build_body_runtime(fixture(tmp_path,mode),base_dir=tmp_path,settle_time=0).session
    robot.reset(reset_mode='native_keyframe');t=robot.env.data.time
    for command in [JointCommand(np.zeros(1),robot.joint_names),
                    JointAction(mode,np.array([np.nan]),robot.joint_names),
                    JointAction(mode,np.zeros(2),robot.joint_names),
                    JointAction(mode,np.zeros(1),('wrong',))]:
        with pytest.raises(ValueError):robot.step(command)
        assert robot.env.data.time==t

@pytest.mark.parametrize('mutate',[
    lambda d:d['action'].update(unit='rad'),
    lambda d:d['action'].update(transmission='position-servo'),
    lambda d:d['action'].update(gains={'kp':[1],'kd':[0]}),
    lambda d:d.update(schema='openmotion-body-v1'),
])
def test_descriptor_rejects_unsupported_semantics(tmp_path,mutate):
    d=fixture(tmp_path);mutate(d)
    with pytest.raises(BodyDescriptorError):validate_body_descriptor(d,base_dir=tmp_path)


def plugin(mode):
    return f'''import numpy as np
from openmotion.runtime import JointAction, register_controller
from openmotion.tasks import TaskSpec, TaskEvaluation, register_task
class PhysicalController:
    action_mode={mode!r}
    def reset(self,robot):self.robot=robot
    def act(self,obs):return JointAction(self.action_mode,np.array([.2]),self.robot.joint_names)
class PhysicalTask:
    def reset(self,robot,obs):self.initial=float(obs['joint_pos'][0])
    def commands(self,obs,step):return None
    def monitor(self,obs,step):return None
    def finalize(self,robot,obs,**kw):
        delta=float(obs['joint_pos'][0])-self.initial
        return TaskEvaluation(delta>0,{{'joint_delta_rad':delta}},'physical motion')
register_controller('typed_controller',PhysicalController,description='Physical typed fixture',action_mode={mode!r})
register_task(TaskSpec('typed_task',PhysicalTask,'Physical typed fixture'))
'''


def config():
    return {'schema_version':2,'name':'typed','plugins':['plugin.py'],
            'robots':[{'id':'typed_hinge','body':'body.yaml'}],
            'controllers':[{'id':'typed_controller'}],'tasks':[{'id':'typed_task'}],
            'simulation':{'dt':.006,'settle_time':0},
            'evaluation':{'duration_s':.12,'seeds':[0,1],'stop_on_fall':False,'joint_noise_std':0}}

@pytest.mark.parametrize('mode',['torque','velocity'])
def test_run_export_relocate_without_original_inputs_replays_exact(tmp_path,mode):
    inputs=tmp_path/'original';fixture(inputs,mode)
    (inputs/'plugin.py').write_text(plugin(mode))
    source=tmp_path/'source';run_experiment_v2(config(),source,root=inputs)
    original=load_experiment(source)
    assert all(r['status']=='completed' for r in original['rows'])
    bundle=tmp_path/'bundle';export_bundle(source,bundle)
    relocated=tmp_path/'independent/relocated';relocated.parent.mkdir()
    shutil.copytree(bundle,relocated)
    inputs.rename(tmp_path/'unavailable_original');bundle.rename(tmp_path/'unavailable_bundle')
    assert not inputs.exists() and not bundle.exists()
    assert check_bundle(relocated)['ready_for_preflight']
    replay=tmp_path/'replay'
    result=subprocess.run([sys.executable,'-m','openmotion','bundle-run',str(relocated),'--output',str(replay)],cwd=tmp_path,env={**os.environ,'PYTHONPATH':str(ROOT)},capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    rerun=load_experiment(replay)
    assert compare_experiments([source,replay],baseline=source)['compatible']
    for a,b in zip(original['rows'],rerun['rows']):
        assert a['action_semantics']==b['action_semantics']
        with np.load(source/a['trace']) as left,np.load(replay/b['trace']) as right:
            assert set(left.files)==set(right.files)
            assert 'action_offset_rad' not in left
            assert left['action_mode'].item()==mode
            assert left['action_unit'].item()==('N.m' if mode=='torque' else 'rad/s')
            for name in left.files:assert np.array_equal(left[name],right[name]),name

@pytest.mark.parametrize('bad',['mode','period','joints','mutating_validator'])
def test_pair_preflight_precedes_settling_output_and_physics(tmp_path,monkeypatch,bad):
    fixture(tmp_path,'torque');(tmp_path/'plugin.py').write_text(plugin('torque'))
    text=(tmp_path/'plugin.py').read_text()
    if bad=='mode':text=text.replace("action_mode='torque'","action_mode='velocity'")
    if bad=='period':text=text.replace('    def reset(', '    control_dt=.01\n    def reset(')
    if bad=='joints':text=text.replace('    def reset(', "    required_joint_names=('absent',)\n    def reset(")
    if bad=='mutating_validator':text=text.replace('    def reset(', '    def validate_compatibility(self,robot):robot.env.data.qpos[0]+=1\n    def reset(')
    (tmp_path/'plugin.py').write_text(text)
    calls=[];original=mujoco.mj_step
    def spy(*a,**k):calls.append(1);return original(*a,**k)
    monkeypatch.setattr(mujoco,'mj_step',spy)
    c=config();c['simulation']['settle_time']=.3
    with pytest.raises(ValueError):run_experiment_v2(c,tmp_path/'must_not_exist',root=tmp_path)
    assert calls==[]
    assert not (tmp_path/'must_not_exist').exists()

@pytest.mark.parametrize('field',['unit','mode','schema','ctrl_shape','saturation_type','row_contract'])
def test_typed_trace_and_row_contract_tampering_is_rejected(tmp_path,field):
    import hashlib
    inputs=tmp_path/'input';fixture(inputs)
    (inputs/'plugin.py').write_text(plugin('torque'))
    run=tmp_path/'run';run_experiment_v2(config(),run,root=inputs)
    rows=[json.loads(line) for line in (run/'runs.jsonl').read_text().splitlines()]
    if field=='row_contract':
        rows[0]['action_contract']['action_unit']='rad'
    else:
        path=run/rows[0]['trace']
        with np.load(path) as trace:arrays={k:trace[k] for k in trace.files}
        if field=='unit':arrays['action_unit']=np.asarray('rad')
        if field=='mode':arrays['action_mode']=np.asarray('velocity')
        if field=='schema':arrays['action_trace_schema']=np.asarray('unsupported-v999')
        if field=='ctrl_shape':arrays['actuator_ctrl']=np.zeros((20,2))
        if field=='saturation_type':arrays['control_saturated']=arrays['control_saturated'].astype(float)
        np.savez_compressed(path,**arrays)
        rows[0]['trace_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    (run/'runs.jsonl').write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
    with pytest.raises(CompareError):load_experiment(run)


def test_typed_runtime_mode_error_is_retained_with_empty_trace(tmp_path):
    inputs=tmp_path/'input';fixture(inputs)
    text=plugin('torque').replace('from openmotion.runtime import JointAction,','from openmotion.runtime import JointAction, JointCommand,')
    text=text.replace("return JointAction(self.action_mode,np.array([.2]),self.robot.joint_names)",
                      "return JointCommand(np.array([.2]),self.robot.joint_names)")
    (inputs/'plugin.py').write_text(text)
    run=tmp_path/'run';run_experiment_v2(config(),run,root=inputs)
    experiment=load_experiment(run)
    for row in experiment['rows']:
        assert row['status']=='error' and row['error_stage']=='runtime'
        assert row['steps']==0
        with np.load(run/row['trace']) as trace:
            assert trace['action_values'].size==0
            assert trace['action_mode'].item()=='torque'


def test_action_mode_is_fixed_for_the_session(tmp_path):
    robot=build_body_runtime(fixture(tmp_path),base_dir=tmp_path,settle_time=0).session
    with pytest.raises(AttributeError):robot.action_mode='velocity'
    with pytest.raises(AttributeError):robot.env.action_mode='velocity'


@pytest.mark.parametrize('mode', ['torque', 'velocity'])
@pytest.mark.parametrize('mechanism', ['gravity_compensation', 'disabled_actuation', 'disabled_group'])
def test_typed_force_contract_rejects_unrepresented_force_paths_before_physics(
        tmp_path, monkeypatch, mode, mechanism):
    fixture(tmp_path, mode)
    xml = (tmp_path/'body.xml').read_text()
    if mechanism == 'gravity_compensation':
        xml = (xml.replace('gravity="0 0 0"', 'gravity="0 0 -9.81"')
               .replace('name="left_foot"', 'name="left_foot" gravcomp="1"')
               .replace('name="hinge" type=', 'name="hinge" actuatorgravcomp="true" type='))
    model = mujoco.MjModel.from_xml_string(xml)
    if mechanism == 'disabled_actuation':
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
    if mechanism == 'disabled_group':
        model.opt.disableactuator = 1 << int(model.actuator_group[0])
    data = mujoco.MjData(model)
    data.qpos[-1] = .4
    data.ctrl[:] = 0 if mechanism == 'gravity_compensation' else .8
    mujoco.mj_forward(model, data)
    # Native evidence: these mechanisms break the previous assumption that a
    # force difference from the static actuator form can only be force clipping.
    if mechanism == 'gravity_compensation':
        assert data.actuator_force[0] == 0
        assert abs(data.qfrc_actuator[-1]) > .01
    else:
        assert data.ctrl[0] == .8
        assert data.actuator_force[0] == 0
    calls = []
    monkeypatch.setattr(mujoco, 'mj_step', lambda *a, **k: calls.append(1))
    error = 'gravity compensation' if mechanism == 'gravity_compensation' else 'enabled actuators'
    with pytest.raises(ValueError, match=error):
        runtime.RobotSession('fixture.xml', model=model, action_mode=mode, settle_time=.3)
    assert calls == []
    # This guard is deliberately scoped to typed commands; legacy accepts the
    # same compiled model and retains its existing interpretation.
    if mode == 'torque':
        runtime.RobotSession('fixture.xml', model=model, action_mode='position-offset', settle_time=0)

@pytest.mark.parametrize('kind',['wrong_servo','velocity_gear','activation','mixed'])
def test_compiled_actuator_incompatibilities_are_rejected(tmp_path,kind):
    mode='velocity' if kind=='velocity_gear' else 'torque'
    data=fixture(tmp_path,mode)
    path=tmp_path/'body.xml';xml=path.read_text()
    if kind=='wrong_servo':xml=xml.replace('<motor name="hinge_motor" joint="hinge" gear="2.0"/>','<position name="hinge_motor" joint="hinge" kp="10"/>')
    if kind=='velocity_gear':xml=xml.replace('kv=".03"','kv=".03" gear="2"')
    if kind=='activation':xml=xml.replace('<motor name="hinge_motor" joint="hinge" gear="2.0"/>','<general name="hinge_motor" joint="hinge" dyntype="filter" dynprm=".01" gainprm="1" biastype="none"/>')
    if kind=='mixed':xml=xml.replace('</actuator>','<velocity name="second" joint="hinge" kv=".03"/></actuator>')
    path.write_text(xml)
    with pytest.raises(ValueError):build_body_runtime(data,base_dir=tmp_path,settle_time=0)

@pytest.mark.parametrize('mode',['torque','velocity'])
@pytest.mark.parametrize('limited',[False,True])
def test_actuator_force_limits_are_distinct_from_control_limits(tmp_path,mode,limited):
    data=fixture(tmp_path,mode,limited=limited)
    path=tmp_path/'body.xml';xml=path.read_text()
    # A native actuator force cap, deliberately below the generated force.
    cap=.05 if mode=='torque' else .001
    xml=xml.replace('joint="hinge"',f'joint="hinge" forcelimited="true" forcerange="-{cap} {cap}"',1)
    path.write_text(xml)
    robot=build_body_runtime(data,base_dir=tmp_path,dt=.006,settle_time=0).session
    robot.reset(reset_mode='native_keyframe')
    target=.8 if mode=='torque' else .4
    robot.step(JointAction(mode,np.array([target]),robot.joint_names))
    last=robot.last_action
    gear=robot.env.model.actuator_gear[0,0]
    assert abs(robot.env.data.actuator_force[0])==pytest.approx(cap)
    assert abs(last['joint_force'][0])==pytest.approx(abs(gear)*cap)
    assert abs(last['unclamped_joint_force'][0])>abs(last['joint_force'][0])
    assert bool(last['force_saturated'][0])
    assert bool(last['control_saturated'][0])==limited
    expected=np.clip(target/gear,-.1,.1)*gear if mode=='torque' and limited else (
        .1 if mode=='velocity' and limited else target)
    assert last['control_target_after_limits'][0]==pytest.approx(expected)
    if mode=='torque':
        assert last['control_target_after_limits'][0]!=pytest.approx(last['joint_force'][0])
