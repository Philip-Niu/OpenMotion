"""Real MuJoCo dynamic-startup replay; never walking-performance evidence."""
import ast
import hashlib
import inspect
import json
from pathlib import Path
import runpy
import numpy as np
import pytest
from test_native_mujoco_evidence import fixture,V
from openmotion.bench.native_mujoco_evidence import NativeMujocoEvidence,validate_native_evidence
from openmotion.bench.trace_v2 import write_trace_v2
from openmotion.bench.trace_evaluator_v2 import evaluate_common_task_v3
from openmotion.bench.physical_preparation import SCHEMA

mj=pytest.importorskip('mujoco')


def physical(task='flat_tracking',*,push_origin=None,roll=0.,moving_initial=False,initial_height=None,prep_steps=30):
    tree=ast.parse(inspect.getsource(fixture))
    xml=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str) and '<mujoco>' in n.value)
    model=mj.MjModel.from_xml_string(xml);data=mj.MjData(model)
    nominal=data.qpos.copy()
    if initial_height is not None:data.qpos[2]=initial_height
    if roll:data.qpos[3:7]=[np.cos(roll/2),np.sin(roll/2),0,0]
    if moving_initial:data.qvel[[0,5]]=[.2,1.]
    rec=NativeMujocoEvidence(model,data,root_body=1,foot_geoms=[[1],[2]],terrain_geoms=[0],
        nominal_qpos=nominal,nominal_source=dict(kind='external_frozen_qpos',source_id='frozen-standing-fixture',source_sha256=hashlib.sha256(nominal.tobytes()).hexdigest()))
    prep=.01*prep_steps;mass=model.body_subtreemass[1]
    for tick in range(2000+prep_steps):
        if task=='push_recovery':
            data.xfrc_applied[:]=0
            origin=prep if push_origin is None else push_origin
            for start,sign in [(4,1),(8,-1),(12,1)]:
                if round((origin+start)*100)<=tick<round((origin+start+.12)*100):data.xfrc_applied[1,1]=mass*sign*.15/.12
        rec.step()
    z=rec.arrays();p=z['native_physical'];t=p[:,0];n=len(t);start=float(t[prep_steps])
    z.update(time_s=t,root=z['native_root'],quat_wxyz=z['native_quat'],qpos=p[:,1:1+model.nq],qvel=p[:,1+model.nq:1+model.nq+model.nv],contacts=z['native_support'],
        initial_qpos=p[0,1:1+model.nq],initial_qvel=p[0,1+model.nq:1+model.nq+model.nv],
        control_step=np.arange(n),action=np.zeros((n,1)),termination_flags=np.zeros((n,1),dtype=bool),
        task_start_time_s=np.asarray(start),task_window_schema=np.asarray(SCHEMA),command_event_schema=np.asarray('openmotion.command_events.ordered.v1'))
    event_t=np.array([start,start+5,start+9]) if task=='stop_go' else np.array([start])
    values=np.array([[V,0,0],[0,0,0],[V,0,0]]) if task=='stop_go' else np.array([[V,0,0]])
    for k,stage in enumerate(['requested','applied','consumed']):
        ix=np.searchsorted(event_t,t,side='right')-1;available=ix>=0
        samples=np.zeros((n,3));samples[available]=values[ix[available]]
        z.update({stage+'_event_time_s':event_t.copy(),stage+'_event_command':values.copy(),
            stage+'_event_sequence':np.arange(len(event_t))*3+k,stage+'_event_phase':np.full(len(event_t),'task'),
            stage+'_command':samples,stage+'_command_available':available,
            stage+'_command_unit':np.asarray('m/s,m/s,rad/s'),stage+'_command_frame':np.asarray('initial_heading')})
    z['applied_requested_index']=np.arange(len(event_t));z['consumed_applied_index']=np.arange(len(event_t))
    meta=dict(task_id=task,deployment_id='real-dynamic-prep-fixture-not-controller',episode_id='prep',
        control_dt_s=.01,physics_dt_s=.01,horizon_s=20.,
        initial_qpos_sha256=hashlib.sha256(z['initial_qpos'].tobytes()).hexdigest(),
        initial_qvel_sha256=hashlib.sha256(z['initial_qvel'].tobytes()).hexdigest())
    return z,meta


@pytest.mark.parametrize('task',['flat_tracking','stop_go','push_recovery'])
def test_real_dynamic_preparation_full_replay_and_task_clock(tmp_path,task):
    z,m=physical(task)
    assert not np.array_equal(z['qpos'][0],z['qpos'][30]),'startup actually evolves under physics'
    assert not z['requested_command_available'][:30].any()
    result=evaluate_common_task_v3(write_trace_v2(tmp_path/'actual.npz',z,m),task,V,1.)
    assert result['ok'] and result['task_evidence']['verified'],result
    assert result['elapsed_s']==pytest.approx(20.)
    assert result['physical_preparation']['preparation_duration_s']==pytest.approx(.3)
    assert result['task_evidence']['physics_steps']==2030
    if task=='push_recovery':
        pulses=result['task_evidence']['push_evidence']['pulses']
        assert [p['executed_steps'] for p in pulses]==[12,12,12]
        assert [p['impulse_over_mass_mps'] for p in pulses]==pytest.approx([.15,-.15,.15])


@pytest.mark.parametrize('bad',['offgrid','missing_schema','wrong_first_request','missing_task_request','unmasked_prep','moved_initial','discontinuous_prep','hidden_prep_flag','unexecuted_native_prep','missing_lineage','truncated_trace'])
def test_invalid_task_boundary_or_hidden_preparation_rejected(tmp_path,bad):
    z,m=physical()
    if bad=='offgrid':z['task_start_time_s']+=.003
    elif bad=='missing_schema':del z['task_window_schema']
    elif bad=='wrong_first_request':z['task_start_time_s']=z['time_s'][31]
    elif bad=='missing_task_request':
        z['requested_event_phase'][:]='preparation';z['requested_event_command'][:]=0;z['requested_command'][:]=0
    elif bad=='unmasked_prep':z['requested_command_available'][:30]=True
    elif bad=='moved_initial':
        z['initial_qpos']=z['qpos'][30].copy();m['initial_qpos_sha256']=hashlib.sha256(z['initial_qpos'].tobytes()).hexdigest()
    elif bad=='discontinuous_prep':z['native_before'][10,1]+=.01
    elif bad=='hidden_prep_flag':z['termination_flags'][5,0]=True
    elif bad=='unexecuted_native_prep':
        # Deleting native physics, while leaving the declared full physical
        # trace, cannot turn absent preparation into independently replayed work.
        for key in ['native_before','native_after','native_physical','native_root','native_quat','native_support']:
            z[key]=z[key][30:]
    elif bad=='missing_lineage':z['consumed_applied_index'][:]=-1
    else:
        for key in ['time_s','root','quat_wxyz','qpos','qvel','contacts','control_step','action','termination_flags']:
            z[key]=z[key][30:]
        for stage in ['requested','applied','consumed']:
            for suffix in ['_command','_command_available']:z[stage+suffix]=z[stage+suffix][30:]
    result=evaluate_common_task_v3(write_trace_v2(tmp_path/'bad.npz',z,m),'flat_tracking',V,1.)
    assert not result['ok'] or not result['task_evidence']['verified'],result
    assert result['task_success'] is None


def test_real_initial_fall_cannot_be_hidden_by_task_window(tmp_path):
    z,m=physical(roll=1.)
    result=evaluate_common_task_v3(write_trace_v2(tmp_path/'fallen.npz',z,m),'flat_tracking',V,1.)
    assert result['task_success'] is None and not result['task_evidence']['verified'],result


@pytest.mark.parametrize('origin',[0.,-.3,-3.9])
def test_real_push_uses_task_not_startup_clock(tmp_path,origin):
    z,m=physical('push_recovery',push_origin=origin)
    result=evaluate_common_task_v3(write_trace_v2(tmp_path/'wrongpush.npz',z,m),'push_recovery',V,1.)
    assert result['ok'] and not result['task_evidence']['verified'] and result['task_success'] is None,result


def test_stop_go_shifted_to_startup_clock_is_not_common_task(tmp_path):
    z,m=physical('stop_go')
    for stage in ['requested','applied','consumed']:
        z[stage+'_event_time_s'][1:]-=.3
        ix=np.searchsorted(z[stage+'_event_time_s'],z['time_s'],side='right')-1
        valid=ix>=0;z[stage+'_command'][valid]=z[stage+'_event_command'][ix[valid]]
    result=evaluate_common_task_v3(write_trace_v2(tmp_path/'wrongstop.npz',z,m),'stop_go',V,1.)
    assert not result['ok'] and result['task_success'] is None,result


def test_heading_is_physical_start_but_displacement_starts_at_task(tmp_path):
    z,m=physical(moving_initial=True)
    result=evaluate_common_task_v3(write_trace_v2(tmp_path/'moving.npz',z,m),'flat_tracking',V,1.)
    assert result['ok'] and result['task_evidence']['verified'],result
    q=z['quat_wxyz'][0];yaw=np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
    displacement=z['root'][-1,:2]-z['root'][30,:2]
    expected=displacement @ np.array([np.cos(yaw),np.sin(yaw)])
    assert result['metrics']['forward_heights']==pytest.approx(expected,abs=1e-12)
    assert result['physical_preparation']['heading_origin']=='physical_startup_root_quaternion'


def test_real_terrain_preparation_keeps_scene_and_full_replay(tmp_path):
    from test_native_terrain_evidence import terrain_fixture
    z=terrain_fixture('step_traversal');n=len(z['time_s']);start=float(z['time_s'][5])
    z.update(task_start_time_s=np.asarray(start),task_window_schema=np.asarray(SCHEMA),
        command_event_schema=np.asarray('openmotion.command_events.ordered.v1'),control_step=np.arange(n),
        action=np.zeros((n,1)),termination_flags=np.zeros((n,1),dtype=bool))
    for k,stage in enumerate(['requested','applied','consumed']):
        avail=z['time_s']>=start;commands=np.zeros((n,3));commands[avail,0]=V
        z.update({stage+'_event_time_s':np.array([start]),stage+'_event_command':np.array([[V,0,0]]),
            stage+'_event_sequence':np.array([k]),stage+'_event_phase':np.array(['task']),
            stage+'_command_available':avail,stage+'_command':commands,
            stage+'_command_unit':np.asarray('m/s,m/s,rad/s'),stage+'_command_frame':np.asarray('initial_heading')})
    z['applied_requested_index']=np.array([0]);z['consumed_applied_index']=np.array([0])
    meta=dict(task_id='step_traversal',deployment_id='terrain-physical-fixture',episode_id='short',control_dt_s=.01,physics_dt_s=.01,horizon_s=20.,
        initial_qpos_sha256=hashlib.sha256(z['initial_qpos'].tobytes()).hexdigest(),initial_qvel_sha256=hashlib.sha256(z['initial_qvel'].tobytes()).hexdigest())
    result=evaluate_common_task_v3(write_trace_v2(tmp_path/'terrain.npz',z,meta),'step_traversal',V,1.)
    assert result['ok'] and result['task_evidence']['verified'],result
    assert result['task_evidence']['terrain_evidence']['geometry_verified']
    assert not result['metrics']['horizon_completed'] and result['task_success'] is False


def test_no_optional_fields_preserves_legacy_result_bytes(tmp_path):
    baseline=Path(__file__).parents[2]/'quality/physical_preparation_contract_20261202/baseline/trace_evaluator_v2.py'
    if not baseline.exists():pytest.skip('Optional source-change baseline absent')
    old=runpy.run_path(str(baseline))['evaluate_common_task_v3']
    z,m=fixture(steps=30)
    path=write_trace_v2(tmp_path/'legacy.npz',z,m)
    before=old(path,'flat_tracking',V,1.)
    after=evaluate_common_task_v3(path,'flat_tracking',V,1.)
    assert before['task_evidence']['verified']
    assert json.dumps(before,sort_keys=True)==json.dumps(after,sort_keys=True)


def test_actual_low_initial_height_is_not_hidden_by_later_task_start(tmp_path):
    z,m=physical(initial_height=.4)
    result=evaluate_common_task_v3(write_trace_v2(tmp_path/'heightfall.npz',z,m),'flat_tracking',V,1.)
    assert result['task_success'] is None and not result['task_evidence']['verified'],result
    assert 'height_fall_during_physical_preparation' in str(result['missing_evidence'])


def test_explicit_zero_preparation_and_actual_delivery_delay(tmp_path):
    z,m=physical(prep_steps=0)
    result=evaluate_common_task_v3(write_trace_v2(tmp_path/'zero.npz',z,m),'flat_tracking',V,1.)
    assert result['ok'] and result['task_evidence']['verified'],result
    assert result['physical_preparation']['preparation_duration_s']==0
    assert result['elapsed_s']==pytest.approx(20.)


def test_task_delivery_delay_excludes_real_preparation():
    from openmotion.bench.command_events import validate_ordered_command_events
    from openmotion.bench.champion_contract_v2 import scoring_contract
    z,_=physical()
    z['consumed_event_time_s']+=.005
    t=z['time_s'];valid=t>=z['consumed_event_time_s'][0]
    z['consumed_command_available']=valid
    z['consumed_command'][:]=0;z['consumed_command'][valid]=z['consumed_event_command'][0]
    _,details=validate_ordered_command_events(z,t,scoring_contract())
    consumed=details['stages']['consumed']
    assert consumed['first_task_event_delay_s']==pytest.approx(.005)
    assert consumed['first_task_event_since_physical_start_s']==pytest.approx(.305)


def test_actual_native_grid_roundoff_at_stop_go_boundaries(tmp_path):
    z,m=physical('stop_go')
    for stage in ['requested','applied','consumed']:
        z[stage+'_event_time_s']=z['time_s'][[30,530,930]]
        ix=np.searchsorted(z[stage+'_event_time_s'],z['time_s'],side='right')-1
        valid=ix>=0;z[stage+'_command'][:]=0
        z[stage+'_command'][valid]=z[stage+'_event_command'][ix[valid]]
    result=evaluate_common_task_v3(write_trace_v2(tmp_path/'actualgrid.npz',z,m),'stop_go',V,1.)
    assert result['ok'] and result['task_evidence']['verified'],result
