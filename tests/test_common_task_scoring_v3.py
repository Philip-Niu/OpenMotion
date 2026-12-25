"""Analytic physical trajectories and asynchronous command-lineage boundary cases."""
import hashlib
import math
import numpy as np
import pytest
from openmotion.bench.trace_v2 import write_trace_v2
from openmotion.bench.trace_evaluator_v2 import evaluate_task_v2, evaluate_common_task_v3
from openmotion.bench.champion_contract_v2 import scoring_contract, common_task_success


V = .12 * math.sqrt(9.81)

def trace(tmp_path, task='flat_tracking', dt=.1, speed=V, filtered=False):
    # Analytic motion, not evaluator-derived expected metrics. Include true
    # schedule discontinuities so changing logging cadence cannot hide them.
    t=np.unique(np.r_[np.arange(0,20,dt),5.,9.,20.])
    req_t=np.array([0.,5.,9.]) if task=='stop_go' else np.array([0.])
    req=np.array([[V,0,0],[0,0,0],[V,0,0]]) if task=='stop_go' else np.array([[V,0,0]])
    x=speed*(np.minimum(t,5)+np.maximum(t-9,0)) if task=='stop_go' else speed*t
    root=np.c_[x,np.zeros(len(t)),np.ones(len(t))]
    qpos=np.c_[root,np.tile([1.,0,0,0],(len(t),1))]
    applied_t=np.array([0.,5.04,9.04]) if task=='stop_go' else req_t.copy()
    consumed_t=np.arange(0,20.001,.2) if filtered else applied_t.copy()
    input_index=np.searchsorted(applied_t,consumed_t,side='right')-1
    consumed=req[input_index].copy()
    if filtered:
        previous=np.zeros(3)
        for i in range(len(consumed)):
            previous=.8*previous+.2*consumed[i];consumed[i]=previous
    arrays={'time_s':t,'control_step':np.arange(len(t)), 'root':root,'quat_wxyz':qpos[:,3:],
        'qpos':qpos,'qvel':np.zeros((len(t),6)),
        'requested_command':req[np.searchsorted(req_t,t,side='right')-1],
        'applied_command':req[np.searchsorted(applied_t,t,side='right')-1],
        'consumed_command':consumed[np.searchsorted(consumed_t,t,side='right')-1],
        'action':np.zeros((len(t),1)),'contacts':np.zeros((len(t),2),dtype=bool),
        'termination_flags':np.zeros((len(t),1),dtype=bool),'initial_qpos':qpos[0],
        'initial_qvel':np.zeros(6),'requested_event_time_s':req_t,'requested_event_command':req,
        'applied_event_time_s':applied_t,'applied_event_command':req.copy(),
        'applied_requested_index':np.arange(len(req_t)),
        'consumed_event_time_s':consumed_t,'consumed_event_command':consumed,
        'consumed_applied_index':input_index}
    metadata={'task_id':task,'deployment_id':'analytic-trajectory','episode_id':'boundary',
        'control_dt_s':dt,'physics_dt_s':.001,'horizon_s':20.,
        'initial_qpos_sha256':hashlib.sha256(qpos[0].tobytes()).hexdigest(),
        'initial_qvel_sha256':hashlib.sha256(np.zeros(6).tobytes()).hexdigest()}
    for stage in ['requested','applied','consumed']:
        metadata[stage+'_command_unit']='m/s,m/s,rad/s'
        metadata[stage+'_command_frame']='initial_heading'
    return arrays,metadata


def score(tmp_path,arrays,metadata):
    p=write_trace_v2(tmp_path/'trace.npz',arrays,metadata)
    return evaluate_common_task_v3(p,metadata['task_id'],V,1.)


def test_point_four_relative_error_is_historical_pass_but_frozen_common_failure(tmp_path):
    a,m=trace(tmp_path,speed=.6*V)
    p=write_trace_v2(tmp_path/'trace.npz',a,m)
    old=evaluate_task_v2(p,'flat_tracking',2.,V,1.)
    new=evaluate_common_task_v3(p,'flat_tracking',V,1.)
    assert old['schema']=='openmotion.trace_task_eval.v1' and old['task_success']
    assert new['schema']=='openmotion.common_task_score.v3' and new['task_success'] is None
    assert new['measurement_gates_pass'] is False
    assert new['metrics']['tracking_rmse_mps']==pytest.approx(.4*V)
    assert 'speed_error' in new['failure_gates']
    assert len(new['contract_sha256'])==64


@pytest.mark.parametrize('relative_error,passes',[(.349999,True),(.35,True),(.350001,False),(.449999,False)])
def test_physical_tracking_boundary_uses_frozen_point_three_five(tmp_path,relative_error,passes):
    a,m=trace(tmp_path,speed=V*(1-relative_error))
    r=score(tmp_path,a,m)
    assert r['ok'] and r['measurement_gates_pass'] is passes
    assert r['task_success'] is None and r['task_evidence']['verified'] is False


@pytest.mark.parametrize('dt',[.1,.04,.007])
def test_stop_go_scores_requested_physics_at_different_logging_and_filter_rates(tmp_path,dt):
    a,m=trace(tmp_path,'stop_go',dt=dt,filtered=True)
    r=score(tmp_path,a,m)
    assert r['ok'] and r['measurement_gates_pass']
    assert r['task_success'] is None
    # Independent piecewise motion: sixteen commanded seconds, no stop motion, eleven-second restart.
    assert r['metrics']['forward_heights']==pytest.approx(16*V)
    assert r['metrics']['tracking_rmse_mps']==pytest.approx(0,abs=1e-12)
    assert r['metrics']['stop_window_mean_speed_mps']==pytest.approx(0,abs=1e-12)
    assert r['metrics']['restart_displacement_m']==pytest.approx(11*V)
    assert not np.array_equal(a['requested_command'],a['consumed_command'])
    assert r['tracking_target']=='physical_requested_command_events'


@pytest.mark.parametrize('bad',['future_input','unit','frame','scaled_application','reversed_clock','missing_events','sampled_consumed','unconsumed_transition'])
def test_illegal_command_evidence_is_not_scored_as_physical_failure(tmp_path,bad):
    a,m=trace(tmp_path,'stop_go',filtered=True)
    if bad=='future_input':a['consumed_applied_index'][1]=2
    if bad=='unit':m['consumed_command_unit']='normalized'
    if bad=='frame':m['applied_command_frame']='body'
    if bad=='scaled_application':a['applied_event_command']=a['applied_event_command']/2.4
    if bad=='reversed_clock':a['consumed_event_time_s'][2]=.1
    if bad=='missing_events':del a['consumed_applied_index']
    if bad=='sampled_consumed':a['consumed_command'][1,0]+=1
    if bad=='unconsumed_transition':
        a['consumed_applied_index'][:]=0
        a['consumed_event_command'][:]=[V,0,0]
        a['consumed_command'][:]=[V,0,0]
    r=score(tmp_path,a,m)
    assert not r['ok'] and r['task_success'] is None
    assert r['problems']
    if bad=='unconsumed_transition':assert 'unconsumed' in r['problems'][0]


def test_time_weighting_is_invariant_to_oversampling_a_bad_second(tmp_path):
    a,m=trace(tmp_path)
    for times in (np.arange(0,20.001,.5),np.r_[np.arange(0,1,.005),np.arange(1,20.001,1)]):
        # One stationary second followed by nineteen seconds at the request.
        # The integral of squared error is exactly V^2*1 s over 20 s.
        n=len(times);x=V*np.maximum(times-1,0)
        root=np.c_[x,np.zeros(n),np.ones(n)]
        a.update(time_s=times,control_step=np.arange(n),root=root,
                 quat_wxyz=np.tile([1.,0,0,0],(n,1)),qpos=np.c_[root,np.tile([1.,0,0,0],(n,1))],
                 qvel=np.zeros((n,6)),action=np.zeros((n,1)),contacts=np.zeros((n,2),dtype=bool),
                 termination_flags=np.zeros((n,1),dtype=bool))
        for stage in ['requested','applied','consumed']:a[stage+'_command']=np.tile([V,0,0],(n,1))
        r=score(tmp_path,a,m)
        assert r['ok'] and r['measurement_gates_pass']
        assert r['task_success'] is None
        assert r['metrics']['tracking_rmse_mps']==pytest.approx(V/math.sqrt(20),abs=1e-12)


def test_filtered_setpoint_cannot_replace_requested_scoring_target(tmp_path):
    a,m=trace(tmp_path,speed=.6*V,filtered=True)
    a['consumed_event_command'][:]=[.6*V,0,0]
    a['consumed_command'][:]=[.6*V,0,0]
    r=score(tmp_path,a,m)
    assert r['ok'] and not r['measurement_gates_pass']
    assert r['task_success'] is None
    assert r['metrics']['tracking_rmse_mps']==pytest.approx(.4*V)


def test_shared_source_covers_all_six_tasks_and_rejects_unknown_identity():
    contract=scoring_contract()
    assert set(contract['tasks'])=={'flat_tracking','slope_traversal','step_traversal','rough_traversal','stop_go','push_recovery'}
    assert len(contract['candidate_matrix']['body_ids'])==10
    with pytest.raises(ValueError):scoring_contract('figure1_final_v2')
    # Independent metric boundary for the same 40% physical tracking error.
    metrics=dict(height_m=1.,forward_heights=3.6,max_tilt_rad=0.,max_lateral_H=0.,
        horizon_completed=True,command_delivery_verified=True,mean_forward_speed_mps=.6*V,
        tracking_rmse_mps=.4*V)
    assert common_task_success('flat_tracking',metrics,V)[0] is False


def test_common_identity_cannot_silently_lower_the_physical_command(tmp_path):
    a,m=trace(tmp_path)
    p=write_trace_v2(tmp_path/'trace.npz',a,m)
    r=evaluate_common_task_v3(p,'flat_tracking',.3,1.)
    assert not r['ok'] and r['task_success'] is None
    assert 'normalization' in r['problems'][0]


@pytest.mark.parametrize('task', ['flat_tracking','slope_traversal','step_traversal',
                                  'rough_traversal','stop_go','push_recovery'])
def test_metrics_do_not_qualify_a_task_without_native_validator(tmp_path, task):
    arrays,metadata=trace(tmp_path,task=task)
    metadata.update(scene_kind='flat',ramp_degrees=0.,native_evidence_verified=True,
                    scene_verified=True,disturbance_verified=True)
    result=score(tmp_path,arrays,metadata)
    assert result['ok'] and result['measurement_gates_pass']
    assert result['task_success'] is None
    assert result['task_evidence']=={'validator_id':None,'verified':False,
                                     'status':'native_task_validator_not_implemented'}
    assert 'native_execution_record' in result['missing_evidence']
    assert 'compiled_scene_geometry_and_path' in result['missing_evidence']
    assert 'native_contact_measurement_provenance' in result['missing_evidence']
    assert 'recorded_walking_support' in result['missing_evidence']


@pytest.mark.parametrize('wrench', ['missing','zero'])
def test_unapplied_push_has_only_measurement_result(tmp_path,wrench):
    arrays,metadata=trace(tmp_path,task='push_recovery')
    if wrench=='zero':arrays['external_wrench']=np.zeros((len(arrays['time_s']),6))
    result=score(tmp_path,arrays,metadata)
    assert result['ok'] and result['measurement_gates_pass']
    assert result['task_success'] is None
    assert 'actual_applied_wrench_events' in result['missing_evidence']


def test_nonzero_contact_bits_and_claimed_validation_do_not_bypass_native_evidence(tmp_path):
    arrays,metadata=trace(tmp_path)
    arrays['contacts'][:]=True
    metadata.update(native_evidence_verified=True,scene_verified=True,contacts_verified=True)
    result=score(tmp_path,arrays,metadata)
    assert result['measurement_gates_pass'] and result['task_success'] is None
    assert 'recorded_walking_support' not in result['missing_evidence']
    assert 'native_contact_measurement_provenance' in result['missing_evidence']


def test_v3_source_edits_do_not_change_legacy_goals_or_rmse(tmp_path):
    import importlib,json
    from pathlib import Path
    from unittest.mock import patch
    import openmotion.bench.champion_contract_v2 as champion
    path=Path(champion.__file__).resolve().parents[1]/'catalog/common_task_contract_v3.json'
    changed=json.loads(path.read_bytes());changed['tasks']['flat_tracking']['goal_H']=3.
    changed['historical_evaluators']['openmotion.trace_task_eval.v1']['flat_relative_rmse']=.35
    changed_bytes=json.dumps(changed).encode();original=Path.read_bytes
    metrics=dict(height_m=1.,forward_heights=2.1,max_tilt_rad=0.,max_lateral_H=0.,
                 horizon_completed=True,command_delivery_verified=True,
                 mean_forward_speed_mps=V,tracking_rmse_mps=0.)
    gates=dict(max_tilt_rad=.8,max_lateral_H=1.,flat_min_speed_fraction=.5,flat_relative_rmse=.45)
    arrays,metadata=trace(tmp_path,speed=.6*V);trace_path=write_trace_v2(tmp_path/'legacy.npz',arrays,metadata)
    try:
        with patch.object(Path,'read_bytes',lambda self:changed_bytes if self.resolve()==path else original(self)):
            importlib.reload(champion)
            assert champion.PROGRESS_GOALS_H==dict(flat_tracking=2.,slope_traversal=5.,
                step_traversal=3.3,rough_traversal=4.7,stop_go=2.,push_recovery=2.)
            assert champion.task_success('flat_tracking',metrics,gates,V)==(True,[])
            assert champion.common_task_success('flat_tracking',metrics,V)==(False,['goal_progress'])
            old=evaluate_task_v2(trace_path,'flat_tracking',2.,V,1.)
            assert old['schema']=='openmotion.trace_task_eval.v1' and old['task_success']
    finally:
        importlib.reload(champion)


def test_legacy_scoring_does_not_need_v3_file(tmp_path):
    import importlib
    from pathlib import Path
    from unittest.mock import patch
    import openmotion.bench.champion_contract_v2 as champion
    path=Path(champion.__file__).resolve().parents[1]/'catalog/common_task_contract_v3.json'
    original=Path.read_bytes
    def missing(self):
        if self.resolve()==path:raise FileNotFoundError('v3 intentionally unavailable')
        return original(self)
    arrays,metadata=trace(tmp_path,speed=.6*V);trace_path=write_trace_v2(tmp_path/'legacy.npz',arrays,metadata)
    try:
        with patch.object(Path,'read_bytes',missing):
            importlib.reload(champion)
            assert champion.PROGRESS_GOALS_H['flat_tracking']==2.
            assert evaluate_task_v2(trace_path,'flat_tracking',2.,V,1.)['task_success']
    finally:
        importlib.reload(champion)
