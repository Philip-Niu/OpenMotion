import json
import math
import numpy as np
import pytest
from openmotion.bench.command_response_metrics import SPEEDS, validate_protocol, schedule, evaluate_trace


def protocol():
    return dict(schema='openmotion.command_response.v2',gravity_m_s2=9.81,segment_end_tau=list(range(15,241,15)),forward_command_sqrt_gH=SPEEDS.copy(),conditions=['tracking','zero_command'],deployments=['pg_unitree_g1','pg_booster_t1','microduck_velocity_v1'],study_role='development',seeds=list(range(6201,6206)),development_seeds=list(range(6201,6206)),heldout_seed_reservation=list(range(62001,62021)),settling_bin_tau=1,settling_tolerance_sqrt_gH=.02,settling_hold_bins=3,steady_fraction=1/3)


def fixture_trace(edges,velocity=None):
    n=len(edges)-1
    v=np.zeros((n,3)) if velocity is None else np.asarray(velocity,dtype=float)
    return dict(start_s=np.asarray(edges[:-1],dtype=float),end_s=np.asarray(edges[1:],dtype=float),velocity_native_body=v,velocity_com_body=v.copy(),target_command=np.zeros((n,3)),applied_command=np.zeros((n,3)),tilt=np.zeros(n))


def metadata(p):
    # H=g makes one tau one second and the boundaries exactly 15 seconds.
    return schedule(p,9.81,.1,.1)[1]


def evaluate(trace,p=None,reason='termination'):
    p=protocol() if p is None else p
    return evaluate_trace(trace,p,9.81,metadata(p),reason)


def test_weighted_unequal_intervals_and_boundary_overlap():
    t=fixture_trace([0,14,15,16,20,30],[[0,0,0],[3,0,0],[3,0,0],[6,0,0],[9,0,0]])
    t['target_command'][2:,0]=.03*9.81
    m=evaluate(t)
    assert m['forward_rmse_m_s']==pytest.approx(math.sqrt((9+(3-.03*9.81)**2+4*(6-.03*9.81)**2+10*(9-.03*9.81)**2)/30))
    # segment 0 last third [10,15]: four seconds zero plus one second at 3
    assert m['segments'][0]['steady_mean_velocity_body'][0]==pytest.approx(.6)
    assert m['segments'][1]['observed_duration_s']==15
    json.dumps(m,allow_nan=False)


def test_truncated_last_third_not_padded():
    m=evaluate(fixture_trace([0,10,14]))
    assert m['exposure_s']==14
    assert m['segments'][0]['steady_mean_velocity_body'] is None
    assert m['segments'][0]['complete'] is False
    assert m['segments'][1]['observed_duration_s']==0
    assert m['segments'][1]['settling']['latency_s'] is None
    assert m['completed_segments']==0


def test_confirmation_is_end_of_third_bin():
    m=evaluate(fixture_trace([0,.4,1.2,2.5,3,4]))
    s=m['segments'][0]['settling']
    assert s['latency_s']==pytest.approx(3)
    assert len(s['bins'])==4
    assert s['bins'][0]['mean_velocity_body']==[0,0,0]
    assert not s['censored']
    assert evaluate(fixture_trace([0,1,2,2.9]))['segments'][0]['settling']['latency_s'] is None


def test_bias_not_removed_and_responsive_trace():
    p=protocol(); commands,meta=schedule(p,9.81,.1,.1)
    t=fixture_trace(np.arange(len(commands)+1)*.1,commands.copy());t['target_command']=commands.copy()
    responsive=evaluate_trace(t,p,9.81,meta,'horizon')
    t['velocity_native_body']=np.tile([.5,0,0],(len(commands),1))
    biased=evaluate_trace(t,p,9.81,meta,'horizon')
    assert responsive['forward_rmse_m_s']==0
    assert biased['forward_rmse_m_s']>.3
    assert responsive['full_horizon'] and responsive['full_sequence_completed']
    assert responsive['segments'][10]['stopping_transition']
    assert responsive['final_zero_hold']['start_s']==210
    assert responsive['final_zero_hold']['end_s']==240
    assert 'success' not in responsive


def test_stopped_prefix_empty_and_nonfinite():
    m=evaluate(fixture_trace([0,1,2,3]),reason='fall')
    assert not m['full_horizon'] and m['terminal_reason']=='fall'
    assert m['segments'][0]['settling']['latency_s']==3
    t=fixture_trace([0,1,2,3]);t['velocity_native_body'][1,0]=np.nan
    m=evaluate(t)
    assert not m['metric_valid'] and m['forward_rmse_m_s'] is None
    assert m['segments'][0]['settling']['latency_s'] is None
    json.dumps(m,allow_nan=False)
    m=evaluate(fixture_trace([0]))
    assert m['exposure_s']==0 and not m['metric_valid']
    json.dumps(m,allow_nan=False)


@pytest.mark.parametrize('change',[{'segment_end_tau':[0]*16},{'settling_hold_bins':2},{'study_role':'heldout'},{'gravity_m_s2':float('nan')},{'seeds':[6201]*5}])
def test_invalid_protocol(change):
    p=protocol();p.update(change)
    with pytest.raises(ValueError):validate_protocol(p)


def test_invalid_schedules_and_intervals():
    p=protocol()
    for h,dt,control in [(0,.1,.1),(1,.1,.15),(1,100,100)]:
        with pytest.raises(ValueError):schedule(p,h,dt,control)
    t=fixture_trace([0,1,2]);t['start_s'][1]=1.1
    with pytest.raises(ValueError):evaluate(t)



@pytest.mark.parametrize('key',['development_seeds','heldout_seed_reservation'])
def test_explicit_seed_partitions_required(key):
    p=protocol(); del p[key]
    with pytest.raises(ValueError): validate_protocol(p)


def test_target_profiles_and_switch_crossings_rejected():
    t=fixture_trace([0,15,16]); t['target_command'][1,0]=.03*9.81
    assert evaluate(t)['segments'][0]['complete']
    t['target_command'][1,1]=.1
    with pytest.raises(ValueError): evaluate(t)
    t['target_command'][1,1]=0; t['target_command'][1,0]=0
    with pytest.raises(ValueError): evaluate(t)
    with pytest.raises(ValueError): evaluate(fixture_trace([0,14,16]))
    # No command switch at 225s: consecutive zero segments may share an interval.
    edges=list(range(0,211,15))+[224,226,240]
    t=fixture_trace(edges)
    for i,left in enumerate(edges[:-1]):
        t['target_command'][i,0]=SPEEDS[min(int(left//15),15)]*9.81
    assert evaluate(t)['full_sequence_completed']


def test_applied_profile_must_be_whole_branch():
    t=fixture_trace([0,15,30,45,60])
    t['target_command'][:,0]=np.asarray(SPEEDS[:4])*9.81
    assert evaluate(t)['metric_valid']
    t['applied_command']=t['target_command'].copy()
    assert evaluate(t)['metric_valid']
    t['applied_command'][2]=0
    with pytest.raises(ValueError): evaluate(t)
    t['applied_command']=t['target_command'].copy(); t['applied_command'][1,2]=.1
    with pytest.raises(ValueError): evaluate(t)


def test_late_nonfinite_preserves_earlier_completed_window():
    t=fixture_trace(list(range(0,241)))
    t['target_command'][:,0]=np.repeat(np.asarray(SPEEDS)*9.81,15)
    t['velocity_native_body'][:]=t['target_command']
    t['velocity_native_body'][-1,0]=np.nan
    m=evaluate(t,reason='nonfinite')
    assert not m['metric_valid'] and not m['full_horizon']
    assert m['segments'][0]['steady_mean_velocity_body']==[0.,0.,0.]
    assert m['segments'][1]['steady_mean_tracking_error_body']==pytest.approx([0.,0.,0.])
    assert m['segments'][-1]['steady_mean_velocity_body'] is None
    json.dumps(m,allow_nan=False)
