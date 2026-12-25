import copy
import numpy as np
import pytest

from openmotion.bench.command_tracking import validate_protocol, schedule, evaluate, body_com_velocity
from openmotion.bench.native_benchmark import measurement_data


@pytest.fixture
def protocol():
    return dict(schema='openmotion.forward_command_tracking.v1', velocity_frame='trunk_COM_in_body_axes',
                quadrature='post_physics_step_duration_weighted', segment_end_tau=[.21,.63],
                forward_command_sqrt_gH=[.1,.2], gravity_m_s2=1., max_forward_rmse_sqrt_gH=.5,
                max_lateral_rmse_sqrt_gH=.1, min_relative_improvement_over_zero_velocity=.2,
                max_tilt_rad=1., conditions=['tracking','zero_command'], seeds=[0], deployments=['fixture'])


def trace(ends, velocity, target=None):
    ends=np.asarray(ends,dtype=float)
    v=np.zeros((len(ends),3));v[:,0]=velocity
    c=np.zeros_like(v);c[:,0]=.1 if target is None else target
    return dict(start_s=np.r_[0.,ends[:-1]],end_s=ends,velocity_body=v,target_command=c,
                tilt=np.zeros(len(ends)),velocity_frame=np.asarray('trunk_COM_in_body_axes'))


def test_schedule_quantizes_control_clock_and_switches_before_boundary_tick(protocol):
    commands,meta=schedule(protocol,1.,.01,.04)
    assert meta['end_ticks']==[24,64]
    assert meta['realized_end_s']==pytest.approx([.24,.64])
    assert commands[23,0]==pytest.approx(.1)
    assert commands[24,0]==pytest.approx(.2)
    assert np.all(commands[:,1:]==0)
    with pytest.raises(ValueError):schedule(protocol,1.,.01,.035)


@pytest.mark.parametrize('key,value',[('velocity_frame','world'),('segment_end_tau',[.2,.1]),
                                     ('forward_command_sqrt_gH',[0.,0.]),('seeds',[0,0])])
def test_invalid_protocol(protocol,key,value):
    p=copy.deepcopy(protocol);p[key]=value
    with pytest.raises(ValueError):validate_protocol(p)


def test_zero_velocity_fails_relative_response_despite_absolute_pass(protocol):
    result=evaluate(trace([1,2],[0,0]),protocol,1.,2.,'horizon')
    assert result['forward_rmse_sqrt_gH']<protocol['max_forward_rmse_sqrt_gH']
    assert not result['success']
    assert result['failed_criteria']==['relative_response']


def test_forward_response_passes_with_inactive_lateral_command(protocol):
    result=evaluate(trace([1,2],[.1,.1]),protocol,1.,2.,'horizon')
    assert result['success']
    assert result['lateral_rmse_m_s']==0


def test_unequal_intervals_use_actual_duration(protocol):
    result=evaluate(trace([1,4],[.1,.3]),protocol,1.,4.,'horizon')
    assert result['forward_rmse_m_s']==pytest.approx(np.sqrt(.75*.2**2))
    assert result['exposure_s']==4


@pytest.mark.parametrize('reason,horizon',[('tilt',1.),('horizon',2.),('forbidden_contact',2.)])
def test_short_or_fallen_trace_cannot_succeed(protocol,reason,horizon):
    result=evaluate(trace([.5,1.],[.1,.1]),protocol,1.,horizon,reason)
    assert not result['full_horizon']
    assert not result['success']
    assert result['exposure_s']==1.


@pytest.mark.parametrize('field',['velocity_body','tilt'])
def test_nonfinite_endpoint_reports_null_metrics(protocol,field):
    t=trace([1,2],[.1,.1]);t[field][-1]=np.nan
    result=evaluate(t,protocol,1.,2.,'nonfinite')
    assert not result['success'] and not result['metric_valid']
    assert result['forward_rmse_m_s'] is None
    assert result['lateral_rmse_m_s'] is None


def test_frame_mismatch_rejected(protocol):
    t=trace([1],[.1]);t['velocity_frame']='world'
    with pytest.raises(ValueError,match='frame'):evaluate(t,protocol,1.,1.,'horizon')


def test_body_com_velocity_matches_jacobian_and_measurement_is_read_only():
    mujoco=pytest.importorskip('mujoco')
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body name="trunk" pos="0 0 1">
      <freejoint/><inertial pos=".2 .1 .05" mass="1" diaginertia=".1 .2 .3"/>
      <geom type="sphere" size=".1"/></body></worldbody></mujoco>''')
    live=mujoco.MjData(model)
    live.qpos[3:7]=[np.sqrt(.5),0,0,np.sqrt(.5)]
    live.qvel[:]=[.3,-.4,.2,.5,-.3,.7]
    mujoco.mj_forward(model,live)
    state_spec=mujoco.mjtState.mjSTATE_INTEGRATION
    before=np.empty(mujoco.mj_stateSize(model,state_spec))
    mujoco.mj_getState(model,live,before,state_spec)
    calls=[]
    def callback(m,d):calls.append(1)
    previous=mujoco.get_mjcb_control()
    mujoco.set_mjcb_control(callback)
    try:
        measured=measurement_data(model,live)
        assert mujoco.get_mjcb_control() is callback
    finally:mujoco.set_mjcb_control(previous)
    after=np.empty_like(before);mujoco.mj_getState(model,live,after,state_spec)
    np.testing.assert_array_equal(before,after)
    assert calls==[]
    body=model.body('trunk').id
    jacp=np.zeros((3,model.nv));jacr=np.zeros_like(jacp)
    mujoco.mj_jacBodyCom(model,measured,jacp,jacr,body)
    expected=measured.xmat[body].reshape(3,3).T@(jacp@measured.qvel)
    np.testing.assert_allclose(body_com_velocity(model,measured,body),expected,atol=1e-12)
