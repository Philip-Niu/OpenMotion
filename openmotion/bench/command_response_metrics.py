"""Pure interval-weighted command-response v2 measurements; no simulation imports."""
from __future__ import annotations
import math
import numpy as np

SPEEDS = [0,.03,.06,.09,.12,.15,.12,.09,.06,.03,0,.12,0,.06,0,0]
DEPLOYMENTS = {'pg_unitree_g1','pg_booster_t1','microduck_velocity_v1'}


def validate_protocol(p):
    if p.get('schema') != 'openmotion.command_response.v2':
        raise ValueError('unsupported command response protocol')
    for key, expected in [('gravity_m_s2',9.81),('settling_bin_tau',1),('settling_tolerance_sqrt_gH',.02),('settling_hold_bins',3),('steady_fraction',1/3)]:
        value=p.get(key)
        if type(value) not in (int,float) or not math.isfinite(value) or not math.isclose(value,expected,rel_tol=0,abs_tol=1e-12):
            raise ValueError('frozen v2 value required: '+key)
    for key, expected in [('segment_end_tau',np.arange(15,241,15)),('forward_command_sqrt_gH',SPEEDS)]:
        a=np.asarray(p.get(key),dtype=float)
        if a.shape != (16,) or not np.isfinite(a).all() or not np.allclose(a,expected,rtol=0,atol=1e-12):
            raise ValueError('frozen v2 schedule required: '+key)
    if len(p.get('conditions',[]))!=2 or set(p['conditions'])!={'tracking','zero_command'}:
        raise ValueError('paired conditions required')
    if len(p.get('deployments',[]))!=3 or set(p['deployments'])!=DEPLOYMENTS:
        raise ValueError('three declared native deployments required')
    role=p.get('study_role')
    seeds=p.get('seeds',[])
    dev=p.get('development_seeds',[])
    held=p.get('heldout_seed_reservation',[])
    for values in (seeds,dev,held):
        if not values or any(type(s) is not int or s<0 for s in values) or len(set(values))!=len(values):
            raise ValueError('unique nonnegative integer seeds required')
    if set(dev)&set(held) or role not in ('development','heldout'):
        raise ValueError('disjoint explicitly labeled seed roles required')
    expected=dev if role=='development' else held
    if len(seeds)!=(5 if role=='development' else 20) or set(seeds)!=set(expected):
        raise ValueError('all seeds for declared role required')
    return p


def schedule(p,H,physics_dt,control_dt):
    validate_protocol(p)
    if any(not math.isfinite(x) or x<=0 for x in (H,physics_dt,control_dt)):
        raise ValueError('positive finite scale and clocks required')
    ratio=control_dt/physics_dt
    if not math.isclose(ratio,round(ratio),rel_tol=0,abs_tol=1e-9) or round(ratio)<1:
        raise ValueError('integer native control decimation required')
    requested=np.asarray(p['segment_end_tau'])*math.sqrt(H/p['gravity_m_s2'])
    ticks=np.ceil(requested/control_dt-1e-12).astype(np.int64)*round(ratio)
    if np.any(np.diff(np.r_[0,ticks])<=0):
        raise ValueError('segments collapse at native clock resolution')
    speeds=np.asarray(p['forward_command_sqrt_gH'])*math.sqrt(p['gravity_m_s2']*H)
    commands=np.zeros((int(ticks[-1]),3))
    for start,end,v in zip(np.r_[0,ticks[:-1]],ticks,speeds): commands[start:end,0]=v
    return commands,dict(requested_end_s=requested.tolist(),realized_end_s=(ticks*physics_dt).tolist(),end_ticks=ticks.tolist(),speed_m_s=speeds.tolist())


def evaluate_trace(trace,p,H,schedule_meta,terminal_reason):
    validate_protocol(p)
    if not math.isfinite(H) or H<=0: raise ValueError('positive finite height required')
    ends=np.asarray(schedule_meta['realized_end_s'],dtype=float)
    speeds=np.asarray(schedule_meta['speed_m_s'],dtype=float)
    if ends.shape!=(16,) or speeds.shape!=(16,) or not np.isfinite(ends).all() or not np.isfinite(speeds).all() or np.any(np.diff(np.r_[0,ends])<=0):
        raise ValueError('invalid realized schedule')
    scale=math.sqrt(p['gravity_m_s2']*H)
    if not np.allclose(speeds,np.asarray(SPEEDS)*scale,rtol=0,atol=1e-10): raise ValueError('schedule speed mismatch')
    a=np.asarray(trace['start_s'],dtype=float); b=np.asarray(trace['end_s'],dtype=float)
    n=len(a)
    arrays={k:np.asarray(trace[k],dtype=float) for k in ('velocity_native_body','velocity_com_body','target_command','applied_command','tilt')}
    if a.shape!=(n,) or b.shape!=(n,) or any(v.shape!=((n,) if k=='tilt' else (n,3)) for k,v in arrays.items()): raise ValueError('matched interval arrays required')
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(b<=a) or (n and (abs(a[0])>1e-8 or not np.allclose(a[1:],b[:-1],rtol=0,atol=1e-8) or b[-1]>ends[-1]+1e-8)): raise ValueError('finite contiguous reset-relative intervals required')
    if not all(np.isfinite(arrays[k]).all() for k in ('target_command','applied_command')): raise ValueError('finite commands required')
    # Commands belong to interval starts; an endpoint at a switch remains in
    # the preceding segment. A sample spanning an actual switch is ambiguous.
    expected=np.zeros((n,3))
    for row,(left,right) in enumerate(zip(a,b)):
        index=int(np.searchsorted(ends,left+1e-8,side='right'))
        if index>=len(ends): raise ValueError('interval starts beyond horizon')
        if right>ends[index]+1e-8 and index<len(ends)-1 and speeds[index]!=speeds[index+1]:
            raise ValueError('observation interval crosses command switch')
        # Also reject a longer interval spanning any later nontrivial switch.
        switches=ends[:-1][speeds[:-1]!=speeds[1:]]
        if np.any((switches>left+1e-8)&(switches<right-1e-8)):
            raise ValueError('observation interval crosses command switch')
        expected[row,0]=speeds[index]
    if not np.allclose(arrays['target_command'],expected,rtol=0,atol=1e-10):
        raise ValueError('target commands must match realized schedule')
    applied=arrays['applied_command']
    if not (np.allclose(applied,0,rtol=0,atol=1e-10) or np.allclose(applied,expected,rtol=0,atol=1e-10)):
        raise ValueError('applied profile must be entirely target or entirely zero')
    exposure=float(b[-1]) if n else 0.
    valid=bool(n and all(np.isfinite(v).all() for v in arrays.values()))
    out=dict(full_horizon=bool(terminal_reason=='horizon' and math.isclose(exposure,float(ends[-1]),abs_tol=1e-8,rel_tol=0)),exposure_s=exposure,horizon_s=float(ends[-1]),terminal_reason=str(terminal_reason),metric_valid=valid)
    def mean(velocity,left,right):
        if not n or exposure<right-1e-8 or right<=left: return None
        weights=np.maximum(0,np.minimum(b,right)-np.maximum(a,left)); mask=weights>0
        if not mask.any() or not np.isfinite(velocity[mask]).all() or not math.isclose(float(weights.sum()),right-left,abs_tol=1e-8,rel_tol=0): return None
        return (np.sum(velocity[mask]*weights[mask,None],axis=0)/weights.sum()).tolist()
    for name,key in [('', 'velocity_native_body'),('com_','velocity_com_body')]:
        v=arrays[key]
        finite=bool(n and np.isfinite(v).all())
        rms=np.sqrt(np.sum((b-a)[:,None]*(v[:,:2]-arrays['target_command'][:,:2])**2,axis=0)/exposure) if finite else [None,None]
        for axis,value in zip(('forward','lateral'),rms):
            out[name+axis+'_rmse_m_s']=None if value is None else float(value)
            out[name+axis+'_rmse_sqrt_gH']=None if value is None else float(value/scale)
    out['max_tilt_rad']=float(np.max(np.abs(arrays['tilt']))) if n and np.isfinite(arrays['tilt']).all() else None
    native=arrays['velocity_native_body']; starts=np.r_[0.,ends[:-1]]
    def settling(left,right,target):
        width=math.sqrt(H/p['gravity_m_s2'])*p['settling_bin_tau']; bins=[]; run=0; latency=None
        for j in range(int(math.floor((min(right,exposure)-left+1e-10)/width))):
            end=left+(j+1)*width; value=mean(native,left+j*width,end)
            within=None if value is None else bool(abs(value[0]-target)<=.02*scale+1e-12 and abs(value[1])<=.02*scale+1e-12)
            bins.append(dict(start_s=float(left+j*width),end_s=float(end),mean_velocity_body=value,within_tolerance=within))
            run=run+1 if within else 0
            if run>=3 and latency is None: latency=float(end-left)
        return dict(latency_s=latency,latency_definition='end_of_third_consecutive_full_bin',censored=latency is None,censor_time_s=float(max(0,min(right,exposure)-left)),bins=bins)
    segments=[]
    for i,(left,right,target) in enumerate(zip(starts,ends,speeds)):
        steady=mean(native,right-(right-left)/3,right)
        error=None if steady is None else [float(steady[0]-target),float(steady[1]),float(steady[2])]
        weights=np.maximum(0,np.minimum(b,right)-np.maximum(a,left)); mask=weights>0
        observed_error=None
        if mask.any() and np.isfinite(native[mask]).all():
            observed_error=(np.sum((native[mask]-np.array([target,0.,0.]))*weights[mask,None],axis=0)/weights.sum()).tolist()
        previous=float(speeds[i-1]) if i else 0.
        overshoot=None
        if target!=previous and mask.any() and np.isfinite(native[mask,0]).all():
            direction=1 if target>previous else -1
            overshoot=float(max(0,np.max(direction*(native[mask,0]-target))))
        segments.append(dict(index=i,target_m_s=float(target),start_s=float(left),end_s=float(right),observed_duration_s=float(weights.sum()),complete=bool(exposure>=right-1e-8),steady_mean_velocity_body=steady,steady_mean_tracking_error_body=error,mean_tracking_error_body=observed_error,overshoot_m_s=overshoot,stopping_transition=bool(previous>0 and target==0),settling=settling(float(left),float(right),float(target))))
    out['segments']=segments
    out['completed_segments']=sum(s['complete'] for s in segments)
    out['full_sequence_completed']=bool(out['completed_segments']==16)
    final_start=15
    while final_start>0 and speeds[final_start-1]==0: final_start-=1
    out['final_zero_hold']=dict(start_s=float(starts[final_start]),end_s=float(ends[-1]),complete=bool(exposure>=ends[-1]-1e-8),settling=settling(float(starts[final_start]),float(ends[-1]),0.))
    if not valid: out['metric_error']='empty or nonfinite observations; no imputation'
    return out

