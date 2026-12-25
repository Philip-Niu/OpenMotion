"""Executable body-frame command study on qualified native CPU deployments.

This is independent of the frozen native terrain protocol. Control advances only
through NativeSession.tick(); measurements run on scratch data without callbacks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np

from openmotion.bench.native_benchmark import (
    array_record, canonical_hash, file_hash, measurement_data, perturb_reset, termination,
)


def validate_protocol(p):
    if p.get('schema') != 'openmotion.forward_command_tracking.v1':
        raise ValueError('unsupported command protocol')
    if p.get('velocity_frame') != 'trunk_COM_in_body_axes' or p.get('quadrature') != 'post_physics_step_duration_weighted':
        raise ValueError('explicit body COM frame and quadrature required')
    ends = np.asarray(p['segment_end_tau'], dtype=float)
    speeds = np.asarray(p['forward_command_sqrt_gH'], dtype=float)
    if ends.ndim != 1 or len(ends) == 0 or ends.shape != speeds.shape or not np.isfinite(ends).all() or not np.isfinite(speeds).all():
        raise ValueError('finite matched command segments required')
    if np.any(np.diff(np.r_[0.,ends]) <= 0) or not np.any(np.abs(speeds)>1e-9):
        raise ValueError('positive segment lengths and a nonzero command required')
    for key in ('gravity_m_s2','max_forward_rmse_sqrt_gH','max_lateral_rmse_sqrt_gH','min_relative_improvement_over_zero_velocity','max_tilt_rad'):
        if type(p.get(key)) not in (int,float) or not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    if p['min_relative_improvement_over_zero_velocity'] >= 1:
        raise ValueError('relative improvement must be below one')
    if set(p['conditions']) != {'tracking','zero_command'} or len(p['conditions']) != 2:
        raise ValueError('both unique paired conditions are required')
    if not p['seeds'] or len(set(p['seeds'])) != len(p['seeds']) or any(type(s) is not int or s < 0 for s in p['seeds']):
        raise ValueError('unique nonnegative integer seeds required')
    if not p['deployments'] or len(set(p['deployments'])) != len(p['deployments']):
        raise ValueError('unique deployment IDs required')
    return p


def schedule(p, height, physics_dt, control_dt):
    validate_protocol(p)
    if not all(math.isfinite(x) and x>0 for x in (height,physics_dt,control_dt)):
        raise ValueError('positive finite body scale and clocks required')
    ratio = control_dt/physics_dt
    if not math.isclose(ratio, round(ratio), abs_tol=1e-9) or round(ratio)<1:
        raise ValueError('integer native control decimation required')
    requested = np.asarray(p['segment_end_tau'])*math.sqrt(height/p['gravity_m_s2'])
    end_ticks = np.ceil(requested/control_dt-1e-12).astype(int)*round(ratio)
    if np.any(np.diff(np.r_[0,end_ticks])<=0):
        raise ValueError('segments collapse at native clock resolution')
    speed = np.asarray(p['forward_command_sqrt_gH'])*math.sqrt(p['gravity_m_s2']*height)
    commands = np.zeros((int(end_ticks[-1]),3))
    start = 0
    for end, vx in zip(end_ticks, speed):
        commands[start:end,0] = vx
        start = end
    return commands, {'requested_end_s':requested.tolist(), 'realized_end_s':(end_ticks*physics_dt).tolist(),
                      'end_ticks':end_ticks.tolist(),'speed_m_s':speed.tolist(),
                      'command_semantics':'command made available before tick; native inference latency preserved'}


def body_com_velocity(model, measured, body):
    """Trunk inertial COM world velocity rotated into body (not inertial) axes."""
    import mujoco
    spatial = np.empty(6)
    mujoco.mj_objectVelocity(model, measured, mujoco.mjtObj.mjOBJ_BODY, body, spatial, 0)
    return measured.xmat[body].reshape(3,3).T @ spatial[3:]


def evaluate(trace, p, height, horizon_s, terminal_reason):
    validate_protocol(p)
    if str(np.asarray(trace['velocity_frame']).item()) != p['velocity_frame']:
        raise ValueError('velocity frame mismatch')
    t0, t1 = np.asarray(trace['start_s']), np.asarray(trace['end_s'])
    vel, target = np.asarray(trace['velocity_body']), np.asarray(trace['target_command'])
    tilt = np.asarray(trace['tilt'])
    n = len(t0)
    if not n or t0.shape != (n,) or t1.shape != (n,) or vel.shape != (n,3) or target.shape != (n,3) or tilt.shape != (n,):
        raise ValueError('matched interval and endpoint arrays required')
    if not all(np.isfinite(v).all() for v in (t0,t1,target)) or np.any(t1<=t0) or abs(t0[0])>1e-8 or not np.allclose(t0[1:],t1[:-1],rtol=0,atol=1e-8):
        raise ValueError('finite contiguous intervals starting at reset required')
    if not math.isfinite(height) or height<=0 or not math.isfinite(horizon_s) or horizon_s<=0 or t1[-1]>horizon_s+1e-8:
        raise ValueError('invalid scale or horizon')
    if not np.allclose(target[:,1:],0,rtol=0,atol=1e-12):
        raise ValueError('v1 commands forward speed only')
    full = terminal_reason == 'horizon' and math.isclose(float(t1[-1]),horizon_s,rel_tol=0,abs_tol=1e-8)
    out = dict(exposure_s=float(t1[-1]), horizon_s=horizon_s, full_horizon=full,
               terminal_reason=terminal_reason, success=False, metric_valid=False)
    if not np.isfinite(vel).all() or not np.isfinite(tilt).all():
        out.update(metric_error='nonfinite endpoint; no imputation', forward_rmse_m_s=None, lateral_rmse_m_s=None)
        return out
    weights = (t1-t0)/float(t1[-1])
    rms = np.sqrt(np.sum(weights[:,None]*(vel[:,:2]-target[:,:2])**2,axis=0))
    baseline = float(np.sqrt(np.sum(weights*target[:,0]**2)))
    speed_scale = math.sqrt(p['gravity_m_s2']*height)
    relative = 1-float(rms[0])/baseline if baseline>1e-12 else None
    checks = {'full_horizon':full, 'forward_rmse':rms[0]/speed_scale<=p['max_forward_rmse_sqrt_gH'],
              'lateral_rmse':rms[1]/speed_scale<=p['max_lateral_rmse_sqrt_gH'],
              'relative_response':relative is not None and relative>=p['min_relative_improvement_over_zero_velocity'],
              'tilt':float(np.max(np.abs(tilt)))<p['max_tilt_rad']}
    out.update(metric_valid=True, success=bool(all(checks.values())),
               failed_criteria=[k for k,v in checks.items() if not v],
               forward_rmse_m_s=float(rms[0]), lateral_rmse_m_s=float(rms[1]),
               forward_rmse_sqrt_gH=float(rms[0]/speed_scale), lateral_rmse_sqrt_gH=float(rms[1]/speed_scale),
               zero_velocity_baseline_rmse_m_s=baseline, forward_relative_improvement=relative,
               max_tilt_rad=float(np.max(np.abs(tilt))))
    return out


def _write(path, value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')


def run_trial(spec, p, seed, condition, output):
    import mujoco
    from openmotion.bench.native_factories import NativeSession
    from openmotion.model_assets import semantic_model_sha256
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    ident=f'{spec["id"]}__{condition}__{seed}'
    target=output/(ident+'.json')
    if target.exists(): raise FileExistsError(target)
    result=dict(schema='openmotion.forward_command_trial.v1',deployment=spec['id'],condition=condition,
                seed=seed,protocol_sha256=canonical_hash(p),status='infrastructure_error',metrics=None)
    rows=[]; states=[]; begin=time.perf_counter()
    try:
        if condition not in p['conditions']:raise ValueError('undeclared condition')
        session=NativeSession(spec)
        c=session.contract
        result['contract']=c
        if c['qualification_status']!='qualified':
            result.update(status='rejected',reason='native equivalence not qualified')
            return result
        scene=session.install_scene('flat',seed)  # installs geometry then resets native controller
        m,d=session.model,session.data
        height=float(scene['height_m']); dt=float(m.opt.timestep)
        commands, switches=schedule(p,height,dt,c['control_dt'])
        lo,hi=c['command_range']
        if commands[:,0].min()<lo or commands[:,0].max()>hi or not lo<=0<=hi:
            result.update(status='rejected',reason='command outside declared deployment envelope')
            return result
        result.update(scene=scene,H=height,schedule=switches,model_sha256=semantic_model_sha256(m),
                      assets_sha256={path:file_hash(path) for path in c['asset_paths']})
        result['perturbation']=perturb_reset(m,d,c['controlled_joint_names'],height,seed)
        result['initial']={k:array_record(getattr(d,k)) for k in ('qpos','qvel','ctrl')}
        body=m.body(c['trunk_body']).id
        forbidden={m.body(name).id for name in c['forbidden_contact_bodies']}
        grounds={m.geom(name).id for name in scene['ground_geom_names']}
        scratch=measurement_data(m,d)
        start_clock=float(d.time); reason=None
        for tick, desired in enumerate(commands):
            applied=desired if condition=='tracking' else np.zeros(3)
            session.set_command(*applied)
            before=float(d.time)-start_clock
            session.tick()
            after=float(d.time)-start_clock
            if not math.isclose(after-before,dt,rel_tol=0,abs_tol=1e-9):raise RuntimeError('native clock changed')
            finite=all(np.isfinite(getattr(d,k)).all() for k in ('qpos','qvel','ctrl','qacc'))
            if finite:
                measured=measurement_data(m,d,scratch)
                vel=body_com_velocity(m,measured,body)
                tilt=math.acos(float(np.clip(measured.xmat[body].reshape(3,3)[2,2],-1,1)))
                contact=any((int(ct.geom1) in grounds and int(m.geom_bodyid[int(ct.geom2)]) in forbidden)
                            or (int(ct.geom2) in grounds and int(m.geom_bodyid[int(ct.geom1)]) in forbidden)
                            for ct in measured.contact[:measured.ncon])
                endpoint_finite=np.isfinite(vel).all() and np.isfinite(tilt) and np.isfinite(measured.xpos[body]).all()
                reason=termination(finite=endpoint_finite,contact=contact,clearance=float(measured.xpos[body,2]),tilt=tilt,H=height)
            else:
                vel=np.full(3,np.nan);tilt=np.nan;contact=False;reason='nonfinite'
            rows.append(dict(start_s=before,end_s=after,velocity_body=vel,target_command=desired.copy(),
                             applied_command=applied.copy(),tilt=tilt,trunk_contact=int(contact)))
            if tick%round(c['control_dt']/dt)==0 or reason or tick==len(commands)-1:
                states.append(dict(time_s=after,**{k:getattr(d,k).copy() for k in ('qpos','qvel','ctrl')}))
            if reason:break
        trace={k:np.asarray([r[k] for r in rows]) for k in rows[0]}
        trace['velocity_frame']=np.asarray(p['velocity_frame'])
        result.update(status='executed',metrics=evaluate(trace,p,height,len(commands)*dt,reason or 'horizon'),
                      final={k:array_record(getattr(d,k)) for k in ('qpos','qvel','ctrl')},
                      mujoco_version=mujoco.__version__,numpy_version=np.__version__)
    except Exception as exc:
        result.update(status='infrastructure_error',reason=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
    finally:
        result['wall_s_including_load']=time.perf_counter()-begin
        if rows:
            trace={k:np.asarray([r[k] for r in rows]) for k in rows[0]}
            trace['velocity_frame']=np.asarray(p['velocity_frame'])
            for key in states[0] if states else []:
                trace['state_'+key]=np.asarray([r[key] for r in states])
            trace_path=output/(ident+'.npz')
            np.savez_compressed(trace_path,**trace)
            result['trace']={'path':trace_path.name,'sha256':file_hash(trace_path),'intervals':len(rows)}
        _write(target,result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--registry',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    p=validate_protocol(json.loads(args.protocol.read_text(encoding='utf8')))
    registry=json.loads(args.registry.read_text(encoding='utf8'))
    specs={s['id']:s for s in registry['deployments']}
    planned=[{'deployment':d,'seed':seed,'condition':c} for d in p['deployments'] for seed in p['seeds'] for c in p['conditions']]
    for d in p['deployments']:
        if d not in specs:raise ValueError('missing deployment '+d)
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()):raise FileExistsError('new output directory required; trials are never overwritten')
    from openmotion.bench import native_factories,native_benchmark,native_geometry
    sources=[Path(__file__),Path(native_factories.__file__),Path(native_benchmark.__file__),Path(native_geometry.__file__)]
    manifest=dict(schema='openmotion.forward_command_cohort.v1',protocol=p,protocol_sha256=canonical_hash(p),
                  registry_sha256=file_hash(args.registry),source_sha256={str(path):file_hash(path) for path in sources},
                  planned=planned,status='frozen_before_execution')
    _write(args.output/'manifest.json',manifest)
    results=[]
    for request in planned:
        if any(file_hash(path)!=digest for path,digest in manifest['source_sha256'].items()):
            raise RuntimeError('source changed after cohort freeze')
        result=run_trial(specs[request['deployment']],p,request['seed'],request['condition'],args.output)
        results.append(result)
        print(json.dumps({k:result.get(k) for k in ('deployment','condition','seed','status','metrics','reason')}),flush=True)
    _write(args.output/'summary.json',dict(planned=len(planned),executed=sum(r['status']=='executed' for r in results),
         errors=sum(r['status']=='infrastructure_error' for r in results),rejected=sum(r['status']=='rejected' for r in results),
         successes=sum(bool((r.get('metrics') or {}).get('success')) for r in results),
         result_files=[f'{r["deployment"]}__{r["condition"]}__{r["seed"]}.json' for r in results]))
    return int(any(r['status']!='executed' for r in results))


if __name__=='__main__':
    raise SystemExit(main())
