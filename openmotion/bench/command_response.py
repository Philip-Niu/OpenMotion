"""Execute a frozen command-response protocol with qualified native controllers.

Native point measurements and COM measurements share the same physical run.
Controller weights, resets, clocks and actuator dynamics are unchanged.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np

from openmotion.bench.native_benchmark import (
    array_record, canonical_hash, file_hash, measurement_data, perturb_reset, termination,
)
from openmotion.bench.native_velocity_measurement import bind_velocity_point, measure_velocity_point
from openmotion.bench.command_response_metrics import validate_protocol, schedule, evaluate_trace


def write(path, value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def snapshot(data):
    result={}
    for key in ('qpos','qvel','ctrl'):
        a=getattr(data,key);item=array_record(a)
        if not np.isfinite(a).all():
            item['values']=None
            item['nonfinite_values_stored_in_trace']=True
        result[key]=item
    return result


def execute(spec, protocol, seed, condition, output):
    import mujoco
    from openmotion.bench.native_factories import NativeSession
    from openmotion.model_assets import semantic_model_sha256
    ident=f'{spec["id"]}__{condition}__{seed}'
    destination=output/(ident+'.json')
    if destination.exists():raise FileExistsError(destination)
    result=dict(schema='openmotion.command_response_trial.v2',deployment=spec['id'],
                seed=seed,condition=condition,study_role=protocol['study_role'],
                protocol_sha256=canonical_hash(protocol),status='infrastructure_error',metrics=None)
    rows=[];states=[];begin=time.perf_counter();completed_ticks=0;elapsed_s=0.
    try:
        session=NativeSession(spec);contract=session.contract
        if contract['qualification_status']!='qualified':
            result.update(status='rejected',reason='native deployment not qualified')
            return result
        contract_path=output/'deployments'/(spec['id']+'.json')
        contract_path.parent.mkdir(exist_ok=True)
        if contract_path.exists():
            if json.loads(contract_path.read_text())!=contract:raise ValueError('deployment contract changed')
        else:write(contract_path,contract)
        result['contract']={'path':contract_path.relative_to(output).as_posix(),'sha256':file_hash(contract_path)}
        scene=session.install_scene('flat',seed)
        m,d=session.model,session.data;H=float(scene['height_m']);dt=float(m.opt.timestep)
        commands,meta=schedule(protocol,H,dt,contract['control_dt'])
        lo,hi=contract['command_range']
        if not lo<=0<=hi or commands[:,0].min()<lo or commands[:,0].max()>hi:
            result.update(status='rejected',reason='whole command profile exceeds native envelope')
            return result
        binding=bind_velocity_point(m,spec['id'],contract['trunk_body'])
        result.update(H=H,schedule=meta,scene=scene,velocity_binding=binding,
                      model_sha256=semantic_model_sha256(m),
                      assets_sha256={p:file_hash(p) for p in contract['asset_paths']})
        result['reset_perturbation']=perturb_reset(m,d,contract['controlled_joint_names'],H,seed)
        result['initial']=snapshot(d)
        body=m.body(contract['trunk_body']).id
        grounds={m.geom(name).id for name in scene['ground_geom_names']}
        forbidden={m.body(name).id for name in contract['forbidden_contact_bodies']}
        scratch=measurement_data(m,d);start=float(d.time);reason=None;sensor_error=0.
        for i,desired in enumerate(commands):
            applied=desired if condition=='tracking' else np.zeros(3)
            session.set_command(*applied)
            before=float(d.time)-start;session.tick();after=float(d.time)-start
            completed_ticks+=1;elapsed_s=after
            if not math.isclose(after-before,dt,rel_tol=0,abs_tol=1e-9):raise ValueError('native clock changed')
            finite=all(np.isfinite(getattr(d,k)).all() for k in ('qpos','qvel','ctrl','qacc'))
            native=com=np.full(3,np.nan);tilt=np.nan;contact=False
            if finite:
                measured=measurement_data(m,d,scratch)
                point=measure_velocity_point(m,measured,binding)
                native=point['native_velocity_body'];com=point['com_velocity_body']
                if all(np.isfinite(v).all() for v in point.values()):
                    err=float(np.max(np.abs(native-point['native_sensor_velocity_body'])))
                    sensor_error=max(sensor_error,err)
                    if err>1e-12:raise ValueError('native sensor/root-origin measurement disagreement')
                else:finite=False
                tilt=math.acos(float(np.clip(measured.xmat[body].reshape(3,3)[2,2],-1,1)))
                contact=any((int(ct.geom1) in grounds and int(m.geom_bodyid[int(ct.geom2)]) in forbidden)
                         or (int(ct.geom2) in grounds and int(m.geom_bodyid[int(ct.geom1)]) in forbidden)
                         for ct in measured.contact[:measured.ncon])
                finite=finite and np.isfinite(tilt) and np.isfinite(measured.xpos[body]).all()
                reason=termination(finite=finite,contact=contact,clearance=float(measured.xpos[body,2]),tilt=tilt,H=H)
            else:reason='nonfinite'
            rows.append(dict(start_s=before,end_s=after,velocity_native_body=native.copy(),velocity_com_body=com.copy(),
                             target_command=desired.copy(),applied_command=applied.copy(),tilt=tilt,trunk_contact=contact))
            if i%round(contract['control_dt']/dt)==0 or reason or i==len(commands)-1:
                states.append(dict(time_s=after,**{k:getattr(d,k).copy() for k in ('qpos','qvel','ctrl')}))
            if reason:break
        trace={k:np.asarray([row[k] for row in rows]) for k in rows[0]}
        result.update(status='executed',metrics=evaluate_trace(trace,protocol,H,meta,reason or 'horizon'),
                      final=snapshot(d),
                      max_independent_sensor_error_m_s=sensor_error,
                      mujoco_version=mujoco.__version__,numpy_version=np.__version__)
    except Exception as exc:
        result.update(status='infrastructure_error',reason=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
        if 'd' in locals():
            elapsed_s=float(d.time)-start if 'start' in locals() else 0.
            result['error_state']=snapshot(d)
            states.append(dict(time_s=elapsed_s,**{k:getattr(d,k).copy() for k in ('qpos','qvel','ctrl')}))
    finally:
        result['wall_s_including_load']=time.perf_counter()-begin
        result['completed_physics_ticks']=completed_ticks
        result['recorded_elapsed_s']=elapsed_s
        if rows or states:
            trace={k:np.asarray([row[k] for row in rows]) for k in rows[0]} if rows else {}
            for key in states[0] if states else []:trace['state_'+key]=np.asarray([s[key] for s in states])
            path=output/(ident+'.npz');np.savez_compressed(path,**trace)
            result['trace']={'path':path.name,'sha256':file_hash(path),'intervals':len(rows)}
        write(destination,result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--registry',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args(argv)
    protocol=validate_protocol(json.loads(args.protocol.read_text(encoding='utf-8')))
    registry=json.loads(args.registry.read_text(encoding='utf-8'))
    specs={s['id']:s for s in registry['deployments']}
    for name in protocol['deployments']:
        if name not in specs:raise ValueError('deployment missing: '+name)
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()):raise FileExistsError('new output directory required')
    from openmotion.bench import native_factories,native_benchmark,native_geometry,native_velocity_measurement,command_response_metrics
    modules=[Path(__file__),*(Path(m.__file__) for m in (native_factories,native_benchmark,native_geometry,native_velocity_measurement,command_response_metrics))]
    modules.append(Path(__file__).resolve().parents[2]/'tools'/'analyze_command_response.py')
    source_hashes={str(p):file_hash(p) for p in modules}
    planned=[dict(deployment=d,seed=s,condition=c) for d in protocol['deployments'] for s in protocol['seeds'] for c in protocol['conditions']]
    manifest=dict(schema='openmotion.command_response_cohort.v2',protocol=protocol,protocol_sha256=canonical_hash(protocol),
                  registry_sha256=file_hash(args.registry),source_sha256=source_hashes,planned=planned,
                  status='frozen_before_execution',preflight_only=args.preflight_only)
    write(args.output/'manifest.json',manifest)
    if args.preflight_only:
        checked=[]
        for name in protocol['deployments']:
            session=native_factories.NativeSession(specs[name]);scene=session.install_scene('flat',protocol['seeds'][0])
            commands,meta=schedule(protocol,scene['height_m'],float(session.model.opt.timestep),session.contract['control_dt'])
            lo,hi=session.contract['command_range']
            binding=bind_velocity_point(session.model,name,session.contract['trunk_body'])
            if commands[:,0].min()<lo or commands[:,0].max()>hi:raise ValueError('unsupported command envelope: '+name)
            checked.append(dict(deployment=name,qualification_status=session.contract['qualification_status'],binding=binding,
                                H=scene['height_m'],schedule=meta,range=[lo,hi],physics_dt=float(session.model.opt.timestep),
                                control_dt=session.contract['control_dt']))
        write(args.output/'preflight.json',checked);print(json.dumps(checked,indent=2));return 0
    results=[]
    for req in planned:
        if any(file_hash(p)!=h for p,h in source_hashes.items()):raise ValueError('frozen source changed')
        r=execute(specs[req['deployment']],protocol,req['seed'],req['condition'],args.output);results.append(r)
        print(json.dumps(dict(deployment=r['deployment'],seed=r['seed'],condition=r['condition'],status=r['status'],
            full_horizon=(r.get('metrics') or {}).get('full_horizon'),reason=r.get('reason'))),flush=True)
        write(args.output/'progress.json',dict(planned=len(planned),finished=len(results),last_record=req))
    write(args.output/'summary.json',dict(planned=len(planned),executed=sum(r['status']=='executed' for r in results),
        errors=sum(r['status']=='infrastructure_error' for r in results),rejected=sum(r['status']=='rejected' for r in results),
        full_horizons=sum(bool((r.get('metrics') or {}).get('full_horizon')) for r in results),
        result_files=[f'{r["deployment"]}__{r["condition"]}__{r["seed"]}.json' for r in results]))
    return int(any(r['status']!='executed' for r in results))


if __name__=='__main__':
    raise SystemExit(main())
