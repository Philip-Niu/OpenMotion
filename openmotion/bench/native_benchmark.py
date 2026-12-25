"""Public native-loop benchmark runner (CPU, explicit factory, immutable outcomes).

Factory receives deployment dict and returns a session with model, data, reset(),
set_command(vx,vy,wz), tick(), install_scene(terrain, seed) -> scene dict and
contract. tick MUST advance exactly one physics tick using upstream callback
phase/counter; no scheduling is implemented here. install_scene must use
native_geometry.make_native_scene and bind the rebuilt model to native callbacks.
Required contract: trunk_body, forbidden_contact_bodies (explicit non-foot body
names), controlled_joint_names, command_range [min,max], qualification_status,
asset_paths. Optional diagnostics() returns fixed-shape observation/action arrays.
"""
from __future__ import annotations
import argparse, hashlib, importlib, json, math, os, traceback, time
import concurrent.futures as futures
import multiprocessing
from pathlib import Path
for _thread_var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
import numpy as np

GOALS = dict(flat=2., ramp=5., steps=3.3, rough=4.7)
EXECUTION_CONTRACT = dict(schema="openmotion.native_execution.v1", tau=50., gravity=9.81,
    command_scale=.12,goals_H=GOALS, max_lateral_H=1.,success_tilt_rad=.8,
    termination_tilt_rad=1.,minimum_clearance_H=.45,trace_hz=50,
    qpos_noise_rad=.01,qvel_noise_rad_s=.02,yaw_noise_rad=.03,lateral_noise_H=.03,
    rng="PCG64(SeedSequence([seed,stream_id]))",reset_stream=0,terrain_stream=1)

def validate_protocol(protocol):
    if protocol.get('native_execution') != EXECUTION_CONTRACT:
        raise ValueError("protocol native_execution must exactly match EXECUTION_CONTRACT")

def validate_freeze(frozen,current):
    if any(frozen.get(k)!=v for k,v in current.items()):
        raise ValueError("frozen executable/registry/protocol hash mismatch")

DEV_SEEDS = tuple(range(100,105))
HELDOUT_SEEDS = tuple(range(24001,24021))

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def array_record(a):
    a=np.ascontiguousarray(a)
    return dict(values=a.tolist(),dtype=str(a.dtype),shape=list(a.shape),sha256=hashlib.sha256(a.tobytes()).hexdigest())

def wilson(successes,n,z=1.959963984540054):
    if n==0:return [None,None]
    p=successes/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,mid-half),min(1.,mid+half)]

def summarize_trials(records,planned_n):
    """Denominator is scheduled resets, never training replicates or trace ticks."""
    valid=[r for r in records if r['status']=='completed']
    k=sum(bool(r.get('success')) for r in valid)
    return dict(planned_n=planned_n,observed_n=len(records),valid_rollouts=len(valid),
        successes=k,intention_to_run_rate=k/planned_n if planned_n else None,
        intention_to_run_wilson95=wilson(k,planned_n),
        valid_rollout_rate=k/len(valid) if valid else None,
        valid_rollout_wilson95=wilson(k,len(valid)),
        full_horizon=sum(bool(r.get('full_horizon')) for r in valid),
        rejected=sum(r['status']=='rejected' for r in records),
        infrastructure_errors=sum(r['status']=='infrastructure_error' for r in records),
        unrun=planned_n-len(records))

def perturb_reset(model,data,names,H,seed):
    """Fixed draw order: sorted hinge positions, velocities, yaw, lateral."""
    import mujoco
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,0])))
    ids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in sorted(names)]
    if any(j<0 or model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_HINGE for j in ids):
        raise ValueError("controlled_joint_names must resolve to hinges")
    dq=rng.uniform(-.01,.01,len(ids));dv=rng.uniform(-.02,.02,len(ids))
    yaw=float(rng.uniform(-.03,.03)); y=float(rng.uniform(-.03*H,.03*H))
    for j,q,v in zip(ids,dq,dv):
        a=model.jnt_qposadr[j]; data.qpos[a]+=q
        if model.jnt_limited[j]:data.qpos[a]=np.clip(data.qpos[a],*model.jnt_range[j])
        data.qvel[model.jnt_dofadr[j]]=v
    roots=np.flatnonzero(model.jnt_type==mujoco.mjtJoint.mjJNT_FREE)
    if len(roots)!=1:raise ValueError("exactly one free root required; other roots need explicit adapter")
    a=model.jnt_qposadr[roots[0]]; data.qpos[a+1]+=y
    result=np.empty(4);mujoco.mju_mulQuat(result,np.array([math.cos(yaw/2),0,0,math.sin(yaw/2)]),data.qpos[a+3:a+7].copy())
    data.qpos[a+3:a+7]=result
    callback=mujoco.get_mjcb_control()
    mujoco.set_mjcb_control(None)
    try:mujoco.mj_forward(model,data)
    finally:mujoco.set_mjcb_control(callback)
    return dict(joint_names=sorted(names),sampled_dq=dq.tolist(),sampled_qvel=dv.tolist(),yaw=yaw,y=y)

def measurement_data(model,live,scratch=None):
    """Refresh derived endpoint geometry on scratch; preserve live/callback state."""
    import mujoco
    if scratch is None:scratch=mujoco.MjData(model)
    callback=mujoco.get_mjcb_control()
    mujoco.set_mjcb_control(None)
    try:
        mujoco.mj_copyData(scratch,model,live)
        mujoco.mj_forward(model,scratch)
    finally:mujoco.set_mjcb_control(callback)
    return scratch

def termination(*,finite,contact,clearance,tilt,H):
    # Priority is frozen for simultaneous events; first tick is retained.
    if not finite:return "nonfinite"
    if contact:return "forbidden_contact"
    if clearance<.45*H:return "low_clearance"
    if tilt>1.:return "tilt"
    return None

def success(full,forward_H,lateral_H,tilt,terrain):
    return bool(full and forward_H>=GOALS[terrain] and lateral_H<=1 and tilt<.8)

def _write(path,value):
    def clean(x):
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [clean(v) for v in x]
        if isinstance(x,float) and not math.isfinite(x):return None
        return x
    value=clean(value)
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")

def run_trial(factory,spec,terrain,seed,dest,protocol,horizon=None,execution_bindings=None):
    import mujoco
    from openmotion.bench.native_geometry import ground_height
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    ident=f"{spec['id']}__{terrain}__{seed}"; target=dest/(ident+".json")
    if target.exists():raise FileExistsError(target)
    out=dict(schema="openmotion.native_trial.v1",deployment=spec['id'],terrain=terrain,seed=seed,
             protocol_sha256=canonical_hash(protocol),status="infrastructure_error",success=False,full_horizon=False)
    out["execution_bindings"]=execution_bindings or {}
    trace=[];wall_start=time.perf_counter()
    try:
        session=factory(spec); c=session.contract
        out["contract"]=c
        out["assets"]={str(p):file_hash(p) for p in c["asset_paths"]}
        if c.get('qualification_status')!='qualified':
            out.update(status="rejected",reason="native_fidelity_not_qualified");return out
        scene=session.install_scene(terrain,seed);session.reset()
        out["scene"]=scene;out["scene_sha256"]=canonical_hash(scene)
        m,d=session.model,session.data;H=float(scene['height_m'])
        requested_horizon=float(horizon) if horizon is not None else 50*math.sqrt(H/9.81)
        horizon=math.ceil(requested_horizon/float(m.opt.timestep))*float(m.opt.timestep)
        command=.12*math.sqrt(9.81*H)
        lo,hi=c['command_range']
        if not lo<=command<=hi:
            out.update(status="rejected",reason="unsupported_command",command=command);return out
        body=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,c['trunk_body'])
        forbidden={mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n) for n in c['forbidden_contact_bodies']}
        if body<1 or not forbidden or min(forbidden)<1:raise ValueError("explicit trunk/forbidden body names required")
        ground_names=scene['ground_geom_names']+[g['name'] for g in scene['geometries']]
        grounds={mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n) for n in ground_names}
        if -1 in grounds:raise ValueError("unresolved terrain geom")
        perturb=perturb_reset(m,d,c['controlled_joint_names'],H,seed)
        session.set_command(command,0.,0.)
        initial={k:array_record(getattr(d,k)) for k in ('qpos','qvel','ctrl')}
        state=np.empty(mujoco.mj_stateSize(m,mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(m,d,state,mujoco.mjtState.mjSTATE_INTEGRATION)
        initial['integration']=array_record(state)
        out['initial']=initial;out['perturbation']=perturb
        binary=np.empty(mujoco.mj_sizeModel(m),dtype=np.uint8)
        mujoco.mj_saveModel(m,None,binary)
        out['compiled_model_sha256']=hashlib.sha256(binary.tobytes()).hexdigest()
        scratch=measurement_data(m,d)
        origin=scratch.xpos[body,:2].copy();t0=float(d.time); maxlat=0.;maxtilt=0.;next_sample=0.;reason=None;tick=0
        def measure():
            nonlocal maxlat,maxtilt
            finite=all(np.isfinite(getattr(d,k)).all() for k in ('qpos','qvel','ctrl','qacc'))
            if not finite:return scratch.xpos[body].copy(),float('nan'),False,'nonfinite'
            measured=measurement_data(m,d,scratch)
            pos=measured.xpos[body].copy();tilt=math.acos(float(np.clip(measured.xmat[body].reshape(3,3)[2,2],-1,1)))
            maxlat=max(maxlat,abs(float(pos[1]-origin[1]))/H);maxtilt=max(maxtilt,tilt)
            contact=False
            for ct in measured.contact[:measured.ncon]:
                a,b=int(ct.geom1),int(ct.geom2)
                if (a in grounds and int(m.geom_bodyid[b]) in forbidden) or (b in grounds and int(m.geom_bodyid[a]) in forbidden):contact=True
            finite=all(np.isfinite(getattr(d,k)).all() for k in ('qpos','qvel','ctrl','qacc'))
            why=termination(finite=finite,contact=contact,clearance=pos[2]-ground_height(scene,*pos[:2]),tilt=tilt,H=H)
            return pos,tilt,contact,why
        while True:
            pos,tilt,contact,reason=measure();elapsed=float(d.time)-t0
            if elapsed+1e-10>=next_sample or reason or elapsed+1e-10>=horizon:
                diag=session.diagnostics() if hasattr(session,'diagnostics') else {}
                trace.append(dict(time=elapsed,qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy(),trunk=pos,tilt=tilt,contact=int(contact),**{k:np.asarray(v).copy() for k,v in diag.items()}));next_sample+=.02
            if reason or elapsed+1e-10>=horizon:break
            before=float(d.time);session.tick();tick+=1
            if abs(float(d.time)-before-float(m.opt.timestep))>1e-8:raise RuntimeError("tick must advance exactly one physics step")
        full=reason is None;forward=float(pos[0]-origin[0])/H
        out.update(status="completed",termination=reason or "horizon",termination_tick=tick,elapsed_s=elapsed,
                   full_horizon=full,duration_s=horizon,requested_duration_s=requested_horizon,tau_realized=horizon*math.sqrt(9.81/H),survival_fraction=min(elapsed/horizon,1.),success=success(full,forward,maxlat,maxtilt,terrain),forward_H=forward,
                   max_lateral_H=maxlat,max_tilt=maxtilt,H=H,command_m_s=command,scene=scene,scene_sha256=canonical_hash(scene),
                   perturbation=perturb,initial=initial,final={k:array_record(getattr(d,k)) for k in ('qpos','qvel','ctrl')},contract=c,
                   assets={str(p):file_hash(p) for p in c['asset_paths']},numpy_version=np.__version__)
        mujoco.mj_getState(m,d,state,mujoco.mjtState.mjSTATE_INTEGRATION)
        out['final']['integration']=array_record(state)
    except Exception as e:out.update(status="infrastructure_error",success=False,reason=type(e).__name__+": "+str(e),traceback=traceback.format_exc())
    finally:
        out["wall_time_s_including_load_compile"]=time.perf_counter()-wall_start
        if trace:
            try:
                np.savez_compressed(dest/(ident+'.npz'),**{k:np.asarray([r[k] for r in trace]) for k in trace[0]})
                out['trace_samples']=len(trace)
                out['trace_sha256']=file_hash(dest/(ident+'.npz'))
            except Exception as e:out['trace_error']=repr(e)
        _write(target,out)
    return out

def _worker_trial(job):
    factory_path,spec,terrain,seed,dest,protocol,horizon,bindings=job
    module,name=factory_path.split(':')
    return run_trial(getattr(importlib.import_module(module),name),spec,terrain,seed,dest,protocol,horizon,bindings)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=int,default=2);p.add_argument('--registry',required=True);p.add_argument('--protocol',required=True);p.add_argument('--factory',required=True,help='module:callable');p.add_argument('--output',required=True);p.add_argument('--seeds',type=int,nargs='+',default=list(DEV_SEEDS));p.add_argument('--terrains',nargs='+',choices=list(GOALS),default=list(GOALS));p.add_argument('--horizon',type=float,default=None,help='development override; default tau=50');p.add_argument('--frozen-manifest',help='required for heldout, sha256 bound to registry/protocol');a=p.parse_args(argv)
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    if not 1<=a.workers<=4:p.error('--workers must be between 1 and 4')
    protocol=json.loads(Path(a.protocol).read_text());registry=json.loads(Path(a.registry).read_text())
    validate_protocol(protocol)
    module,name=a.factory.split(':');factory=getattr(importlib.import_module(module),name)
    bindings=dict(protocol_sha256=canonical_hash(protocol),registry_sha256=canonical_hash(registry),source_sha256=file_hash(__file__),geometry_source_sha256=file_hash(Path(__file__).with_name('native_geometry.py')),factory_source_sha256=file_hash(importlib.import_module(module).__file__))
    if set(a.seeds)-set(DEV_SEEDS):
        if not a.frozen_manifest or set(a.seeds)-set(HELDOUT_SEEDS):p.error('nondevelopment seeds require frozen manifest and heldout range')
        frozen=json.loads(Path(a.frozen_manifest).read_text())
        validate_freeze(frozen,bindings)
        if a.horizon is not None:p.error('heldout requires prespecified tau=50 horizon')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    schedule=[(s,t,z) for s in registry['deployments'] for t in a.terrains for z in a.seeds]
    manifest=dict(schema='openmotion.native_manifest.v1',protocol_sha256=canonical_hash(protocol),registry_sha256=canonical_hash(registry),factory=a.factory,source_sha256=file_hash(__file__),geometry_source_sha256=file_hash(Path(__file__).with_name('native_geometry.py')),factory_source_sha256=file_hash(importlib.import_module(module).__file__),tau=50,planned_trials=len(schedule),schedule=[dict(deployment=s['id'],terrain=t,seed=z) for s,t,z in schedule],horizon=a.horizon,trace_hz=50,workers=a.workers)
    if (out/'manifest.json').exists():raise FileExistsError(out/'manifest.json')
    _write(out/'manifest.json',manifest)
    records=[]
    def accept(result):
        records.append(result)
        cells={f"{sp['id']}__{terrain}":summarize_trials([r for r in records if r['deployment']==sp['id'] and r['terrain']==terrain],len(a.seeds)) for sp in registry['deployments'] for terrain in a.terrains}
        _write(out/'summary.json',cells)
        print(f"{len(records)}/{len(schedule)} {result['deployment']} {result['terrain']} seed={result['seed']} {result['status']} {result.get('termination',result.get('reason'))}",flush=True)
    # Spawn isolates MuJoCo global callbacks and enforces one-thread CPU workers.
    with futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={};iterator=iter(schedule);exhausted=False
        while pending or not exhausted:
            while not exhausted and len(pending)<a.workers:
                if sum(x.stat().st_size for x in out.rglob('*') if x.is_file())>int(1.6*1024**3):
                    exhausted=True;break
                try:s,t,z=next(iterator)
                except StopIteration:exhausted=True;break
                job=(a.factory,s,t,z,str(out),protocol,a.horizon,bindings)
                pending[pool.submit(_worker_trial,job)]=(s,t,z)
            if not pending:break
            done,_=futures.wait(pending,return_when=futures.FIRST_COMPLETED)
            for task in done:
                s,t,z=pending.pop(task)
                try:result=task.result()
                except Exception as exc:
                    result=dict(deployment=s['id'],terrain=t,seed=z,status='infrastructure_error',success=False,reason=repr(exc))
                    target=out/f"{s['id']}__{t}__{z}.json"
                    if not target.exists():_write(target,result)
                accept(result)

if __name__=='__main__':main()
