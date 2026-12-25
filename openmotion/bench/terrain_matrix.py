"""Frozen, traceable robot x executable-controller x terrain experiments.

No model downloads, implicit training or fallback controllers. This is a new
study; it does not overwrite earlier flat-ground report data.
"""
from __future__ import annotations
import argparse, concurrent.futures as cf, copy, hashlib, json, math, os, zipfile, subprocess
from pathlib import Path
import time, traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from openmotion.bench.task_registry import list_tasks
TERRAINS = [task.runtime_key for task in list_tasks(status='benchmark_runtime') if task.runtime_key]
METHODS = ['stand','cpg','raibert','dcm','kinematic_qp','shooting_mpc',
           'velstand','alpha_walking','playground','agile']
PLAYGROUND_ROBOTS = ['unitree_go1','unitree_g1','booster_t1','apptronik_apollo','berkeley_humanoid']
LEARNED = ['velstand','alpha_walking','playground','agile']
# Model-based controllers are evaluated natively at 50 Hz. Their session is
# constructed with the 20 ms control interval so planning, observation and
# physics clocks advance together; mutating env.dt after construction is
# forbidden (it used to desynchronise the clocks).
CLASSICAL = ['stand','cpg','raibert','dcm','kinematic_qp','shooting_mpc']
CLASSICAL_CONTROL_DT_S = 0.02

SUPPORTED_DIFFICULTY_TERRAINS = ('ramp', 'steps', 'rough', 'obstacles')

def validate_difficulty(difficulty):
    """Return a validated difficulty scale; default 1.0 means original geometry."""
    try: value=float(difficulty)
    except (TypeError, ValueError) as exc: raise ValueError('difficulty must be a finite float') from exc
    if not math.isfinite(value) or value<=0. or value>3.:
        raise ValueError('difficulty must be finite and satisfy 0 < difficulty <= 3')
    return value

def validate_terrain_difficulty(terrain, difficulty):
    value=validate_difficulty(difficulty)
    if value!=1.0 and terrain not in SUPPORTED_DIFFICULTY_TERRAINS:
        supported=', '.join(SUPPORTED_DIFFICULTY_TERRAINS)
        raise ValueError(f'--difficulty {value:g} is supported only for {supported}; terrain {terrain!r} requires the default 1.0')
    return value

def terrain_parameters(terrain, difficulty):
    """Actual difficulty geometry, normalized by nominal trunk height H."""
    difficulty=validate_terrain_difficulty(terrain,difficulty)
    if terrain=='ramp':
        angle=math.radians(8) if difficulty==1.0 else math.atan(difficulty*math.tan(math.radians(8)))
        return {'difficulty':difficulty,'ramp_angle_rad':angle,'ramp_angle_deg':math.degrees(angle),
                'ramp_length_H':4.0,'ramp_rise_H':4.0*math.tan(angle),'ramp_thickness_H':.05,
                'ramp_exit_platform_H':4.0*math.tan(angle)}
    if terrain=='steps':
        return {'difficulty':difficulty,'step_riser_heights_H':[(i+1)*.06*difficulty for i in range(4)],
                'steps_exit_height_H':.24*difficulty,'step_width_H':.55}
    if terrain=='rough':
        return {'difficulty':difficulty,'rough_tile_height_range_H':[.005*difficulty,.05*difficulty],
                'rough_tile_size_H':.3,'rough_grid':[12,10]}
    if terrain=='obstacles':
        return {'difficulty':difficulty,'obstacle_full_height_H':.08*difficulty,
                'obstacle_width_H':.05,'obstacle_positions_H':[1.+.65*i for i in range(4)],
                'obstacle_span_H':2.0}
    return {'difficulty':difficulty,'difficulty_scaled':False}

def normalize_trial_job(job):
    """Accept legacy 9-item jobs and new 10-item jobs with difficulty last."""
    values=tuple(job)
    if len(values)==9: values=values+(1.0,)
    if len(values)!=10: raise ValueError(f'trial job must have 9 or 10 items, got {len(values)}')
    *base_values,difficulty=values
    difficulty=validate_terrain_difficulty(base_values[2],difficulty)
    return (*base_values,difficulty)

RESUME_COMPARE_KEYS=('robots','methods','terrains','seeds','duration_s','command_scale',
                     'body_profile','source_sha256','preflight_sha256')
def resume_compatible(previous,current):
    if float(previous.get('difficulty',1.0))!=float(current['difficulty']): return False
    return all(previous.get(key)==current.get(key) for key in RESUME_COMPARE_KEYS)

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":"))

def _canonical_digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()

def _observation_digest(observation):
    parts = {}
    for key, value in sorted(observation.items()):
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            parts[key] = {"dtype": str(array.dtype), "shape": list(array.shape),
                          "bytes_sha256": hashlib.sha256(array.tobytes()).hexdigest()}
        elif isinstance(value, (bool, int, float)):
            parts[key] = value
        elif key == "joint_names":
            parts[key] = list(value)
    return _canonical_digest(parts)

def _action_digest(command):
    offsets = np.ascontiguousarray(np.asarray(command.offsets, dtype=float))
    return _canonical_digest({
        "dtype": str(offsets.dtype), "shape": list(offsets.shape),
        "bytes_sha256": hashlib.sha256(offsets.tobytes()).hexdigest(),
        "joint_names": list(command.joint_names),
    })

def _read_command(controller):
    """Best-effort read of the command vector actually seen by the controller.

    Returns (vector_or_None, source_attr). The source attribute is recorded so a
    consumer cannot be credited without an observable field.
    """
    branches = [controller]
    for attr in ('walker', 'base', 'reference'):
        obj = getattr(controller, attr, None)
        if obj is not None:
            branches.append(obj)
    for obj in branches:
        for attr in ('applied_command', 'consumed_command', 'last_command',
                     '_command', 'command', 'v_cmd', 'forward_speed'):
            value = getattr(obj, attr, None)
            if value is None:
                continue
            try:
                vector = np.asarray(value, dtype=float).reshape(-1)
            except Exception:
                continue
            if vector.size >= 1 and np.isfinite(vector).all():
                return vector[:3].copy(), f'{type(obj).__name__}.{attr}'
    return None, None


def _read_consumed_command(controller):
    """Read the command written by the controller at its actual computation site.

    Only an explicit ``last_consumed_command`` marker counts. The marker is written inside
    the controller's act/observation path (Playground observation packing, ONNX command
    block, walker gait planning), so a readable setter field alone cannot be credited as
    consumption. Returns (vector_or_None, source_attr).
    """
    branches = [controller]
    for attr in ('walker', 'base', 'reference'):
        obj = getattr(controller, attr, None)
        if obj is not None:
            branches.append(obj)
            nested = getattr(obj, 'walker', None)
            if nested is not None:
                branches.append(nested)
    for obj in branches:
        value = getattr(obj, 'last_consumed_command', None)
        if value is None:
            continue
        try:
            vector = np.asarray(value, dtype=float).reshape(-1)
        except Exception:
            continue
        if vector.size >= 1 and np.isfinite(vector).all():
            return vector[:3].copy(), f'{type(obj).__name__}.last_consumed_command'
    return None, None

def _resource_record(key, role, path):
    from openmotion.model_assets import sha256_file
    path=Path(path).resolve()
    return {"key":key,"role":role,"original_path":str(path),
            "sha256":sha256_file(path),"size":path.stat().st_size}

def _write_model_xml(dest, ident, xml_bytes):
    target=Path(dest)/'models'/f'{ident}__model.xml'
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_name(target.stem+f'.{os.getpid()}.tmp')
    temporary.write_bytes(xml_bytes)
    temporary.replace(target)
    return {"path":str(target.relative_to(dest)),"sha256":digest(target),
            "size":target.stat().st_size,
            "xml_sha256":hashlib.sha256(xml_bytes).hexdigest()}

def json_native(value):
    """Canonical JSON without losing native policy diagnostic arrays."""
    def convert(obj):
        if isinstance(obj,np.ndarray):return obj.tolist()
        if isinstance(obj,np.generic):return obj.item()
        raise TypeError(f'Unsupported metadata type: {type(obj).__name__}')
    return json.loads(json.dumps(value,default=convert,allow_nan=False))

def actual_profile(robot_id,requested):
    return 'catalog' if requested=='playground' and robot_id not in PLAYGROUND_ROBOTS else requested

def preflight_gate(robot_id,method,profile,records):
    """Interface eligibility is distinct from a closed-loop outcome."""
    if method=='playground':
        return 'preflight_pass' if profile=='playground' and robot_id in PLAYGROUND_ROBOTS else 'adapter_invalid'
    if method in ['velstand','alpha_walking']:
        return 'preflight_pass' if profile=='catalog' and robot_id=='microduck' else 'adapter_invalid'
    if method=='agile':
        return 'preflight_pass' if profile=='agile' and robot_id=='unitree_g1' else 'adapter_invalid'
    match=[r for r in records if r['robot']==robot_id and r['body_profile']==profile]
    return match[0]['controller_status'].get(method,'not_checked') if len(match)==1 else 'not_checked'

def trajectory_success(*,full,method,forward_H,max_lateral_H,max_tilt,goal_H):
    """Pure task gate; standing and displaced falls can never pass walking."""
    return bool(full and method!='stand' and forward_H>=goal_H and
                max_lateral_H<=1.0 and max_tilt<.8)

def apply_task_friction(model,mu):
    """Set both participants: MuJoCo max-combination would defeat floor-only μ."""
    model.geom_friction[:,0]=mu
    if model.npair:model.pair_friction[:,:2]=mu

def make_scene(robot, terrain, seed, difficulty=1.0):
    """Append static geometry without changing body/joint/actuator order."""
    difficulty=validate_terrain_difficulty(terrain,difficulty)
    import mujoco
    env=robot.env; original=env.model
    H=max(float(env.profile.standing_qpos[2]),.05)
    # Use actual nominal trunk height, not inferred calf/body origin.
    d=mujoco.MjData(original);d.qpos[:]=env.profile.standing_qpos
    mujoco.mj_forward(original,d)
    H=max(float(d.xpos[env.profile.trunk_body,2]),.05)
    origin=d.xpos[env.profile.trunk_body,:2].copy()
    if getattr(env, "model_xml", None) is not None:
        spec=mujoco.MjSpec.from_string(env.model_xml, assets=env.model_assets or {})
    else:
        spec=mujoco.MjSpec.from_file(str(env.profile.path))
    spec.option.timestep=original.opt.timestep
    from openmotion.sim.terrain_contacts import floor_geom_names,clone_floor_pairs
    floor_names=floor_geom_names(spec)
    mu=.2 if terrain=='slippery' else .8
    # Replace upstream rough/flat ground with a common level start plane.
    # Preserve geom names: native contact sensors / explicit pairs use them.
    for g in spec.worldbody.geoms:
        if g.name in floor_names:
            g.type=mujoco.mjtGeom.mjGEOM_PLANE;g.pos=[0,0,0];g.quat=[1,0,0,0]
            g.size=[0,0,.1];g.hfieldname='';g.meshname=''
            g.friction=[mu,.005,.0001]
    geoms=[]; start=.8*H
    params=terrain_parameters(terrain,difficulty)
    def box(name,pos,size,quat=(1,0,0,0),color=(.45,.52,.59,1)):
        spec.worldbody.add_geom(name=name,type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[origin[0]+pos[0],origin[1]+pos[1],pos[2]],size=size,
            quat=quat,friction=[mu,.005,.0001],rgba=color)
        geoms.append(dict(name=name,pos=pos,size=size,quat=quat))
    if terrain=='ramp':
        a=math.radians(8) if difficulty==1.0 else math.atan(difficulty*math.tan(math.radians(8)))
        length=4*H; thick=.05*H
        box('bench_ramp',[start+length/2,0,length*math.tan(a)/2-thick/math.cos(a)],
            [length/(2*math.cos(a)),2*H,thick],
            [math.cos(a/2),0,-math.sin(a/2),0])
        height=length*math.tan(a)
        box('bench_ramp_exit',[24.8*H,0,height/2],[20*H,2*H,height/2])
        params.update(ramp_angle_rad=a,ramp_angle_deg=math.degrees(a),ramp_length_m=length,
                      ramp_rise_m=height,ramp_thickness_m=thick,ramp_exit_height_m=height)
    elif terrain=='steps':
        riser=.06*H*difficulty
        for i in range(4):
            height=(i+1)*.06*H*difficulty;width=.55*H
            box(f'bench_step_{i}',[start+(i+.5)*width,0,height/2],
                [width/2,2*H,height/2])
        if difficulty==1.0:
            box('bench_steps_exit',[23*H,0,.12*H],[20*H,2*H,.12*H])
            exit_height=.24*H
        else:
            exit_height=.24*H*difficulty
            box('bench_steps_exit',[23*H,0,exit_height/2],[20*H,2*H,exit_height/2])
        params.update(step_riser_heights_m=[(i+1)*.06*H*difficulty for i in range(4)],
                      steps_exit_height_m=exit_height,step_width_m=.55*H)
    elif terrain=='rough':
        rng=np.random.default_rng(seed+47000); tile=.3*H; heights=[]
        for i in range(12):
            for j in range(10):
                height=rng.uniform(.005,.05)*H*difficulty
                heights.append(height)
                box(f'bench_tile_{i}_{j}',[start+(i+.5)*tile,(j-4.5)*tile,height/2],
                    [tile/2,tile/2,height/2],color=(.45+.1*(i%2),.49,.54,1))
        params.update(rough_tile_height_min_m=min(heights),rough_tile_height_max_m=max(heights),
                      rough_tile_height_range_m=[.005*H*difficulty,.05*H*difficulty],
                      rough_tile_size_m=tile,rough_seed=seed)
    elif terrain=='obstacles':
        for i in range(4):
            if difficulty==1.0:
                box(f'bench_bar_{i}',[(1.+.65*i)*H,0,.04*H],[.05*H,2*H,.04*H])
            else:
                full=.08*H*difficulty
                box(f'bench_bar_{i}',[(1.+.65*i)*H,0,full/2],[.05*H,2*H,full/2])
        params.update(obstacle_full_height_m=.08*H*difficulty,obstacle_width_m=.05*H,
                      obstacle_positions_m=[(1.+.65*i)*H for i in range(4)])
    pair_names=clone_floor_pairs(spec,[g['name'] for g in geoms],floor_names=floor_names)
    model=spec.compile()
    assert (model.nq,model.nv,model.nu,model.nbody)==(original.nq,original.nv,original.nu,original.nbody)
    for k in ['jnt_qposadr','jnt_dofadr','actuator_trnid']:
        assert np.array_equal(getattr(model,k),getattr(original,k))
    env.model=model;env.data=mujoco.MjData(model)
    return {'height_m':H,'origin_xy':origin.tolist(),'terrain':terrain,'difficulty':difficulty,
            'terrain_parameters':params,
            'start_m':start,'friction_slide':mu,'geometries':geoms,
            'ground_geom_names':sorted(floor_names),'added_contact_pairs':pair_names}

def ground_height(scene,x,y):
    H=scene['height_m']; dx=x-scene['origin_xy'][0];dy=y-scene['origin_xy'][1]
    if scene['terrain']=='ramp' and abs(dy)<=2*H and .8*H<=dx<=44.8*H:
        angle=float(scene.get('ramp_angle_rad',scene.get('terrain_parameters',{}).get('ramp_angle_rad',math.radians(8))))
        return min(dx-.8*H,4*H)*math.tan(angle)
    if scene['terrain'] in ['steps','rough','obstacles']:
        return max([0.]+[g['pos'][2]+g['size'][2] for g in scene['geometries']
            if abs(dx-g['pos'][0])<=g['size'][0] and abs(dy-g['pos'][1])<=g['size'][1]])
    return 0.

class ShootingMPC:
    """Actual simulator shooting over bounded joint-position residuals.

    Reference: one CPG target, held over a 0.12-s prediction. Every 0.10 s,
    evaluate zero residual plus 11 seeded Gaussian candidates; execute the
    lowest-cost whole target. No state/force averaging; no fake MPC label.
    This is our short-horizon shooting baseline, not a published SRBD MPC.
    """
    def __init__(self,parameters,seed,scene):
        from openmotion.runtime import make_controller
        self.base=make_controller('cpg',**parameters); self.rng=np.random.default_rng(seed+79000)
        self.scene=scene;self.calls=0;self.rollouts=0;self.last=None;self.next_search=-1
    def reset(self,robot):
        import mujoco
        self.robot=robot;self.base.reset(robot);self.d=mujoco.MjData(robot.env.model)
        self.state_spec=mujoco.mjtState.mjSTATE_INTEGRATION
        self.state=np.zeros(mujoco.mj_stateSize(robot.env.model,self.state_spec))
        self.control_diagnostics={'search_calls':0,'candidate_rollouts':0}
    def act(self,obs):
        import mujoco
        from openmotion.runtime import JointCommand
        r=self.robot;e=r.env;m=e.model
        self.base.walker.t=float(obs['t'])
        reference=self.base.act(obs).offsets
        if obs['t']+1e-8<self.next_search:return JointCommand(reference+self.last,r.joint_names)
        mujoco.mj_getState(m,e.data,self.state,self.state_spec)
        qa=e.joint_qpos_adr(); va=e.joint_dof_adr();jid=m.actuator_trnid[:,0]
        lo=np.where(m.jnt_limited[jid],m.jnt_range[jid,0],-np.inf)
        hi=np.where(m.jnt_limited[jid],m.jnt_range[jid,1],np.inf)
        residual=self.rng.normal(0,.035,(12,m.nu));residual[0]=0
        active=np.zeros(m.nu);active[e.profile.leg_actuators]=1;residual*=active
        H=self.scene['height_m']; start=obs['base_pos'].copy();costs=[]
        for dr in residual:
            mujoco.mj_setState(m,self.d,self.state,self.state_spec)
            target=np.clip(r.home+reference+dr,lo,hi)
            for _ in range(max(1,round(.12/m.opt.timestep))):
                if e.is_position_actuated:self.d.ctrl[:]=target
                else:
                    tau=e.kp*(target-self.d.qpos[qa])-e.kd*self.d.qvel[va]
                    self.d.ctrl[:]=tau/m.actuator_gear[:,0]
                    limited=m.actuator_ctrllimited.astype(bool)
                    self.d.ctrl[limited]=np.clip(self.d.ctrl[limited],m.actuator_ctrlrange[limited,0],m.actuator_ctrlrange[limited,1])
                mujoco.mj_step(m,self.d)
            pos=self.d.xpos[e.profile.trunk_body]; R=self.d.xmat[e.profile.trunk_body].reshape(3,3)
            tilt=math.acos(float(np.clip(R[2,2],-1,1)))
            height=(pos[2]-ground_height(self.scene,*pos[:2]))/H
            delta=(pos-start)/H
            cost=10*tilt**2+5*(height-1)**2+2*delta[1]**2-3*delta[0]+.02*float(dr@dr)
            if not np.isfinite(cost) or tilt>1 or height<.45:cost=1e6
            costs.append(cost)
        best=int(np.argmin(costs));self.last=residual[best];self.next_search=float(obs['t'])+.1
        self.calls+=1;self.rollouts+=len(residual)
        self.control_diagnostics={'search_calls':self.calls,'candidate_rollouts':self.rollouts,'last_cost':float(costs[best])}
        return JointCommand(reference+self.last,r.joint_names)

def controller_for(method,robot,scene,seed,speed_ratio,*,recipe=None,resources=None):
    from openmotion.runtime import make_controller
    H=scene['height_m']; speed=speed_ratio*math.sqrt(9.81*H)
    p={'period':float(os.environ.get('OPENMOTION_DCM_PERIOD',.7)),
       'duty':float(os.environ.get('OPENMOTION_DCM_DUTY',.65)),
       'step_length':float(os.environ.get('OPENMOTION_DCM_STEP_LENGTH',.18*H)),
       'step_height':float(os.environ.get('OPENMOTION_DCM_STEP_HEIGHT',.08*H)),
       'forward_speed':speed,'static_mode':len(robot.env.profile.feet)==2,
       'balance_sign':1.0,
       'k_body':float(os.environ.get('OPENMOTION_DCM_K_BODY',.5)),
       'lateral_shift_rel':float(os.environ.get('OPENMOTION_DCM_LATERAL_SHIFT_REL',.25))}
    if method in ['velstand','alpha_walking']:
        if robot.name!='microduck':raise ValueError('Checkpoint is MicroDuck-specific; no cross-body retargeting supplied')
        if recipe is not None:
            if recipe.get('kind')!='onnx':
                raise ValueError(f'Unsupported frozen controller recipe {recipe.get("kind")!r}')
            key=recipe.get('weights_key')
            weight=(resources or {}).get(key)
            if weight is None or not Path(weight).is_file():
                raise FileNotFoundError(f'missing ONNX weights binding {key}')
            spec={**recipe['policy_contract'],'model':str(weight)}
        else:
            import yaml
            spec=yaml.safe_load((ROOT/'examples/general/microduck_onnx.yaml').read_text())
            spec['model']=str(ROOT/f'checkpoints/microduck-policies/{method}.onnx')
            spec['control_hz']=100;spec['action_scale']=.9
            spec['initial_command']=[speed]+[0.]*12
        return make_controller('onnx',spec=spec),speed
    if method=='playground':
        from openmotion.policies.playground import PlaygroundController
        return PlaygroundController(robot.name,command=[speed,0,0],root=ROOT),speed
    if method=='agile':
        from openmotion.policies.agile import AgileController
        return AgileController(forward_speed=speed),speed
    if method=='kinematic_qp':
        from openmotion.control.kinematic_qp import KinematicQPController
        return KinematicQPController(**p),speed
    if method=='shooting_mpc':return ShootingMPC(p,seed,scene),speed
    return make_controller(method,**p),speed

def trial(job, replay_context=None, task_spec=None):
    import mujoco
    from openmotion.runtime import RobotSession,resolve_model
    from openmotion.model_assets import capture_xml_model,semantic_model_sha256
    robot_id,method,terrain,seed,duration,outdir,speed_ratio,body_profile,eligibility,difficulty=normalize_trial_job(job)
    replay_context=replay_context or {}
    expected=replay_context.get('expected')
    resources=dict(replay_context.get('resources') or {})
    replay=expected is not None
    ident=f'{robot_id}__{method}__{terrain}__s{seed}'+(f'__d{difficulty:g}' if difficulty!=1.0 else '')
    if task_spec and task_spec.get('task_id'):ident+=f'__{task_spec["task_id"]}'
    dest=Path(outdir);file=dest/'runs'/f'{ident}.json'
    if file.exists():
        cached=json.loads(file.read_text())
        if float(cached.get('difficulty',1.0))!=difficulty:
            raise ValueError('Refusing cached trial with incompatible difficulty')
        return cached
    row={'id':ident,'robot':robot_id,'method':method,'terrain':terrain,'seed':seed,
         'status':'error','success':None,'duration_requested_s':duration,
         'command_froude':speed_ratio,'body_profile':actual_profile(robot_id,body_profile),
         'preflight_status':eligibility,'difficulty':difficulty,
         'terrain_parameters':terrain_parameters(terrain,difficulty)}
    if task_spec:row['champion_task']=task_spec.get('task_id')
    tic=time.perf_counter()
    if eligibility not in ['preflight_pass','diagnostic_unchecked']:
        row.update(status=eligibility,wall_s=0.,error='Excluded by frozen interface preflight; no simulation outcome')
        temporary=file.with_suffix('.tmp');temporary.write_text(json.dumps(row,indent=2),encoding='utf8');temporary.replace(file)
        return row
    try:
        setup=None;controller_resources=[];controller_recipe=None
        if replay:
            model_xml=replay_context['model_xml']
            model_assets=replay_context['model_assets']
            model_record=expected['model_xml']
            deployment_resources=model_record['resources']
            path=expected['model_path']
            controller_recipe=expected.get('controller_recipe')
            if body_profile=='playground' and robot_id in PLAYGROUND_ROBOTS:
                from openmotion.policies.playground import PlaygroundController
                setup=PlaygroundController(robot_id,root=ROOT,resources=resources,
                    deployment_xml=model_xml,deployment_resources=deployment_resources)
            elif body_profile=='agile':
                if robot_id!='unitree_g1':raise ValueError('AGILE body profile is only defined for G1')
                from openmotion.policies.agile import AgileController
                setup=AgileController(resources=resources,deployment_xml=model_xml,
                    deployment_resources=deployment_resources)
            replay_model=_write_model_xml(dest,ident,model_xml.encode('utf-8'))
            replay_model['resources']=expected['model_xml']['resources']
            row['model_xml']=replay_model
        else:
            if body_profile=='playground' and robot_id in PLAYGROUND_ROBOTS:
                from openmotion.policies.playground import PlaygroundController
                setup=PlaygroundController(robot_id,root=ROOT)
                path=setup.model_path(robot_id,root=ROOT)
                model_xml_bytes=setup.deployment_xml_bytes()
                model_xml=model_xml_bytes.decode('utf-8')
                model_assets={}
                deployment_resources=list(setup.provenance['deployment_resources'])
                controller_resources=list(deployment_resources)
            elif body_profile=='agile':
                if robot_id!='unitree_g1':raise ValueError('AGILE body profile is only defined for G1')
                from openmotion.policies.agile import AgileController
                setup=AgileController();path=setup.model_path()
                capture=capture_xml_model(path,key_prefix='agile:model')
                model_xml=capture['xml'];model_assets=capture['assets']
                deployment_resources=capture['resources']
                bundle=setup._bundle_dir()
                controller_resources=[
                    _resource_record('agile:weights','policy_weights',setup.onnx_path()),
                    _resource_record('agile:metadata','policy_metadata',bundle/f'{setup.BUNDLE}.yaml'),
                    _resource_record('agile:state','policy_state',bundle/f'{setup.BUNDLE}_initial_values.safetensors'),
                ]
            else:
                if robot_id=='agility_cassie':
                    from openmotion.policies.native_cassie import NativeCassieController
                    path=NativeCassieController(root=ROOT).model_path
                else:
                    path=resolve_model(robot_id,root=ROOT)
                capture=capture_xml_model(path,key_prefix='model')
                model_xml=capture['xml'];model_assets=capture['assets']
                deployment_resources=capture['resources']
            model_record=_write_model_xml(dest,ident,model_xml.encode('utf-8'))
            model_record['resources']=deployment_resources
            row['model_xml']=model_record
        row['model_path']=str(path)
        if body_profile=='agile':
            from openmotion.policies.agile import AgileRobotSession
            robot=AgileRobotSession(path,name=robot_id,dt=.002,settle_time=0.,
                                    model_xml=model_xml,model_assets=model_assets)
        else:
            session_dt=CLASSICAL_CONTROL_DT_S if method in CLASSICAL else .005
            settle_time=float((task_spec or {}).get('settle_time_s', 0.0))
            robot=RobotSession(path,name=robot_id,dt=session_dt,settle_time=settle_time,
                               model_xml=model_xml,model_assets=model_assets)
        if setup is not None:setup.configure_robot(robot)
        scene=make_scene(robot,terrain,seed,difficulty)
        if setup is not None:setup.configure_robot(robot)
        apply_task_friction(robot.env.model,scene['friction_slide'])
        obs=robot.reset(seed=seed,joint_noise_std=.005)
        from openmotion.sim.terrain_contacts import raise_spawn_to_clearance
        spawn_adaptation=raise_spawn_to_clearance(robot,clearance=.002)
        obs=robot.observe()
        initial_state=robot.env.data.qpos.copy()
        initial_qvel=np.array(robot.env.data.qvel,dtype=float).copy()
        initial_act=np.array(getattr(robot.env.data,'act',np.zeros(0)),dtype=float).copy()
        initial_time_s=float(robot.env.data.time)
        initial_observation_sha=_observation_digest(obs)
        reset_sha=hashlib.sha256(initial_state.tobytes()).hexdigest()
        scene_sha=_canonical_digest(scene)
        semantic_model=semantic_model_sha256(robot.env.model)
        if replay:
            if scene_sha!=expected.get('scene_sha256'):
                raise ValueError('Reconstructed terrain scene differs from frozen evidence')
            if semantic_model!=expected.get('semantic_model_sha256'):
                raise ValueError('Reconstructed compiled model physics/assets differ from frozen evidence')
            if reset_sha!=expected.get('reset_qpos_sha256'):
                raise ValueError('Seeded reset qpos differs from frozen evidence')
            if initial_observation_sha!=expected.get('initial_observation_sha256'):
                raise ValueError('Initial observation differs from frozen evidence')
        command=speed_ratio*math.sqrt(9.81*scene['height_m'])
        if method=='playground' and body_profile=='playground':
            ctrl=setup;ctrl.set_command([command,0,0])
            provenance=getattr(ctrl,'provenance',{})
            if provenance.get('checkpoint_path'):
                controller_resources=[_resource_record(
                    f'playground:{robot_id}:weights','policy_weights',
                    provenance['checkpoint_path'])]
        elif method=='agile' and body_profile=='agile':
            ctrl=setup;ctrl.command[0,:3]=[command,0,0]
        else:ctrl,command=controller_for(method,robot,scene,seed,speed_ratio,
            recipe=controller_recipe,resources=resources)
        # Bind declared resource bytes to the controller's actual loaded provenance before
        # any simulator step. Replay requires explicit bindings rather than original paths.
        from openmotion.runtime import apply_controller_resources
        controller_resource_binding=apply_controller_resources(
            ctrl, resources, require_bound=replay, allow_extra=replay)
        row['controller_resource_binding']=controller_resource_binding
        ctrl.reset(robot)
        if not np.array_equal(initial_state,robot.env.data.qpos):
            raise ValueError('Controller reset changed seeded simulator state')
        if controller_recipe is None:
            if method in ['velstand','alpha_walking']:
                provenance=getattr(ctrl,'provenance',{})
                contract=provenance.get('policy_contract')
                if not isinstance(contract,dict) or not provenance.get('policy_contract_sha256'):
                    raise ValueError('ONNX controller did not expose a frozen policy contract')
                controller_recipe={
                    'kind':'onnx','weights_key':'policy:weights',
                    'policy_contract':contract,
                    'policy_contract_sha256':provenance['policy_contract_sha256'],
                }
                controller_resources=[_resource_record('policy:weights','policy_weights',
                    provenance['model_path'])]
            elif body_profile=='playground' and method=='playground':
                controller_recipe={'kind':'playground','robot_key':robot_id}
            elif body_profile=='agile' and method=='agile':
                controller_recipe={'kind':'agile','robot_key':robot_id}
            else:
                controller_recipe={'kind':'classical','method':method}
        if not replay:
            row['controller_recipe']=controller_recipe
            row['controller_resources']=controller_resources
            combined={}
            for item in list(deployment_resources)+list(controller_resources):
                previous=combined.get(item['key'])
                if previous is not None and (previous['sha256']!=item['sha256'] or
                                             previous['role']!=item['role']):
                    raise ValueError(f'conflicting resources for key {item["key"]}')
                combined[item['key']]=item
            row['resources']=list(combined.values())
        else:
            row['controller_recipe']=controller_recipe
            row['controller_resources']=expected.get('controller_resources') or []
            row['resources']=expected['resources']
        protocol={'robot':robot_id,'method':method,'terrain':terrain,'seed':seed,
                  'duration_s':duration,'command_froude':speed_ratio,
                  'body_profile':actual_profile(robot_id,body_profile),'difficulty':difficulty,
                  'joint_noise_std':.005,'settle_time_s':float((task_spec or {}).get('settle_time_s',0.0)),'physics_dt_s':float(robot.env.model.opt.timestep),
                  'control_dt_s':float(robot.dt),'scene_sha256':scene_sha,
                  'semantic_model_sha256':semantic_model,'reset_qpos_sha256':reset_sha,
                  'initial_observation_sha256':initial_observation_sha}
        row.update(scene_sha256=scene_sha,semantic_model_sha256=semantic_model,
                   initial_observation_sha256=initial_observation_sha,
                   reset_qpos_sha256=reset_sha,protocol=protocol,
                   protocol_sha256=_canonical_digest(protocol))
        if replay and row['protocol_sha256']!=expected.get('protocol_sha256'):
            raise ValueError('Runtime protocol/scene/reset identity differs from frozen evidence')
        # Bound generic IK compute; same 8 iterations for all shared-IK methods.
        reference=getattr(ctrl,'walker',getattr(ctrl,'reference',None))
        if reference is not None:
            for ik in getattr(reference,'ik',[]):ik.iters=8
        e=robot.env;H=scene['height_m'];t0=obs['base_pos'].copy()
        initialyaw=math.atan2(e.data.xmat[e.profile.trunk_body].reshape(3,3)[1,0],e.data.xmat[e.profile.trunk_body].reshape(3,3)[0,0])
        if abs(initialyaw)>.05:raise ValueError('World +x track requires initial trunk yaw within .05 rad')
        times=[];states=[];actions=[];tilts=[];heights=[];vels=[];energies=[];control_ms=[];positions=[];wrenches=[];command_scales=[]
        command_requested=[];command_applied=[];command_consumed=[];command_sources=[]
        # Optional time-varying command/push schedule for the champion benchmark
        # (task_spec=None preserves the frozen native protocol exactly).
        schedule=(task_spec or {}).get('command_schedule')
        pushes=(task_spec or {}).get('pushes')
        initial_scale=schedule[0][2] if schedule else 1.0
        def current_scale(t):
            if not schedule:return 1.0
            for a,b,s in schedule:
                if a<=t<b:return float(s)
            return float(schedule[-1][2] if t>=schedule[-1][1] else initial_scale)
        def update_speed(obj):
            branch=getattr(obj,'walker',None) or getattr(obj,'base',None)
            if branch is not None:
                if hasattr(branch,'walker') or hasattr(branch,'base'):
                    update_speed(branch);return
                if hasattr(branch,'v_cmd'):branch.v_cmd[0]=command*current_scale(obs['t']);return
                if hasattr(branch,'forward_speed'):branch.forward_speed=command*current_scale(obs['t']);return
            if hasattr(obj,'v_cmd'):obj.v_cmd[0]=command*current_scale(obs['t'])
            elif hasattr(obj,'forward_speed'):obj.forward_speed=command*current_scale(obs['t'])
        forbidden={e.profile.trunk_body}
        for bid in range(e.model.nbody):
            name=mujoco.mj_id2name(e.model,mujoco.mjtObj.mjOBJ_BODY,bid) or ''
            if 'head' in name.lower():forbidden.add(bid)
        forbidden_contacts=0
        from openmotion.experiments import compiled_model_sha256
        model_hash=compiled_model_sha256(robot)
        dt=robot.dt;stride=round(.02/dt)
        assert np.isclose(stride*dt,.02)
        fell=False;fall_reason=None;command_obj=None;steps=round(duration/dt)
        yaw_command=float(os.environ.get('OPENMOTION_COMMON_YAW_RATE','0.0'))
        heading_gain=float((task_spec or {}).get(
            'heading_gain', os.environ.get('OPENMOTION_HEADING_GAIN','0.0')))
        qw,qx,qy,qz=e.data.qpos[3:7]
        yaw0=math.atan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
        impulse_applied=False;terrain_reached=False;first_action_checked=False
        _wrap=lambda a: (a+math.pi)%(2*math.pi)-math.pi
        foot_positions=[];foot_contacts=[];qvels=[]
        for k in range(steps):
            yaw_cmd=yaw_command
            if heading_gain:
                qw,qx,qy,qz=e.data.qpos[3:7]
                yaw_now=math.atan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
                yaw_cmd=float(np.clip(yaw_command-heading_gain*_wrap(yaw_now-yaw0),-.3,.3))
            # Learned adapter maintains its own exact 100-Hz clock.
            if schedule:
                scale_now=current_scale(obs['t'])
                if method=='playground':ctrl.set_command([command*scale_now,0,yaw_cmd])
                elif method=='agile':ctrl.command[0,:3]=[command*scale_now,0,0]
                else:update_speed(ctrl)
            if method in LEARNED or k%stride==0:
                ctime=time.perf_counter()
                if method not in LEARNED and hasattr(ctrl,'walker'):
                    ctrl.walker.t=float(obs['t'])
                command_obj=ctrl.act(obs)
                control_ms.append((time.perf_counter()-ctime)*1000)
            if not first_action_checked:
                first_action_sha=_action_digest(command_obj)
                if replay and first_action_sha!=expected.get('first_action_sha256'):
                    raise ValueError('First policy action differs from frozen evidence before stepping')
                row['first_action_sha256']=first_action_sha
                first_action_checked=True
            e.data.xfrc_applied[:]=0
            if pushes:
                for push_t0,push_dur,axis,delta_v in pushes:
                    if push_t0<=obs['t']<push_t0+push_dur:
                        e.data.xfrc_applied[e.profile.trunk_body,axis]=e.profile.total_mass*delta_v/push_dur
                        impulse_applied=True
            elif terrain=='push' and 2.5<=obs['t']<2.62:
                delta_v=.2*math.sqrt(9.81*H)
                e.data.xfrc_applied[e.profile.trunk_body,1]=e.profile.total_mass*delta_v/.12
                impulse_applied=True
            command_scales.append(current_scale(obs['t']))
            scale_now=current_scale(obs['t'])
            requested_vec=np.array([command*scale_now,0.0,yaw_cmd if method=='playground' else 0.0])
            applied_vec,command_source=_read_command(ctrl)
            consumed_vec,consumed_source=_read_consumed_command(ctrl)
            command_requested.append(requested_vec)
            command_applied.append(applied_vec if applied_vec is not None else np.full(3,np.nan))
            command_consumed.append(consumed_vec if consumed_vec is not None else np.full(3,np.nan))
            command_sources.append(
                f'applied:{command_source or "none"};consumed:{consumed_source or "none"}')
            obs=robot.step(command_obj)
            robot.assert_clock()
            pos=obs['base_pos'];R=e.data.xmat[e.profile.trunk_body].reshape(3,3)
            tilt=math.acos(float(np.clip(R[2,2],-1,1)))
            foot_positions.append(e.data.xpos[np.asarray(e.profile.feet,dtype=int)].copy())
            foot_contact_flags=np.zeros(len(e.profile.feet),dtype=bool)
            foot_body_ids={int(f):i for i,f in enumerate(e.profile.feet)}
            for con in e.data.contact:
                if con.dist>0:continue
                b1=int(e.model.geom_bodyid[con.geom1]);b2=int(e.model.geom_bodyid[con.geom2])
                if b1 in foot_body_ids and b2==0:foot_contact_flags[foot_body_ids[b1]]=True
                if b2 in foot_body_ids and b1==0:foot_contact_flags[foot_body_ids[b2]]=True
            foot_contacts.append(foot_contact_flags.copy())
            clearance=pos[2]-ground_height(scene,*pos[:2])
            vel=e.base_velocity()
            work=np.sum(np.abs(e.data.actuator_force*e.data.actuator_velocity))*dt
            times.append(float(obs['t']));states.append(e.data.qpos.copy());qvels.append(e.data.qvel.copy());actions.append(command_obj.offsets.copy())
            tilts.append(tilt);heights.append(clearance);vels.append(vel.copy());energies.append(work)
            positions.append(pos.copy());wrenches.append(e.data.xfrc_applied[e.profile.trunk_body].copy())
            bad_contact=False
            for con in e.data.contact:
                b1=int(e.model.geom_bodyid[con.geom1]);b2=int(e.model.geom_bodyid[con.geom2])
                if con.dist<=0 and ((b1 in forbidden and b2==0) or (b2 in forbidden and b1==0)):
                    forbidden_contacts+=1;bad_contact=True
            terrain_reached|=pos[0]-t0[0]>=scene['start_m']
            if not np.isfinite(e.data.qpos).all():raise FloatingPointError('Non-finite qpos')
            if clearance<.45*H or tilt>1. or bad_contact:
                fell=True;fall_reason='forbidden_contact' if bad_contact else ('height' if clearance<.45*H else 'tilt');break
        delta=obs['base_pos']-t0
        full=not fell and len(times)==steps
        norm_forward=float(delta[0]/H);norm_lateral=float(delta[1]/H)
        # The endpoint is beyond the final obstacle, not midway up a stair.
        goal_H={'ramp':5.,'steps':3.3,'rough':4.7,'obstacles':3.3}.get(terrain,2.)
        lateral_series=(np.asarray(positions)[:,1]-t0[1])/H
        max_lateral_H=float(np.max(np.abs(lateral_series)))
        # A standing controller can have balance survival, never locomotion success.
        success=trajectory_success(full=full,method=method,forward_H=norm_forward,
            max_lateral_H=max_lateral_H,max_tilt=max(tilts),goal_H=goal_H)
        rmse=float(np.sqrt(np.mean((np.array(vels)[:,0]-command)**2)))
        terminal_qpos=np.array(e.data.qpos,dtype=float).copy()
        terminal_qvel=np.array(e.data.qvel,dtype=float).copy()
        terminal_time_s=float(e.data.time)
        episode_physical_elapsed_s=float(robot.physical_elapsed_s)
        episode_clock_contract=robot.clock_state()
        episode_time_origin_s=float(robot.env.time_origin)
        auto_reset_record={}
        if task_spec and task_spec.get('auto_reset') and fell:
            # Record the pre-reset terminal state, then perform the explicit auto-reset.
            pre_qpos=np.array(e.data.qpos,dtype=float).copy()
            pre_qvel=np.array(e.data.qvel,dtype=float).copy()
            pre_time=float(e.data.time)
            robot.reset(seed=int(seed)+1)
            auto_reset_record={
                'performed':True,'pre_qpos_sha256':hashlib.sha256(pre_qpos.tobytes()).hexdigest(),
                'pre_qvel_sha256':hashlib.sha256(pre_qvel.tobytes()).hexdigest(),
                'pre_time_s':pre_time,
                'pre_physical_elapsed_s':episode_physical_elapsed_s,
                'pre_time_origin_s':episode_time_origin_s,
                'pre_clock_contract':episode_clock_contract,
                'post_qpos_sha256':hashlib.sha256(np.asarray(e.data.qpos,dtype=float).tobytes()).hexdigest(),
                'post_time_origin_s':float(robot.env.time_origin),
                'post_physical_elapsed_s':float(robot.physical_elapsed_s)}
        command_requested_arr=np.asarray(command_requested,dtype=float)
        command_applied_arr=np.asarray(command_applied,dtype=float)
        command_consumed_arr=np.asarray(command_consumed,dtype=float)
        max_lag=int((task_spec or {}).get('command_max_lag_steps',0))
        if (command_consumed_arr.shape == command_applied_arr.shape
                and command_consumed_arr.size and command_consumed_arr.shape[1] >= 3):
            lag_residuals=[]
            lag_choices=[]
            for index in range(len(command_consumed_arr)):
                best=None; best_lag=None
                for lag in range(max_lag+1):
                    source=index-lag
                    if source < 0:
                        continue
                    residual=float(np.max(np.abs(command_consumed_arr[index,:3]
                                              - command_applied_arr[source,:3])))
                    if np.isfinite(residual) and (best is None or residual < best):
                        best=residual; best_lag=lag
                lag_residuals.append(best if best is not None else float('nan'))
                lag_choices.append(best_lag)
            finite_residual=bool(np.isfinite(lag_residuals).all())
            command_consumption_residual=(float(np.max(lag_residuals))
                                          if finite_residual and lag_residuals else None)
            valid_choices=[v for v in lag_choices if v is not None]
            command_consumption_lag_used=(int(np.max(valid_choices)) if valid_choices else None)
            command_consumption_consistent=bool(
                finite_residual and command_consumption_residual <= 1e-6)
        else:
            command_consumption_residual = None
            command_consumption_lag_used = None
            command_consumption_consistent = False
        consumed_verified=bool(len(command_consumed_arr) and
                               np.isfinite(command_consumed_arr).all()
                               and command_consumption_consistent)
        if (command_requested_arr.shape == command_applied_arr.shape
                and command_requested_arr.size and command_requested_arr.shape[1] >= 3):
            request_residual=float(np.max(np.abs(
                command_requested_arr[:, :3] - command_applied_arr[:, :3])))
            request_consistent=bool(np.isfinite(request_residual) and request_residual <= 1e-6)
        else:
            request_residual=None
            request_consistent=False
        # A setter that ignores the request while the consumer reads the same constant
        # would pass an applied/consumed-only check. Require both links of the chain.
        consumed_verified=bool(consumed_verified and request_consistent)
        trace_nonfinite=not (np.isfinite(np.asarray(states,dtype=float)).all()
                             and np.isfinite(terminal_qpos).all()
                             and np.isfinite(terminal_qvel).all())
        if trace_nonfinite:
            success=False
            if not fall_reason: fall_reason='nonfinite_trace'
        trace=dest/'traces'/f'{ident}.npz'
        np.savez_compressed(trace,time_s=times,qpos=states,qvel=np.asarray(qvels,dtype=float),base_pos=positions,action_offset=actions,tilt=tilts,clearance_m=heights,velocity_world=vels,work_J=energies,external_wrench=wrenches,
            foot_positions=np.asarray(foot_positions,dtype=float),
            foot_contacts=np.asarray(foot_contacts,dtype=bool),
            initial_qpos=initial_state,initial_qvel=initial_qvel,initial_act=initial_act,initial_time_s=initial_time_s,
            terminal_qpos=terminal_qpos,terminal_qvel=terminal_qvel,terminal_time_s=terminal_time_s,
            command_scale=np.asarray(command_scales,dtype=float),
            command_requested=command_requested_arr,command_applied=command_applied_arr,
            command_consumed=command_consumed_arr,
            command_source=np.asarray(command_sources,dtype=str))
        row.update(status='error' if trace_nonfinite else 'completed',success=success,full_horizon=full,fell=fell,fall_reason=fall_reason,
          forward_m=float(delta[0]),lateral_m=float(delta[1]),forward_heights=norm_forward,
          lateral_heights=norm_lateral,max_lateral_heights=max_lateral_H,lateral_rms_heights=float(np.sqrt(np.mean(lateral_series**2))),forbidden_contacts=forbidden_contacts,
          survived_s=times[-1],control_dt_s=dt,physics_dt_s=e.model.opt.timestep,
          time_origin_s=episode_time_origin_s,
          physical_elapsed_s=episode_physical_elapsed_s,
          initial_time_s=initial_time_s,
          initial_qvel_sha256=hashlib.sha256(initial_qvel.tobytes()).hexdigest(),
          initial_act_sha256=hashlib.sha256(initial_act.tobytes()).hexdigest(),
          terminal_qpos_sha256=hashlib.sha256(terminal_qpos.tobytes()).hexdigest(),
          terminal_qvel_sha256=hashlib.sha256(terminal_qvel.tobytes()).hexdigest(),
          terminal_time_s=terminal_time_s,
          trace_nonfinite=bool(trace_nonfinite),
          command_consumed_verified=consumed_verified,
          command_request_consistent=request_consistent,
          command_request_residual=request_residual,
          command_consumption_consistent=command_consumption_consistent,
          command_consumption_residual=command_consumption_residual,
          command_consumption_lag_steps=command_consumption_lag_used,
          command_max_lag_steps=max_lag,
          settle_time_s=float((task_spec or {}).get('settle_time_s',0.0)),
          auto_reset=auto_reset_record,
          command_trace_sha256=_canonical_digest({'requested':command_requested_arr.tolist(),
                                                   'applied':np.nan_to_num(command_applied_arr).tolist(),
                                                   'consumed':np.nan_to_num(command_consumed_arr).tolist()}),
          clock_contract=episode_clock_contract,
          post_reset_clock=(robot.clock_state() if auto_reset_record else None),
          max_tilt_rad=max(tilts),height_m=H,
          command_mps=command,goal_heights=goal_H,tracking_rmse_mps=rmse,tracking_rmse_normalized=rmse/max(command,1e-8),
          abs_joint_work_J=float(sum(energies)),work_per_weight_height=float(sum(energies)/(e.profile.total_mass*9.81*H)),
          mean_control_ms=float(np.mean(control_ms)),p95_control_ms=float(np.percentile(control_ms,95)),
          terrain_reached=bool(terrain_reached),push_applied=impulse_applied,initial_yaw_rad=initialyaw,
          scene=scene,terrain_parameters=scene['terrain_parameters'],spawn_adaptation=spawn_adaptation,model_path=str(path),compiled_model_sha256=model_hash,trace=str(trace.relative_to(dest)),trace_sha256=digest(trace),
          joint_names=list(robot.joint_names),home=robot.home.tolist(),actuator_contract=robot.actuator_contract,
          controller_diagnostics=getattr(ctrl,'control_diagnostics',getattr(ctrl,'diagnostics',{})) or {'qp_solves':getattr(ctrl,'solve_count',None),'last_qp_info':getattr(ctrl,'last_qp_info',None),'inference_count':getattr(ctrl,'inference_count',None),'last_policy_info':getattr(ctrl,'last_policy_info',None)},
          controller_provenance=getattr(ctrl,'provenance',{'controller_key':method,'implementation':'OpenMotion baseline; source in manifest'}))
        if replay:
            row['replay_verification']={
                'resources':{key:digest(value) for key,value in sorted(resources.items())},
                'scene_sha256':scene_sha,'semantic_model_sha256':semantic_model,
                'reset_qpos_sha256':reset_sha,'initial_observation_sha256':initial_observation_sha,
                'first_action_sha256':row.get('first_action_sha256'),
                'protocol_sha256':row['protocol_sha256'],
                'checks':'explicit bytes, compiled physics/assets, terrain scene, reset, initial observation, first action',
            }
        if seed==1000 or seed==10:
            scene_file=dest/'models'/(f'{robot_id}__{method}__{terrain}__s{seed}'
                +(f'__d{difficulty:g}' if difficulty!=1.0 else '')
                +f'__{actual_profile(robot_id,body_profile)}.mjb')
            if not scene_file.exists():
                temp_model=scene_file.with_name(scene_file.stem+f'.{os.getpid()}.tmp')
                mujoco.mj_saveModel(e.model,str(temp_model));temp_model.replace(scene_file)
            row['scene_model']={'path':str(scene_file.relative_to(dest)),
                                'sha256':digest(scene_file),'size':scene_file.stat().st_size}
    except Exception as ex:
        row.update(status='error',success=None,error=f'{type(ex).__name__}: {ex}',error_traceback=traceback.format_exc())
    row['wall_s']=time.perf_counter()-tic
    row=json_native(row)
    temporary=file.with_suffix('.tmp');temporary.write_text(json.dumps(row,indent=2,allow_nan=False),encoding='utf8');temporary.replace(file)
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--robots',required=True)
    p.add_argument('--methods',default='stand,cpg,raibert,dcm');p.add_argument('--terrains',default='flat')
    p.add_argument('--seeds',default='1000,1001,1002,1003,1004');p.add_argument('--duration',type=float,default=12.)
    p.add_argument('--command-scale',type=float,default=.2,help='Dimensionless forward speed v/sqrt(gH)')
    p.add_argument('--body-profile',choices=['catalog','playground','agile'],default='playground')
    p.add_argument('--difficulty',type=float,default=1.0,
                   help='Terrain amplitude scale in (0,3]; non-default supports ramp,steps,rough,obstacles')
    p.add_argument('--preflight',help='Frozen interface preflight JSON; required for production datasets')
    p.add_argument('--workers',type=int,default=12);a=p.parse_args()
    difficulty=validate_difficulty(a.difficulty)
    robots=a.robots.split(',');methods=a.methods.split(',');terrains=a.terrains.split(',');seeds=list(map(int,a.seeds.split(',')))
    assert set(methods)<=set(METHODS) and set(terrains)<=set(TERRAINS)
    for terrain in terrains:validate_terrain_difficulty(terrain,difficulty)
    out=Path(a.output).resolve()
    for d in ['runs','traces','models']: (out/d).mkdir(parents=True,exist_ok=True)
    production=out.name.startswith(('matched_','agile_terrain'))
    if production and not a.preflight:raise ValueError('Production requires --preflight')
    preflight=json.loads(Path(a.preflight).read_text()) if a.preflight else {'rows':[]}
    jobs=[(r,m,t,s,a.duration,str(out),a.command_scale,a.body_profile,
        preflight_gate(r,m,actual_profile(r,a.body_profile),preflight['rows']) if a.preflight else 'diagnostic_unchecked',difficulty)
        for r in robots for m in methods for t in terrains for s in seeds
        if (m not in ['velstand','alpha_walking'] or r=='microduck') and (m!='playground' or r in PLAYGROUND_ROBOTS) and (m!='agile' or r=='unitree_g1')]
    manifest={'schema':4,'role':'production' if production else 'diagnostic','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
      'robots':robots,'methods':methods,'terrains':terrains,'seeds':seeds,'duration_s':a.duration,'command_scale':a.command_scale,
      'body_profile':a.body_profile,'difficulty':difficulty,'terrain_parameters':{t:terrain_parameters(t,difficulty) for t in terrains},'requests':len(jobs),
      'preflight_sha256':digest(a.preflight) if a.preflight else None,
      'source_sha256':{str(f.relative_to(ROOT)):digest(f) for f in (ROOT/'openmotion').rglob('*.py')},
      'protocol':{'physics_control_dt':.002 if a.body_profile=='agile' else .005,'classical_hz':50,'microduck_onnx_hz':100,'playground_hz':50,'noise_std_rad':.005,'settle_time_s':0,
       'command_froude':a.command_scale,'velocity_definition':'v = command_scale * sqrt(g * H); identical command across methods for each body','goal_heights':{'flat':2.,'slippery':2.,'push':2.,'ramp':5.,'steps':3.3,'rough':4.7,'obstacles':3.3},'max_lateral_heights':1.,'success_max_tilt_rad':.8,
       'fall_clearance_fraction':.45,'fall_tilt_rad':1.,'H':'nominal trunk height above z=0 ground','friction':.8,'slippery_friction':.2,
       'ramp_degrees':8,'step_height_H':.06,'rough_max_height_H':.05,'push_delta_v':'.2 sqrt(g H), y axis at 2.5s for .12s',
       'friction_combination':'both robot and terrain sliding coefficients, including explicit pairs, are set to task mu',
       'spawn_adaptation':'after seeded reset, root-z-only deterministic clearance correction to .002m from actual world contacts; per-trial lift logged',
       'position_information':'simulator state for classical/search; proprioception only for ONNX; all receive no terrain height map except shooting cost fall-clearance calculation',
       'failures':'interface errors distinct from executed failures; all requested combinations retained; learned checkpoints robot-specific'}}
    manifest_path=out/'manifest.json'
    if manifest_path.exists():
        prev=json.loads(manifest_path.read_text());assert resume_compatible(prev,manifest), 'Refusing incompatible resume'
    else:
        manifest['git_head']=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True).stdout.strip()
        manifest['git_dirty']=bool(subprocess.run(['git','status','--porcelain'],cwd=ROOT,capture_output=True,text=True).stdout.strip())
        manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf8')
        if a.preflight:(out/'preflight.json').write_bytes(Path(a.preflight).read_bytes())
        with zipfile.ZipFile(out/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
            for f in (ROOT/'openmotion').rglob('*.py'):archive.write(f,f.relative_to(ROOT))
    results=[];tic=time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(trial,j):j for j in jobs}
        for future in cf.as_completed(futures):
            row=future.result();results.append(row)
            print(f"{len(results)}/{len(jobs)} {row['id']} {row['status']} success={row['success']} wall={row['wall_s']:.1f}",flush=True)
    results.sort(key=lambda x:x['id']);(out/'runs.jsonl').write_text(''.join(json.dumps(x,allow_nan=False)+chr(10) for x in results))
    print(json.dumps({'requests':len(results),'completed':sum(r['status']=='completed' for r in results),'success':sum(r['success'] is True for r in results),'wall_s':time.perf_counter()-tic}),flush=True)

if __name__=='__main__':main()

