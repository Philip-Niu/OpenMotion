"""Frozen difficulty=1 geometry derived from terrain_matrix; PCG64 stream 1 roughness."""
import math
import numpy as np
from openmotion.bench.terrain_matrix import validate_terrain_difficulty, terrain_parameters

PHYSICAL_ARRAYS = (
    'body_parentid','body_rootid','body_weldid','body_jntnum','body_jntadr',
    'body_dofnum','body_dofadr','body_mocapid','body_pos','body_quat',
    'body_ipos','body_iquat','body_mass','body_subtreemass','body_inertia','body_gravcomp',
    'jnt_type','jnt_qposadr','jnt_dofadr','jnt_bodyid','jnt_group','jnt_limited',
    'jnt_actfrclimited','jnt_pos','jnt_axis','jnt_stiffness','jnt_range',
    'jnt_actfrcrange','jnt_margin','jnt_solref','jnt_solimp',
    'dof_bodyid','dof_jntid','dof_parentid','dof_Madr','dof_solref','dof_solimp',
    'dof_frictionloss','dof_armature','dof_damping','dof_invweight0','dof_M0',
    'actuator_trntype','actuator_dyntype','actuator_gaintype','actuator_biastype',
    'actuator_trnid','actuator_actadr','actuator_actnum','actuator_ctrllimited',
    'actuator_forcelimited','actuator_actlimited','actuator_dynprm','actuator_gainprm',
    'actuator_biasprm','actuator_ctrlrange','actuator_forcerange','actuator_actrange',
    'actuator_gear','actuator_cranklength','actuator_acc0','actuator_length0',
    'actuator_lengthrange','qpos0','qpos_spring')

def assert_native_physics_unchanged(original,modified):
    """Only support geometry/contact pairs/friction may change during append."""
    import mujoco
    for dim in ('nq','nv','nu','na','nbody','njnt'):
        if getattr(original,dim)!=getattr(modified,dim):raise ValueError('native dimension changed: '+dim)
    checked=[]
    for name in PHYSICAL_ARRAYS:
        if not hasattr(original,name):continue
        if not np.array_equal(getattr(original,name),getattr(modified,name)):
            raise ValueError('native physical array changed: '+name)
        checked.append(name)
    for obj,count in ((mujoco.mjtObj.mjOBJ_BODY,original.nbody),(mujoco.mjtObj.mjOBJ_JOINT,original.njnt),(mujoco.mjtObj.mjOBJ_ACTUATOR,original.nu)):
        for i in range(count):
            if mujoco.mj_id2name(original,obj,i)!=mujoco.mj_id2name(modified,obj,i):raise ValueError('native object ordering changed')
    if original.opt.timestep!=modified.opt.timestep:raise ValueError('native timestep changed')
    return checked

def make_native_scene(robot, terrain, seed, difficulty=1.0):
    """Append static geometry without changing body/joint/actuator order."""
    difficulty=validate_terrain_difficulty(terrain,difficulty)
    import mujoco
    env=robot.env; original=env.model
    H=max(float(env.profile.standing_qpos[2]),.05)
    # Use actual nominal trunk height, not inferred calf/body origin.
    d=mujoco.MjData(original);d.qpos[:]=env.profile.standing_qpos
    callback=mujoco.get_mjcb_control();mujoco.set_mjcb_control(None)
    try:mujoco.mj_forward(original,d)
    finally:mujoco.set_mjcb_control(callback)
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
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,1]))); tile=.3*H; heights=[]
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
    # Native loaders may apply documented runtime physics parameter overrides.
    restore=getattr(env,"restore_native_parameters",None)
    restored=restore(model) if restore is not None else []
    checked=assert_native_physics_unchanged(original,model)
    env.model=model;env.data=mujoco.MjData(model)
    return {'height_m':H,'origin_xy':origin.tolist(),'terrain':terrain,'difficulty':difficulty,
            'terrain_parameters':params,
            'start_m':start,'friction_slide':mu,'geometries':geoms,
            'ground_geom_names':sorted(floor_names),'added_contact_pairs':pair_names,
            'native_physical_arrays_checked':checked,'native_runtime_parameters_restored':restored}

def ground_height(scene,x,y):
    H=scene['height_m']; dx=x-scene['origin_xy'][0];dy=y-scene['origin_xy'][1]
    if scene['terrain']=='ramp' and abs(dy)<=2*H and .8*H<=dx<=44.8*H:
        angle=float(scene.get('ramp_angle_rad',scene.get('terrain_parameters',{}).get('ramp_angle_rad',math.radians(8))))
        return min(dx-.8*H,4*H)*math.tan(angle)
    if scene['terrain'] in ['steps','rough','obstacles']:
        return max([0.]+[g['pos'][2]+g['size'][2] for g in scene['geometries']
            if abs(dx-g['pos'][0])<=g['size'][0] and abs(dy-g['pos'][1])<=g['size'][1]])
    return 0.
