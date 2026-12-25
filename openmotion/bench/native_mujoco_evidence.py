"""Replayable MuJoCo evidence, not a signature or proof of experiment origin.

The recorder owns every mj_step. Embed arrays() in the trace archive; trace samples
may be a subset of physics samples. Independent replay checks the supplied compiled
model, integration inputs, continuous physical states and native contact forces.
Untrusted archives cannot establish who executed a controller or which physical
robot a caller intended. No source-file hash or claimed verification flag is trusted.
"""
from __future__ import annotations
import copy
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np

SCHEMA = 'openmotion.native_mujoco_replay.v1'
VALIDATOR_ID = 'openmotion.native_mujoco_flat_evidence.v6'
PUSH_VALIDATOR_ID = 'openmotion.native_mujoco_push_evidence.v4'


def _contact_scope(first, second, robot_geoms, terrain):
    """Classify compiled geom endpoints after validating the complete scene."""
    if first in robot_geoms and second in robot_geoms:
        return 'self'
    if ((first in robot_geoms and second in terrain) or
            (second in robot_geoms and first in terrain)):
        return 'environment'
    raise ValueError('contact_outside_robot_environment_partition')


def _robot_and_static_scene(m, root):
    """Separate a floating robot from bodies rigidly attached to the world.

    A terrain body can have a fixed parent transform. Every ancestor must be
    fixed, so a jointless child of a moving body cannot masquerade as ground.
    """
    robot = set()
    for body in range(1, m.nbody):
        ancestor = body
        while ancestor and ancestor != root:
            ancestor = int(m.body_parentid[ancestor])
        if ancestor == root:
            robot.add(body)
        else:
            ancestor = body
            while ancestor:
                if m.body_jntnum[ancestor] or m.body_mocapid[ancestor] != -1:
                    raise ValueError('moving_body_outside_robot_root')
                ancestor = int(m.body_parentid[ancestor])
    return robot, set(range(m.nbody)) - robot


def _validate_internal_equalities(mj, m, robot):
    """Accept mechanical coupling inside the robot, never a world anchor."""
    for eq in range(m.neq):
        kind, obj = int(m.eq_type[eq]), int(m.eq_objtype[eq])
        first, second = int(m.eq_obj1id[eq]), int(m.eq_obj2id[eq])
        if kind == int(mj.mjtEq.mjEQ_JOINT):
            # Native MJCF compilers can leave eq_objtype UNKNOWN for a joint
            # equality; its eq_type already fixes both endpoint domains.
            if obj not in (int(mj.mjtObj.mjOBJ_UNKNOWN), int(mj.mjtObj.mjOBJ_JOINT)):
                raise ValueError('joint_equality_object_type')
            if second < -1 or first == second:
                raise ValueError('invalid_joint_equality_endpoints')
            for joint in (first,) if second == -1 else (first, second):
                if (not 0 <= joint < m.njnt or
                        int(m.jnt_type[joint]) != int(mj.mjtJoint.mjJNT_HINGE) or
                        int(m.jnt_bodyid[joint]) not in robot):
                    raise ValueError('equality_requires_internal_hinge_joint')
        elif kind in (int(mj.mjtEq.mjEQ_CONNECT), int(mj.mjtEq.mjEQ_WELD)):
            if obj == int(mj.mjtObj.mjOBJ_BODY):
                bodies = (first, second)
            elif obj == int(mj.mjtObj.mjOBJ_SITE):
                if not all(0 <= s < m.nsite for s in (first, second)):
                    raise ValueError('invalid_equality_site')
                bodies = tuple(int(m.site_bodyid[s]) for s in (first, second))
            else:
                raise ValueError('unsupported_equality_object_type')
            if bodies[0] == bodies[1] or not all(b in robot for b in bodies):
                raise ValueError('equality_requires_distinct_internal_bodies')
        else:
            raise ValueError('unsupported_equality_type')


class _PushEvidence:
    """Frozen world-force profile on the physics grid, never a claimed force log."""
    def __init__(self,model,root,origin):
        from openmotion.bench.champion_contract_v2 import scoring_contract
        contract=scoring_contract()
        self.contract_hash=contract['contract_sha256']
        self.root,self.origin,self.dt=root,float(origin),float(model.opt.timestep)
        if not np.isfinite(self.origin) or not np.isfinite(self.dt) or self.dt<=0:
            raise ValueError('invalid_push_clock_or_physics_timestep')
        ids=[]
        for body in range(1,model.nbody):
            ancestor=body
            while ancestor and ancestor!=root:ancestor=int(model.body_parentid[ancestor])
            if ancestor==root:ids.append(body)
        self.mass=float(np.sum(model.body_mass[ids]))
        if (not np.isfinite(self.mass) or self.mass<=0 or np.any(model.body_mass[ids]<0)
                or not np.isclose(self.mass,model.body_subtreemass[root],rtol=1e-12,atol=1e-12)):
            raise ValueError('invalid_push_robot_subtree_mass')
        self.pulses=[]
        for start,duration,axis,delta_v in contract['tasks']['push_recovery']['pushes_s']:
            start_tick,duration_ticks=round(start/self.dt),round(duration/self.dt)
            if (duration_ticks<=0 or axis not in (0,1,2)
                    or not np.isclose(start/self.dt,start_tick,rtol=0,atol=1e-9)
                    or not np.isclose(duration/self.dt,duration_ticks,rtol=0,atol=1e-9)):
                raise ValueError('push_schedule_not_on_physics_grid')
            self.pulses.append(dict(start_s=start,duration_s=duration,world_axis=int(axis),
                requested_delta_v_mps=delta_v,start_tick=start_tick,duration_ticks=duration_ticks,
                force_N=self.mass*delta_v/duration,executed_steps=0,executed_duration_s=0.,impulse_Ns=0.))

    def expected(self,tick):
        for pulse in self.pulses:
            if pulse['start_tick']<=tick<pulse['start_tick']+pulse['duration_ticks']:
                return pulse
        return None

    def check(self,data,tick):
        # Post-forward arrays retain the preceding step's input. Callers must
        # pass that input tick, not re-evaluate the profile at the post-step time.
        pulse=self.expected(tick)
        if np.any(data.qfrc_applied):raise ValueError('push_unexpected_generalized_force')
        other=data.xfrc_applied.copy()
        if pulse is not None:
            axis=pulse['world_axis'];actual=float(other[self.root,axis]);other[self.root,axis]=0
            if not np.isclose(actual,pulse['force_N'],rtol=1e-9,atol=1e-9):
                raise ValueError('push_target_force_magnitude_or_sign_mismatch')
        if np.any(other):raise ValueError('push_unexpected_body_axis_torque_or_outside_schedule_force')

    def record(self,data,tick,elapsed_dt):
        if not np.isclose(data.time,self.origin+tick*self.dt,rtol=0,atol=1e-9):
            raise ValueError('push_physics_clock_not_on_episode_grid')
        self.check(data,tick)
        pulse=self.expected(tick)
        if pulse is not None:
            pulse['executed_steps']+=1
            pulse['executed_duration_s']+=elapsed_dt
            pulse['impulse_Ns']+=float(data.xfrc_applied[self.root,pulse['world_axis']])*elapsed_dt

    def result(self,steps,model):
        result=[]
        for pulse in self.pulses:
            count=min(max(steps-pulse['start_tick'],0),pulse['duration_ticks'])
            duration=count*self.dt;impulse=pulse['force_N']*duration
            if (pulse['executed_steps']!=count
                    or not np.isclose(pulse['executed_duration_s'],duration,rtol=1e-9,atol=1e-9)
                    or not np.isclose(pulse['impulse_Ns'],impulse,rtol=1e-9,atol=1e-9)):
                raise ValueError('push_executed_duration_or_impulse_mismatch')
            result.append({**pulse,'impulse_over_mass_mps':pulse['impulse_Ns']/self.mass,
                           'complete':count==pulse['duration_ticks']})
        return dict(frame='world',force_unit='N',torque_unit='N.m',mass_kg=self.mass,
            mass_scope='compiled-model robot root subtree; excludes world and nonrobot assets',
            target_body_id=self.root,target_body_name=_mujoco().mj_id2name(model,_mujoco().mjtObj.mjOBJ_BODY,self.root),
            episode_clock_origin_s=self.origin,contract_sha256=self.contract_hash,pulses=result,
            scope='executed prefix only; requested delta-v is external impulse/mass, not measured velocity change')


def _qpos_hash(qpos):
    return hashlib.sha256(np.asarray(qpos,dtype='<f8').tobytes()).hexdigest()


def _keyframe_hash(model,index):
    digest=hashlib.sha256()
    for name in ('key_time','key_qpos','key_qvel','key_act','key_ctrl','key_mpos','key_mquat'):
        value=np.asarray(getattr(model,name)[index],dtype='<f8')
        digest.update(name.encode()+str(value.shape).encode()+value.tobytes())
    return digest.hexdigest()


def _nominal_fields(model,binary,qpos,source,keyframe):
    """Freeze explicit nominal evidence; never infer it from episode initial state."""
    mj=_mujoco()
    if keyframe is not None:
        if source is not None or not isinstance(keyframe,str):
            raise ValueError('named nominal keyframe cannot have external source metadata')
        index=mj.mj_name2id(model,mj.mjtObj.mjOBJ_KEY,keyframe)
        if index<0: raise ValueError('nominal keyframe missing from compiled model')
        key_qpos=np.asarray(model.key_qpos[index],dtype=float)
        if qpos is not None and not np.array_equal(np.asarray(qpos,dtype=float),key_qpos):
            raise ValueError('nominal qpos differs from compiled keyframe bytes')
        qpos=key_qpos
        source=dict(kind='model_keyframe',source_id=keyframe,
                    source_sha256=_keyframe_hash(model,index))
    elif qpos is None:
        if source is not None:raise ValueError('nominal source requires explicit nominal qpos')
        return {}
    else:
        if (not isinstance(source,dict) or set(source)!={'kind','source_id','source_sha256'}
                or source['kind']!='external_frozen_qpos' or not isinstance(source['source_id'],str)
                or not source['source_id'].strip()):
            raise ValueError('external nominal requires kind/source_id/source_sha256 provenance')
        source=dict(source)
    digest=source['source_sha256']
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('nominal source SHA256 must be explicit')
    qpos=np.array(qpos,dtype=float,copy=True)
    if qpos.shape!=(model.nq,) or not np.isfinite(qpos).all():
        raise ValueError('nominal qpos must be a finite complete model configuration')
    for j in range(model.njnt):
        kind=int(model.jnt_type[j]);address=int(model.jnt_qposadr[j])
        if kind==int(mj.mjtJoint.mjJNT_FREE):address+=3
        elif kind!=int(mj.mjtJoint.mjJNT_BALL):continue
        if not np.isclose(np.linalg.norm(qpos[address:address+4]),1,rtol=0,atol=1e-9):
            raise ValueError('nominal quaternion must be unit length')
    metadata={**source,'model_sha256':hashlib.sha256(binary.tobytes()).hexdigest(),
              'nominal_qpos_sha256':_qpos_hash(qpos)}
    qpos.setflags(write=False)
    return dict(native_nominal_qpos=qpos,
                native_nominal_metadata=np.asarray(json.dumps(metadata,sort_keys=True)))


def _reject_callbacks():
    mj = _mujoco()
    for name in ('control','passive','contactfilter','sensor','act_dyn','act_gain','act_bias'):
        getter = getattr(mj, 'get_mjcb_'+name, None)
        if getter is not None and getter() is not None:
            raise ValueError('global_mujoco_callback_unsupported:'+name)


def _contained_resource(base, reference):
    reference = Path(reference)
    if reference.is_absolute() or '..' in reference.parts:
        raise ValueError('compiled_model_reference_must_be_contained')
    base = Path(base).resolve()
    resource = base/reference
    current = base
    for part in reference.parts:
        current = current/part
        if current.is_symlink():
            raise ValueError('compiled_model_reference_symlink_unsupported')
    if not resource.resolve().is_relative_to(base):
        raise ValueError('compiled_model_reference_must_be_contained')
    return resource


def _mujoco():
    import mujoco
    return mujoco


def _state(m, d):
    mj = _mujoco()
    out = np.empty(mj.mj_stateSize(m, mj.mjtState.mjSTATE_INTEGRATION))
    mj.mj_getState(m, d, out, mj.mjtState.mjSTATE_INTEGRATION)
    return out


def _physical(d):
    return np.r_[d.time, d.qpos, d.qvel, d.act]


def _observation(m, d, root, feet, terrain):
    mj = _mujoco()
    # Forward recomputation makes exported forces independently reproducible
    # from the post-step state, rather than stale pre-integration contact data.
    mj.mj_forward(m, d)
    rows = []
    support = np.zeros(2, dtype=bool)
    for i in range(d.ncon):
        c = d.contact[i]
        force = np.zeros(6)
        mj.mj_contactForce(m, d, i, force)
        rows.append(np.r_[c.geom1, c.geom2, c.dist, c.pos, force])
        for side, ids in enumerate(feet):
            if ((c.geom1 in ids and c.geom2 in terrain) or
                    (c.geom2 in ids and c.geom1 in terrain)) and force[0] > 0:
                support[side] = True
    return d.xpos[root].copy(), d.xquat[root].copy(), support, np.asarray(rows).reshape(-1, 12)


class NativeMujocoEvidence:
    """Call step() instead of mj_step; external ctrl/xfrc updates precede step().

    root_body and geom IDs refer to the *actual compiled model*. No runtime path
    is serialized. Arrays include all per-body applied Cartesian wrenches in the
    integration state (MuJoCo world frame, N and N m), including zero values.
    """
    def __init__(self, model, data, *, root_body, foot_geoms, terrain_geoms,
                 nominal_qpos=None, nominal_source=None, nominal_keyframe=None, terrain_metadata=None):
        mj = _mujoco()
        _reject_callbacks()
        if model.nplugin:
            raise ValueError('plugin models require a separate replay implementation')
        self.model, self.data = model, data
        self.root = int(root_body)
        self.feet = [set(map(int, x)) for x in foot_geoms]
        self.terrain = set(map(int, terrain_geoms))
        if len(self.feet) != 2 or any(not x for x in self.feet):
            raise ValueError('two nonempty foot geom sets required')
        self.binary = np.empty(mj.mj_sizeModel(model), dtype=np.uint8)
        mj.mj_saveModel(model, buffer=self.binary)
        # Constructor-only binding: later episode perturbations and caller edits
        # cannot replace the pre-perturbation normalization configuration.
        self._nominal = _nominal_fields(model,self.binary,nominal_qpos,nominal_source,nominal_keyframe)
        self._terrain_metadata = (json.dumps(terrain_metadata, sort_keys=True, allow_nan=False)
                                  if terrain_metadata is not None else None)
        self.before, self.after, self.physical, self.observations = [], [], [], []
        self._capture()

    def _capture(self):
        _reject_callbacks()
        # Recompute observations on a copy: evidence collection must not alter
        # the real runner's solver warm start or derived-state cadence.
        # MjData.__copy__ uses MuJoCo's native full-data copy, including solver
        # warm starts. It is also exposed in 3.3.4, whose Python bindings do not
        # expose mj_copyData as a top-level function.
        observed = copy.copy(self.data)
        obs = _observation(self.model, observed, self.root, self.feet, self.terrain)
        self.after.append(_state(self.model, observed))
        self.physical.append(_physical(self.data))
        self.observations.append(obs)

    def step(self):
        self.before_step()
        _mujoco().mj_step(self.model, self.data)
        self.after_step()

    def before_step(self):
        """C++/external step hook: capture after setting actual ctrl/wrenches."""
        _reject_callbacks()
        if len(self.before) != len(self.after)-1:
            raise ValueError('unpaired native step hooks')
        self.before.append(_state(self.model, self.data))

    def after_step(self):
        """Capture immediately after exactly one externally executed mj_step."""
        if len(self.before) != len(self.after):
            raise ValueError('unpaired native step hooks')
        self._capture()

    def arrays(self, *, compiled_model_path=None):
        """Optionally store one shared MJB and reference it from many episodes.

        The reference is resolved relative to the trace archive by the evaluator.
        Its hash is an integrity binding only. Callers may put the shared model
        next to the output trace and use its basename here.
        """
        _reject_callbacks()
        current = np.empty(_mujoco().mj_sizeModel(self.model), dtype=np.uint8)
        _mujoco().mj_saveModel(self.model, buffer=current)
        if not np.array_equal(current,self.binary):
            raise ValueError('model_changed_since_recording_started')
        offsets = np.r_[0, np.cumsum([len(x[3]) for x in self.observations])]
        result = dict(native_schema=np.asarray(SCHEMA),
            native_mujoco_version=np.asarray(_mujoco().__version__),
            native_compiled_model=self.binary.copy(), native_root_body=np.asarray(self.root),
            native_left_geoms=np.asarray(sorted(self.feet[0]), dtype=int),
            native_right_geoms=np.asarray(sorted(self.feet[1]), dtype=int),
            native_terrain_geoms=np.asarray(sorted(self.terrain), dtype=int),
            native_before=np.asarray(self.before), native_after=np.asarray(self.after),
            native_physical=np.asarray(self.physical),
            native_root=np.asarray([x[0] for x in self.observations]),
            native_quat=np.asarray([x[1] for x in self.observations]),
            native_support=np.asarray([x[2] for x in self.observations]),
            native_contact_offsets=offsets,
            native_contact_rows=np.concatenate([x[3] for x in self.observations]))
        result.update({key:value.copy() for key,value in self._nominal.items()})
        if self._terrain_metadata is not None:
            result['native_terrain_metadata'] = np.asarray(self._terrain_metadata)
        if compiled_model_path is not None:
            reference = Path(compiled_model_path)
            path = _contained_resource(Path.cwd(), compiled_model_path)
            if path.exists() and path.read_bytes() != self.binary.tobytes():
                raise ValueError('shared compiled model content mismatch')
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(self.binary.tobytes())
            del result['native_compiled_model']
            result['native_compiled_model_reference'] = np.asarray(str(reference))
            result['native_compiled_model_sha256'] = np.asarray(hashlib.sha256(self.binary.tobytes()).hexdigest())
        return result


def validate_native_evidence(z, task_id, H, *, trace_path=None):
    """Re-execute supplied dynamics and verify the implemented frozen task scene.

    Flat/stop-go require zero external work. Push recovery additionally checks
    the frozen root/world-force schedule and mass-normalized impulse per tick.
    Slope, steps and rough require independently reconstructed frozen geometry.
    """
    from .native_terrain_evidence import TASKS, VALIDATOR_ID as TERRAIN_VALIDATOR_ID, validate_geometry
    terrain_task = task_id in TASKS
    status = dict(validator_id=TERRAIN_VALIDATOR_ID if terrain_task else PUSH_VALIDATOR_ID if task_id=='push_recovery' else VALIDATOR_ID, native_archive_schema=SCHEMA,
                  verified=False, status='native_evidence_rejected',
                  trust_scope='independent dynamics replay of supplied model and inputs; not origin attestation')
    try:
        mj = _mujoco()
        _reject_callbacks()
        def require(ok, message):
            if not ok:
                raise ValueError(message)
        require(str(z['native_schema'].item()) == SCHEMA, 'native_schema')
        require(str(z['native_mujoco_version'].item()) == mj.__version__, 'replay_version_mismatch')
        if 'native_compiled_model' in z:
            binary = np.asarray(z['native_compiled_model'])
        else:
            require(trace_path is not None, 'external_model_requires_trace_path')
            reference = str(z['native_compiled_model_reference'].item())
            resource = _contained_resource(Path(trace_path).resolve().parent,reference)
            binary = np.frombuffer(resource.read_bytes(), dtype=np.uint8)
            require(hashlib.sha256(binary.tobytes()).hexdigest() == str(z['native_compiled_model_sha256'].item()), 'compiled_model_resource_integrity')
        require(binary.dtype == np.uint8 and binary.ndim == 1, 'compiled_model_bytes')
        with tempfile.TemporaryDirectory(prefix='openmotion-replay-') as directory:
            path = Path(directory)/'model.mjb'
            path.write_bytes(binary.tobytes())
            m = mj.MjModel.from_binary_path(str(path))
        require(not m.nplugin and not m.nmocap and not m.nflex,
                'plugin_mocap_or_flex_replay_unsupported')
        # Tendons need an endpoint/wrap-path audit before they can be accepted.
        # This also excludes passive world tethers with no actuator/equality.
        require(not m.ntendon, 'tendon_replay_unsupported')
        require(not np.any(m.body_gravcomp) and not np.any(m.jnt_actgravcomp),
                'passive_or_actuator_gravity_compensation_unsupported')
        require(not int(m.opt.disableflags) & int(mj.mjtDisableBit.mjDSBL_GRAVITY), 'disabled_gravity_unsupported')
        require(np.count_nonzero(m.jnt_type == int(mj.mjtJoint.mjJNT_FREE))==1,
                'exactly_one_floating_root_required')
        d = mj.MjData(m)
        root = int(z['native_root_body'].item())
        feet = [set(map(int, z['native_left_geoms'])), set(map(int, z['native_right_geoms']))]
        terrain = set(map(int, z['native_terrain_geoms']))
        require(0 < root < m.nbody and len(feet) == 2 and all(feet) and
                not feet[0].intersection(feet[1]) and bool(terrain), 'invalid_body_geom_mapping')
        require(all(0 <= x < m.ngeom for x in terrain.union(*feet)), 'geom_id_range')
        require(m.body_parentid[root] == 0 and m.body_jntnum[root] > 0 and
                int(m.jnt_type[m.body_jntadr[root]]) == int(mj.mjtJoint.mjJNT_FREE), 'root_must_be_floating')
        robot_bodies, scene_bodies = _robot_and_static_scene(m, root)
        _validate_internal_equalities(mj, m, robot_bodies)
        require(m.nu>0,'actuated_robot_interface_required')
        driven=[]
        for a in range(m.nu):
            require(int(m.actuator_trntype[a]) in (int(mj.mjtTrn.mjTRN_JOINT),int(mj.mjtTrn.mjTRN_JOINTINPARENT)),
                    'nonjoint_actuation_unsupported')
            joint=int(m.actuator_trnid[a,0]);driven.append(joint)
            require(0 <= joint < m.njnt and int(m.jnt_bodyid[joint]) in robot_bodies,
                    'actuator_joint_outside_robot_root')
            require(int(m.jnt_type[joint])==int(mj.mjtJoint.mjJNT_HINGE),'nonhinge_or_freebase_actuation_unsupported')
        require(len(set(driven))==len(driven),'multiple_drives_per_joint_unsupported')
        for g in set(range(m.ngeom))-terrain:
            b = int(m.geom_bodyid[g])
            while b and b != root:
                b = int(m.body_parentid[b])
            require(b == root, 'unmapped_nonrobot_scene_geometry')
        for g in feet[0].union(feet[1]):
            b = int(m.geom_bodyid[g])
            while b and b != root:
                b = int(m.body_parentid[b])
            require(b == root, 'foot_outside_root_subtree')
        # Include every geom on fixed descendants of world, not only geoms
        # attached directly to body zero. Geometry is checked in world FK below.
        scene_geoms = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in scene_bodies}
        require(scene_geoms == terrain, 'incomplete_actual_scene_geometry')
        robot_geoms = set(range(m.ngeom)) - scene_geoms
        require(np.allclose(m.opt.gravity, [0,0,-9.81], atol=1e-12), 'gravity_mismatch')
        collidable=(m.geom_contype != 0) | (m.geom_conaffinity != 0)
        require(np.allclose(m.geom_friction[collidable,0],.8,rtol=0,atol=1e-12),
                'common_sliding_friction_must_be_point8')
        for pair in range(m.npair):
            scope = _contact_scope(int(m.pair_geom1[pair]), int(m.pair_geom2[pair]),
                                   robot_geoms, terrain)
            if scope == 'environment':
                require(np.allclose(m.pair_friction[pair,:2],.8,rtol=0,atol=1e-12),
                        'explicit_pair_sliding_friction_must_be_point8')
        # MuJoCo resolves contact dimension from geom priority, or from an
        # explicit pair. A low-priority condim=1 foot against a higher-priority
        # condim=3 floor therefore has frictional contact. Check the effective
        # dimension and friction of every robot/environment contact below.
        # Internal self contacts retain their native pair parameters. All
        # contacts, including self contacts, remain in the dynamics/force replay.
        # Geom materials above remain conservatively checked for every collidable
        # geom: a robot geom's priority can determine its environment friction.
        require('native_nominal_qpos' in z and 'native_nominal_metadata' in z,
                'missing_preperturbation_nominal_evidence')
        nominal_qpos=np.asarray(z['native_nominal_qpos'],dtype=float)
        metadata=json.loads(str(z['native_nominal_metadata'].item()))
        require(isinstance(metadata,dict),'invalid_nominal_metadata')
        kind=metadata.get('kind')
        require(kind in ('external_frozen_qpos','model_keyframe'),'unsupported_nominal_source')
        source={key:metadata[key] for key in ('kind','source_id','source_sha256')}
        rebuilt=_nominal_fields(m,binary,nominal_qpos,
            source if kind=='external_frozen_qpos' else None,
            metadata['source_id'] if kind=='model_keyframe' else None)
        require(metadata==json.loads(str(rebuilt['native_nominal_metadata'].item())),
                'nominal_model_source_or_state_hash_mismatch')
        nominal_data=mj.MjData(m)
        nominal_data.qpos[:]=nominal_qpos
        mj.mj_forward(m,nominal_data)
        for g in (() if terrain_task else terrain):
            normal = nominal_data.geom_xmat[g].reshape(3,3)[:,2]
            require(int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_PLANE) and
                    np.allclose(normal, [0,0,1], rtol=0, atol=1e-12) and
                    abs(nominal_data.geom_xpos[g,2]) < 1e-12, 'not_flat_ground_geometry')
        nominal_height=float(nominal_data.xpos[root,2])
        require(abs(nominal_height-H)<1e-6,'height_normalization_mismatch')
        terrain_report = None
        if terrain_task:
            require('native_terrain_metadata' in z, 'missing_native_terrain_metadata')
            terrain_report = validate_geometry(mj,m,terrain,task_id,H,nominal_data,root,
                json.loads(str(z['native_terrain_metadata'].item())),feet)
        before, after = np.asarray(z['native_before']), np.asarray(z['native_after'])
        physical = np.asarray(z['native_physical'])
        # NpzFile does not cache decompressed arrays: materialize these once,
        # rather than re-reading a whole physics timeline at every tick.
        native_root=np.asarray(z['native_root'])
        native_quat=np.asarray(z['native_quat'])
        native_support=np.asarray(z['native_support'])
        n = len(after)
        size = mj.mj_stateSize(m, mj.mjtState.mjSTATE_INTEGRATION)
        require(n >= 2 and after.shape == (n,size) and before.shape == (n-1,size), 'integration_state_shape')
        require(np.isfinite(before).all() and np.isfinite(after).all(), 'nonfinite_native_state')
        from openmotion.bench.physical_preparation import task_window
        window=task_window(z,np.asarray(z['time_s']),physical[:,0])
        prep_steps=window['native_start_index'] if window is not None else 0
        if window is not None:
            from openmotion.bench.command_events import validate_ordered_command_events
            from openmotion.bench.champion_contract_v2 import scoring_contract
            contract=scoring_contract()
            validate_ordered_command_events(z,np.asarray(z['time_s']),contract)
            require(not np.asarray(z['termination_flags'])[:window['trace_start_index']+1].any(),
                    'termination_during_physical_preparation')
            prep_quat=native_quat[:prep_steps+1]
            prep_tilt=np.arccos(np.clip(1-2*(prep_quat[:,1]**2+prep_quat[:,2]**2),-1,1))
            require(np.max(prep_tilt)<=contract['tasks'][task_id]['gates']['max_tilt_rad'],
                    'fall_during_physical_preparation')
            # Same nominal-height fall boundary used by the existing shared
            # physical runners. Supported frozen scenes start on the z=0
            # level floor; this is not a generic elevated-terrain height rule.
            require(np.min(native_root[:prep_steps+1,2])>=.45*H,
                    'height_fall_during_physical_preparation')
        push=_PushEvidence(m,root,physical[prep_steps,0]) if task_id=='push_recovery' else None
        offsets, rows = z['native_contact_offsets'], z['native_contact_rows']
        require(offsets.shape == (n+1,) and offsets.dtype.kind in 'iu' and
                offsets[0] == 0 and offsets[-1] == len(rows) and np.all(np.diff(offsets)>=0), 'contact_offsets')
        require(rows.shape == (len(rows),12), 'native_contact_shape')
        def close(a,b,label):
            require(np.shape(a)==np.shape(b) and np.allclose(a,b,rtol=1e-9,atol=1e-9), label)
        contact_counts = dict(environment=0, self=0)
        for i in range(n):
            if i:
                mj.mj_setState(m,d,before[i-1],mj.mjtState.mjSTATE_INTEGRATION)
                close(_physical(d), physical[i-1], 'discontinuous_physics_state')
                require(np.array_equal(d.eq_active,m.eq_active0), 'runtime_equality_override_unsupported')
                # qfrc_applied/xfrc_applied are external work. Flat qualification
                # rejects them rather than accepting a force-driven conveyor.
                if push is not None:
                    push.record(d,i-1-prep_steps,float(physical[i,0]-physical[i-1,0]))
                else:
                    require(not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied), 'unexpected_external_wrench')
                mj.mj_step(m,d)
            else:
                mj.mj_setState(m,d,after[0],mj.mjtState.mjSTATE_INTEGRATION)
            require(np.array_equal(d.eq_active,m.eq_active0), 'runtime_equality_override_unsupported')
            obs = _observation(m,d,root,feet,terrain)
            require(np.array_equal(d.eq_active,m.eq_active0), 'runtime_equality_override_unsupported')
            for c in d.contact[:d.ncon]:
                scope = _contact_scope(int(c.geom1), int(c.geom2), robot_geoms, terrain)
                contact_counts[scope] += 1
                if scope == 'environment':
                    require(c.dim>=3 and np.allclose(c.friction[:2],.8,rtol=0,atol=1e-12),
                            'effective_contact_friction_must_be_point8')
            if push is not None:
                push.check(d,i-1-prep_steps)
            else:
                require(not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied),
                        'unexpected_postforward_external_wrench')
            close(_state(m,d),after[i],'dynamics_replay_mismatch')
            close(_physical(d),physical[i],'physical_state_mismatch')
            close(obs[0],native_root[i],'native_root_mismatch')
            close(obs[1],native_quat[i],'native_orientation_mismatch')
            close(obs[2],native_support[i],'native_support_mismatch')
            close(obs[3],rows[offsets[i]:offsets[i+1]],'native_contact_force_mismatch')
        times = physical[:,0]
        close(np.diff(times), np.full(n-1,m.opt.timestep),'native_clock_timestep')
        ix = np.searchsorted(times,z['time_s'])
        require(np.all(ix<n), 'trace_clock_outside_native')
        close(times[ix],z['time_s'],'trace_clock_mismatch')
        close(native_root[ix],z['root'],'trace_root_mismatch')
        close(native_quat[ix],z['quat_wxyz'],'trace_orientation_mismatch')
        close(physical[ix,1:1+m.nq],z['qpos'],'trace_qpos_mismatch')
        close(physical[ix,1+m.nq:1+m.nq+m.nv],z['qvel'],'trace_qvel_mismatch')
        close(physical[0,1:1+m.nq],z['initial_qpos'],'initial_qpos_mismatch')
        close(physical[0,1+m.nq:1+m.nq+m.nv],z['initial_qvel'],'initial_qvel_mismatch')
        if 'physics_dt_s' in z:
            close(float(z['physics_dt_s']),float(m.opt.timestep),'declared_physics_timestep_mismatch')
        close(np.asarray(z['time_s'])[[0,-1]],times[[0,-1]],'trace_episode_boundary_mismatch')
        close(native_support[ix],z['contacts'],'trace_support_mismatch')
        require(native_support.any(), 'no_native_support')
        require(task_id in ('flat_tracking','stop_go','push_recovery') or terrain_task, 'task_geometry_or_wrench_validator_not_implemented')
        push_report=push.result(n-1-prep_steps,m) if push is not None else None
        status.update(verified=True,status='native_replay_verified',
                      compiled_model_sha256=hashlib.sha256(binary.tobytes()).hexdigest(),
                      physics_steps=n-1, geometry='actual horizontal planes at z=0',
                      contact_observations=len(rows),gait_classified=False,
                      contact_scope_observations=contact_counts,
                      contact_material_scope='common friction and dimension for every robot/environment contact; native internal self contacts; all contact forces replayed',
                      nominal_height_m=nominal_height,nominal_evidence=metadata,
                      internal_equality_constraints=int(m.neq),
                      fixed_scene_bodies=len(scene_bodies)-1,
                      nominal_validation_scope='given nominal FK/model/state integrity; external source authenticity not attested',
                      qualification_scope='flat-scene scalar-hinge actuation and replay checks; no gait classifier or origin attestation')
        if terrain_report is not None:
            status['terrain_evidence'] = terrain_report
            status['geometry'] = 'compiled frozen '+TASKS[task_id]+' with level start floor'
            status['qualification_scope'] = 'frozen-terrain scalar-hinge actuation and replay checks; no gait classifier or origin attestation'
        if push_report is not None:
            status['push_evidence']=push_report
        if window is not None:
            status['physical_preparation']={**window,'physics_steps':prep_steps,
                'task_physics_steps':n-1-prep_steps,'complete_physical_timeline_replayed':True}
        return status, []
    except (KeyError,ValueError,TypeError,IndexError,OSError,ImportError) as exc:
        status['reason'] = f'{type(exc).__name__}: {exc}'
        return status, [status['reason']]
