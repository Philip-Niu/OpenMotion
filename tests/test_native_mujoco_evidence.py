"""Real CPU MuJoCo dynamics fixtures, never algorithm performance results."""
import hashlib
import math
import numpy as np
import pytest
from openmotion.bench.native_mujoco_evidence import NativeMujocoEvidence, validate_native_evidence
from openmotion.bench.trace_v2 import write_trace_v2
from openmotion.bench.trace_evaluator_v2 import evaluate_common_task_v3

mujoco = pytest.importorskip('mujoco')
V = .12*math.sqrt(9.81)


def fixture(steps=2000, *, perturb_z=0., include_nominal=True, use_keyframe=False, pushes=False, push_mutator=None, clock_origin=0., physics_dt=.01, model_mutator=None, explicit_pairs=''):
    model_xml='''<mujoco>
      <option timestep=".01" gravity="0 0 -9.81"/>
      <default><geom friction=".8 .005 .0001"/></default>
      <worldbody><geom name="floor" type="plane" size="20 20 .1"/>
      <body name="root" pos="0 0 1"><freejoint/>
        <inertial pos="0 0 0" mass="2" diaginertia=".1 .1 .1"/>
        <body pos="0 .2 -.95"><joint name="left_joint" axis="0 1 0"/>
          <geom name="left" type="box" size=".2 .1 .05" mass="1"/></body>
        <body pos="0 -.2 -.95"><joint name="right_joint" axis="0 1 0"/>
          <geom name="right" type="box" size=".2 .1 .05" mass="1"/></body>
      </body></worldbody><actuator><motor joint="left_joint"/><motor joint="right_joint"/></actuator>
      <keyframe><key name="nominal" qpos="0 0 1 1 0 0 0 0 0"/></keyframe></mujoco>'''
    if explicit_pairs:
        model_xml=model_xml.replace('</mujoco>','<contact>'+explicit_pairs+'</contact></mujoco>')
    model=mujoco.MjModel.from_xml_string(model_xml)
    model.opt.timestep=physics_dt
    if model_mutator is not None:
        model_mutator(model)
    data=mujoco.MjData(model)
    nominal=model.key_qpos[0].copy()
    frozen_source=('fixture_preperturbation_nominal:'+repr(nominal.tolist())).encode()
    kwargs=({ 'nominal_keyframe':'nominal'} if use_keyframe else {
        'nominal_qpos':nominal,'nominal_source':dict(kind='external_frozen_qpos',
        source_id='fixture_preperturbation_nominal',source_sha256=hashlib.sha256(frozen_source).hexdigest())}) if include_nominal else {}
    data.qpos[2]+=perturb_z
    data.time=clock_origin
    recorder=NativeMujocoEvidence(model,data,root_body=1,foot_geoms=[[1],[2]],terrain_geoms=[0],**kwargs)
    for tick in range(steps):
        if pushes:
            data.xfrc_applied[:]=0.;data.qfrc_applied[:]=0.
            for start,sign in [(400,1),(800,-1),(1200,1)]:
                if start<=tick<start+12:data.xfrc_applied[1,1]=5.*sign
            if push_mutator is not None:push_mutator(model,data,tick)
        recorder.step()
    a=recorder.arrays(); phys=a['native_physical']; n=len(phys)
    a.update(time_s=phys[:,0],root=a['native_root'],quat_wxyz=a['native_quat'],
             qpos=phys[:,1:1+model.nq],qvel=phys[:,1+model.nq:1+model.nq+model.nv],contacts=a['native_support'],
             control_step=np.arange(n),requested_command=np.tile([V,0,0],(n,1)),
             applied_command=np.tile([V,0,0],(n,1)),consumed_command=np.tile([V,0,0],(n,1)),
             action=np.zeros((n,1)),termination_flags=np.zeros((n,1),dtype=bool),
             initial_qpos=phys[0,1:1+model.nq],initial_qvel=phys[0,1+model.nq:1+model.nq+model.nv],
             applied_requested_index=np.array([0]),consumed_applied_index=np.array([0]))
    meta=dict(task_id='flat_tracking',deployment_id='physical-standing-fixture-not-algorithm',
              episode_id='native',control_dt_s=physics_dt,physics_dt_s=physics_dt,horizon_s=20.,
              initial_qpos_sha256=hashlib.sha256(a['initial_qpos'].tobytes()).hexdigest(),
              initial_qvel_sha256=hashlib.sha256(a['initial_qvel'].tobytes()).hexdigest())
    for stage in ('requested','applied','consumed'):
        a[stage+'_event_time_s']=np.array([0.])
        a[stage+'_event_command']=np.array([[V,0,0]])
        meta[stage+'_command_unit']='m/s,m/s,rad/s'
        meta[stage+'_command_frame']='initial_heading'
    return a,meta


def test_true_native_standing_qualifies_evidence_but_fails_task(tmp_path):
    a,m=fixture()
    status,missing=validate_native_evidence(a,'flat_tracking',1.)
    assert status['verified'], (status,missing)
    path=write_trace_v2(tmp_path/'standing.npz',a,m)
    result=evaluate_common_task_v3(path,'flat_tracking',V,1.)
    assert result['ok'] and result['task_evidence']['verified']
    assert result['task_success'] is False
    assert not result['measurement_gates_pass']
    assert {'goal_progress','mean_speed','speed_error'}.issubset(result['failure_gates'])


@pytest.mark.parametrize('floor_priority,foot_priority,expected', [(1,0,True),(0,0,True),(0,1,False)])
def test_effective_contact_dimension_respects_priority(floor_priority,foot_priority,expected):
    def change(model):
        model.geom_condim[:]=[3,1,1]
        model.geom_priority[:]=[floor_priority,foot_priority,foot_priority]
    arrays,_=fixture(30,model_mutator=change)
    status,missing=validate_native_evidence(arrays,'flat_tracking',1.)
    assert status['verified'] is expected, (status,missing)
    assert status['validator_id']=='openmotion.native_mujoco_flat_evidence.v6'
    if not expected:
        assert 'effective_contact_friction' in missing[0]


def test_explicit_frictionless_pair_is_rejected_by_actual_contact():
    arrays,_=fixture(30,explicit_pairs='<pair geom1="floor" geom2="left" condim="1" friction=".8 .8 .005 .0001 .0001"/>')
    status,missing=validate_native_evidence(arrays,'flat_tracking',1.)
    assert not status['verified']
    assert 'effective_contact_friction' in missing[0]


@pytest.mark.parametrize('bad',['path','contact_force','contact_bits','qpos_jump','model','wrench','height','terrain_label'])
def test_native_tamper_and_task_relabel_rejected(bad):
    a,_=fixture(30)
    task='flat_tracking'; height=1.
    if bad=='path':a['root']=a['root'].copy();a['root'][2,0]+=1.
    if bad=='contact_force':a['native_contact_rows'][0,-6]+=1.
    if bad=='contact_bits':a['contacts']=~a['contacts']
    if bad=='qpos_jump':a['native_before'][5,1]+=1.
    if bad=='model':a['native_left_geoms']=np.array([0])
    if bad=='wrench':
        # Set an actual integration input, not a claimed external_wrench label.
        mj=mujoco; binary=a['native_compiled_model']
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'m.mjb';p.write_bytes(binary.tobytes()); model=mj.MjModel.from_binary_path(str(p))
        data=mj.MjData(model);mj.mj_setState(model,data,a['native_before'][0],mj.mjtState.mjSTATE_INTEGRATION)
        data.xfrc_applied[1,1]=1.
        mj.mj_getState(model,data,a['native_before'][0],mj.mjtState.mjSTATE_INTEGRATION)
    if bad=='height':height=2.
    if bad=='terrain_label':task='slope_traversal'
    status,missing=validate_native_evidence(a,task,height)
    assert not status['verified'] and missing


def test_collection_does_not_change_live_solver_state():
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .1"><freejoint/><geom size=".1"/><geom size=".1" pos=".3 0 0"/></body></worldbody></mujoco>')
    a,b=mujoco.MjData(model),mujoco.MjData(model)
    r=NativeMujocoEvidence(model,a,root_body=1,foot_geoms=[[1],[2]],terrain_geoms=[0])
    for _ in range(20):r.step();mujoco.mj_step(model,b)
    assert np.array_equal(a.qpos,b.qpos)
    assert np.array_equal(a.qacc_warmstart,b.qacc_warmstart)


def test_callback_added_after_external_step_rejected_before_observation():
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .1"><freejoint/><geom size=".1"/><geom size=".1" pos=".3 0 0"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model)
    recorder=NativeMujocoEvidence(model,data,root_body=1,foot_geoms=[[1],[2]],terrain_geoms=[0])
    recorder.before_step()
    mujoco.mj_step(model,data)
    calls=[]
    mujoco.set_mjcb_control(lambda m,d:calls.append(d.time))
    try:
        with pytest.raises(ValueError,match='callback'):
            recorder.after_step()
        assert calls==[]
        assert len(recorder.after)==1
    finally:
        mujoco.set_mjcb_control(None)


def test_shared_compiled_model_resource_and_hash_are_only_integrity_binding(tmp_path):
    a,m=fixture(20)
    binary=a.pop('native_compiled_model')
    model=tmp_path/'shared_model.mjb';model.write_bytes(binary.tobytes())
    a['native_compiled_model_reference']=np.asarray(model.name)
    a['native_compiled_model_sha256']=np.asarray(hashlib.sha256(binary.tobytes()).hexdigest())
    a['physics_dt_s']=np.asarray(.01)
    status,missing=validate_native_evidence(a,'flat_tracking',1.,trace_path=tmp_path/'trace.npz')
    assert status['verified'],missing
    a['native_compiled_model_sha256']=np.asarray('0'*64)
    status,missing=validate_native_evidence(a,'flat_tracking',1.,trace_path=tmp_path/'trace.npz')
    assert not status['verified'] and 'integrity' in missing[0]


@pytest.mark.parametrize('artifact', ['stable_frictionless_no_actuators.npz','stable_free_root_thruster.npz','passive_gravity_compensation.npz'])
def test_frozen_independent_counterexamples_are_not_qualified(artifact):
    path=__import__('pathlib').Path(__file__).resolve().parents[2]/'quality/native_task_evidence_20261202/independent_review'/artifact
    if not path.exists():pytest.skip('independent retained counterexample not distributed with SDK')
    with np.load(path) as z:
        status,missing=validate_native_evidence(z,'flat_tracking',1.,trace_path=path)
    assert not status['verified'] and missing


def test_global_control_callback_is_not_an_independent_replay_context():
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody/></mujoco>')
    data=mujoco.MjData(model)
    mujoco.set_mjcb_control(lambda m,d:None)
    try:
        with pytest.raises(ValueError,match='callback'):
            NativeMujocoEvidence(model,data,root_body=0,foot_geoms=[[0],[1]],terrain_geoms=[2])
    finally:mujoco.set_mjcb_control(None)


def test_parent_external_model_reference_is_refused(tmp_path):
    a,_=fixture(2);binary=a.pop('native_compiled_model');(tmp_path/'outside.mjb').write_bytes(binary.tobytes());sub=tmp_path/'sub';sub.mkdir()
    a['native_compiled_model_reference']=np.asarray('../outside.mjb')
    a['native_compiled_model_sha256']=np.asarray(hashlib.sha256(binary.tobytes()).hexdigest())
    status,missing=validate_native_evidence(a,'flat_tracking',1.,trace_path=sub/'trace.npz')
    assert not status['verified'] and 'contained' in missing[0]


@pytest.mark.parametrize('which',['friction','gravity_compensation','equality','freebase_drive','frictionless_condim','contact_override'])
def test_real_model_qualification_boundaries(which):
    a,_=fixture(2)
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as directory:
        p=Path(directory)/'m.mjb';p.write_bytes(a['native_compiled_model'].tobytes());model=mujoco.MjModel.from_binary_path(str(p))
    if which=='friction':model.geom_friction[:,0]=.2
    if which=='gravity_compensation':model.body_gravcomp[1]=1
    if which=='freebase_drive':model.actuator_trnid[0,0]=0
    if which=='frictionless_condim':model.geom_condim[:]=1
    if which=='contact_override':
        model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_OVERRIDE)
        model.opt.o_friction[:2]=.2
    if which=='equality':
        # Compile a genuine world weld, rather than editing array dimensions.
        model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="plane" size="2 2 .1"/><body name="root"><freejoint/><geom size=".1"/></body></worldbody><equality><weld body1="root"/></equality></mujoco>')
    binary=np.empty(mujoco.mj_sizeModel(model),dtype=np.uint8);mujoco.mj_saveModel(model,buffer=binary);a['native_compiled_model']=binary
    status,missing=validate_native_evidence(a,'flat_tracking',1.)
    assert not status['verified'] and missing


def test_explicit_pair_cannot_override_common_friction():
    a,_=fixture(2)
    xml='''<mujoco><default><geom friction=".8 .005 .0001"/></default><worldbody>
    <geom name="floor" type="plane" size="3 3 .1"/>
    <body pos="0 0 1"><freejoint/><inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
    <body pos="0 .2 -.95"><joint name="j1"/><geom name="left" type="box" size=".2 .1 .05" mass="1"/></body>
    <body pos="0 -.2 -.95"><joint name="j2"/><geom name="right" type="box" size=".2 .1 .05" mass="1"/></body>
    </body></worldbody><actuator><motor joint="j1"/><motor joint="j2"/></actuator>
    <contact><pair geom1="floor" geom2="left" friction=".2 .2 .005 .0001 .0001"/></contact></mujoco>'''
    model=mujoco.MjModel.from_xml_string(xml)
    binary=np.empty(mujoco.mj_sizeModel(model),dtype=np.uint8);mujoco.mj_saveModel(model,buffer=binary);a['native_compiled_model']=binary
    status,missing=validate_native_evidence(a,'flat_tracking',1.)
    assert not status['verified'] and 'explicit_pair_sliding_friction' in missing[0]


def test_persistent_live_model_change_cannot_export_original_model_claim():
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .1"><freejoint/><geom size=".1"/><geom size=".1" pos=".3 0 0"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model);r=NativeMujocoEvidence(model,data,root_body=1,foot_geoms=[[1],[2]],terrain_geoms=[0])
    model.geom_friction[:,0]=.2
    with pytest.raises(ValueError,match='model_changed'):r.arrays()


def test_engine_version_mismatch_is_unqualified_not_algorithm_failure(tmp_path):
    a,meta=fixture(2);a['native_mujoco_version']=np.asarray('0.0.0')
    path=write_trace_v2(tmp_path/'other_version.npz',a,meta)
    result=evaluate_common_task_v3(path,'flat_tracking',V,1.)
    assert result['ok'] and result['task_success'] is None
    assert not result['task_evidence']['verified']
    assert 'replay_version_mismatch' in result['task_evidence']['reason']


@pytest.mark.parametrize('use_keyframe',[False,True])
def test_perturbed_episode_z_keeps_explicit_preperturbation_nominal_height(use_keyframe):
    a,_=fixture(30,perturb_z=.0008,use_keyframe=use_keyframe)
    assert a['native_root'][0,2]==pytest.approx(1.0008)
    assert a['native_nominal_qpos'][2]==1.
    status,missing=validate_native_evidence(a,'flat_tracking',1.)
    assert status['verified'],missing
    assert status['nominal_height_m']==1.
    assert 'not attested' in status['nominal_validation_scope']


@pytest.mark.parametrize('bad',['missing','nominal_hash','model_hash','wrong_H','keyframe_qpos'])
def test_nominal_binding_does_not_fallback_or_accept_false_hashes(bad):
    import json
    a,_=fixture(2,use_keyframe=(bad=='keyframe_qpos'))
    H=1.
    if bad=='missing':del a['native_nominal_qpos'];del a['native_nominal_metadata']
    if bad in ['nominal_hash','model_hash']:
        metadata=json.loads(a['native_nominal_metadata'].item())
        metadata['nominal_qpos_sha256' if bad=='nominal_hash' else 'model_sha256']='0'*64
        a['native_nominal_metadata']=np.asarray(json.dumps(metadata))
    if bad=='wrong_H':H=1.0008
    if bad=='keyframe_qpos':a['native_nominal_qpos'][2]+=.0008
    status,missing=validate_native_evidence(a,'flat_tracking',H)
    assert not status['verified'] and missing


def test_keyframe_binding_checks_all_keyframe_bytes(tmp_path):
    import json
    a,_=fixture(2,use_keyframe=True)
    p=tmp_path/'model.mjb';p.write_bytes(a['native_compiled_model'].tobytes())
    model=mujoco.MjModel.from_binary_path(str(p));model.key_ctrl[0,0]=.2
    binary=np.empty(mujoco.mj_sizeModel(model),dtype=np.uint8);mujoco.mj_saveModel(model,buffer=binary)
    a['native_compiled_model']=binary
    metadata=json.loads(a['native_nominal_metadata'].item())
    metadata['model_sha256']=hashlib.sha256(binary.tobytes()).hexdigest()
    a['native_nominal_metadata']=np.asarray(json.dumps(metadata))
    status,missing=validate_native_evidence(a,'flat_tracking',1.)
    assert not status['verified'] and 'nominal_model_source_or_state_hash_mismatch' in missing[0]


def test_constructor_copies_nominal_and_provenance_before_recorded_steps():
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom size=".1"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model);nominal=data.qpos.copy()
    source=dict(kind='external_frozen_qpos',source_id='frozen-before-trial',source_sha256='a'*64)
    recorder=NativeMujocoEvidence(model,data,root_body=1,foot_geoms=[[0],[0]],terrain_geoms=[0],nominal_qpos=nominal,nominal_source=source)
    nominal[2]=9.;source['source_id']='changed-after-construction'
    arrays=recorder.arrays()
    assert arrays['native_nominal_qpos'][2]==1.
    assert 'frozen-before-trial' in arrays['native_nominal_metadata'].item()


def test_missing_nominal_keeps_common_result_unqualified_without_initial_fallback(tmp_path):
    a,metadata=fixture(2,include_nominal=False)
    assert 'native_nominal_qpos' not in a  # model contains a keyframe, but none was explicitly bound
    path=write_trace_v2(tmp_path/'no_nominal.npz',a,metadata)
    result=evaluate_common_task_v3(path,'flat_tracking',V,1.)
    assert result['ok'] and result['task_success'] is None
    assert 'missing_preperturbation_nominal_evidence' in result['task_evidence']['reason']


def test_real_world_force_order_frame_and_mass_normalized_delta_v():
    model=mujoco.MjModel.from_xml_string('<mujoco><option timestep=".005" gravity="0 0 -9.81"/><worldbody><body pos="0 0 1"><freejoint/><geom pos="0 0 .2" size=".1" mass="2"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model);data.qpos[3:7]=[math.sqrt(.5),0,0,math.sqrt(.5)]
    mass=float(model.body_mass[1]);data.xfrc_applied[1,1]=mass*.15/.12
    for _ in range(24):mujoco.mj_step(model,data)
    mujoco.mj_forward(model,data)
    world=np.zeros(6);local=np.zeros(6)
    mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,1,world,0)
    mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,1,local,1)
    assert world[4]==pytest.approx(.15,abs=1e-12)
    assert world[3]==pytest.approx(0,abs=1e-12)
    assert local[3]==pytest.approx(.15,abs=1e-12) # root yaw90: body-x points world-y
    assert np.linalg.norm(world[:3])<1e-12 # COM is offset from body origin: body force adds no COM torque


def test_real_common_push_evidence_verifies_all_impulses_without_inventing_performance(tmp_path):
    a,meta=fixture(pushes=True);meta['task_id']='push_recovery'
    a['native_claimed_mass_kg']=np.asarray(999.) # not a trusted mass input
    status,missing=validate_native_evidence(a,'push_recovery',1.)
    assert status['verified'],missing
    push=status['push_evidence'];assert push['mass_kg']==pytest.approx(4.)
    assert push['target_body_id']==1 and push['frame']=='world'
    for pulse,sign in zip(push['pulses'],[1,-1,1]):
        assert pulse['complete'] and pulse['executed_steps']==12
        assert pulse['force_N']==pytest.approx(sign*5.)
        assert pulse['executed_duration_s']==pytest.approx(.12)
        assert pulse['impulse_Ns']==pytest.approx(sign*.6)
        assert pulse['impulse_over_mass_mps']==pytest.approx(sign*.15)
    path=write_trace_v2(tmp_path/'push_standing.npz',a,meta)
    result=evaluate_common_task_v3(path,'push_recovery',V,1.)
    assert result['ok'] and result['task_evidence']['verified']
    assert result['task_success'] is False # standing is not successful forward recovery
    flat,_=validate_native_evidence(a,'flat_tracking',1.)
    assert not flat['verified'] # push permissions must not leak into flat/stop-go


@pytest.mark.parametrize('bad',['sign','mass_scale','axis','body','torque','generalized','early','late','short','long','missing','outside'])
def test_real_incorrect_push_protocol_is_rejected(bad):
    def alter(model,data,tick):
        value=float(data.xfrc_applied[1,1])
        if bad=='sign':data.xfrc_applied[1,1]=-value
        if bad=='mass_scale':data.xfrc_applied[1,1]=value*.5
        if bad=='axis':data.xfrc_applied[1,0]=value;data.xfrc_applied[1,1]=0
        if bad=='body':data.xfrc_applied[2,1]=value;data.xfrc_applied[1,1]=0
        if bad=='torque' and tick==400:data.xfrc_applied[1,5]=.01
        if bad=='generalized' and tick==400:data.qfrc_applied[1]=.01
        if bad=='early' and tick==399:data.xfrc_applied[1,1]=5.
        if bad=='late' and tick==400:data.xfrc_applied[1,1]=0.
        if bad=='short' and tick==411:data.xfrc_applied[1,1]=0.
        if bad=='long' and tick==412:data.xfrc_applied[1,1]=5.
        if bad=='missing':data.xfrc_applied[:]=0.
        if bad=='outside' and tick==1:data.xfrc_applied[1,0]=.01
    a,_=fixture(430,pushes=True,push_mutator=alter)
    status,missing=validate_native_evidence(a,'push_recovery',1.)
    assert not status['verified'] and 'push_' in missing[0],(bad,status)


def test_push_early_termination_checks_only_actual_executed_prefix():
    a,_=fixture(405,pushes=True)
    status,missing=validate_native_evidence(a,'push_recovery',1.)
    assert status['verified'],missing
    pulses=status['push_evidence']['pulses']
    assert pulses[0]['executed_steps']==5 and not pulses[0]['complete']
    assert pulses[0]['impulse_Ns']==pytest.approx(.25)
    assert pulses[1]['executed_steps']==pulses[2]['executed_steps']==0


def test_push_clock_uses_episode_origin_not_absolute_simulation_time():
    a,_=fixture(430,pushes=True,clock_origin=100.)
    status,missing=validate_native_evidence(a,'push_recovery',1.)
    assert status['verified'],missing
    assert status['push_evidence']['episode_clock_origin_s']==100.
    assert status['push_evidence']['pulses'][0]['impulse_over_mass_mps']==pytest.approx(.15)


def test_unrepresentable_push_boundary_fails_closed_without_duration_relaxation():
    a,_=fixture(2,physics_dt=.007)
    status,missing=validate_native_evidence(a,'push_recovery',1.)
    assert not status['verified'] and 'push_schedule_not_on_physics_grid' in missing[0]


def test_compressed_native_timelines_are_read_once_not_reinflated_per_tick(tmp_path):
    from collections import Counter
    a,meta=fixture(430,pushes=True);meta['task_id']='push_recovery'
    path=write_trace_v2(tmp_path/'actual_compressed_trace.npz',a,meta)
    with np.load(path,allow_pickle=False) as archive:
        class CountedArchive:
            def __init__(self):self.reads=Counter()
            def __contains__(self,key):return key in archive
            def __getitem__(self,key):self.reads[key]+=1;return archive[key]
        counted=CountedArchive()
        status,missing=validate_native_evidence(counted,'push_recovery',1.,trace_path=path)
        assert status['verified'],missing
        for key in ['native_root','native_quat','native_support']:assert counted.reads[key]==1


@pytest.mark.parametrize('site_transmission', [False, True])
def test_real_engine_numpy_transmission_enum_gate(site_transmission):
    # No mj_copyData dependency: this early-gate regression runs on3.3.4 and
    #3.17.0. Valid joint actuation must reach the independent nominal gate;
    # real site actuation must stop at the transmission gate.
    import ast, inspect
    source=ast.parse(inspect.getsource(fixture))
    xml=next(n.value for n in ast.walk(source) if isinstance(n,ast.Constant) and isinstance(n.value,str) and '<mujoco>' in n.value)
    if site_transmission:
        xml=xml.replace('<freejoint/>','<freejoint/><site name="drive"/>')
        xml=xml.replace('<motor joint="left_joint"/>','<motor site="drive" gear="1 0 0 0 0 0"/>')
    m=mujoco.MjModel.from_xml_string(xml)
    binary=np.empty(mujoco.mj_sizeModel(m),dtype=np.uint8);mujoco.mj_saveModel(m,buffer=binary)
    z=dict(native_schema=np.asarray('openmotion.native_mujoco_replay.v1'),
        native_mujoco_version=np.asarray(mujoco.__version__),native_compiled_model=binary,
        native_root_body=np.asarray(1),native_left_geoms=np.asarray([1]),
        native_right_geoms=np.asarray([2]),native_terrain_geoms=np.asarray([0]))
    status,missing=validate_native_evidence(z,'flat_tracking',1.)
    expected='nonjoint_actuation_unsupported' if site_transmission else 'missing_preperturbation_nominal_evidence'
    assert not status['verified'] and expected in missing[0],(m.actuator_trntype,status,missing)
