"""Actual CPU MuJoCo topology/replay tests; standing is not task success."""
import hashlib
import numpy as np
import pytest
from openmotion.bench.native_mujoco_evidence import NativeMujocoEvidence, validate_native_evidence
from openmotion.bench.native_terrain_evidence import expected_boxes

mj = pytest.importorskip('mujoco')


def record(*, equality='', ground=None, extra='', tendon='', contact='', omit_ground=False, mutate=None, terrain_metadata=None):
    floor='<geom name="floor" type="plane" size="20 20 .1"/>'
    if ground is None: ground=floor
    xml=f'''<mujoco><option timestep=".01" gravity="0 0 -9.81"/>
    <default><geom friction=".8 .005 .0001"/></default><worldbody>{ground}
    <site name="worldsite"/>
    <body name="root" pos="0 0 1"><freejoint/>
      <inertial pos="0 0 0" mass="2" diaginertia=".1 .1 .1"/>
      <site name="rootsite"/><site name="rootsite2" pos=".1 0 0"/>
      <body name="leftbody" pos="0 .2 -.95"><joint name="left_joint" axis="0 1 0"/>
        <geom name="left" type="box" size=".2 .1 .05" mass="1"/>
        <site name="leftsite" pos="0 -.2 .95"/></body>
      <body name="rightbody" pos="0 -.2 -.95"><joint name="right_joint" axis="0 1 0"/>
        <geom name="right" type="box" size=".2 .1 .05" mass="1"/>
        <site name="rightsite" pos="0 .2 .95"/></body>
    </body>{extra}</worldbody><actuator><motor joint="left_joint"/><motor joint="right_joint"/></actuator>
    {('<equality>'+equality+'</equality>') if equality else ''}{tendon}{contact}</mujoco>'''
    model=mj.MjModel.from_xml_string(xml); data=mj.MjData(model)
    gid=lambda name:mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,name)
    root=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,'root')
    terrain=[g for g in range(model.ngeom) if g not in [gid('left'),gid('right')]]
    if omit_ground: terrain=[gid('floor')]
    rec=NativeMujocoEvidence(model,data,root_body=root,
        foot_geoms=[[gid('left')],[gid('right')]],terrain_geoms=terrain,
        terrain_metadata=terrain_metadata,nominal_qpos=data.qpos.copy(),nominal_source=dict(kind='external_frozen_qpos',
        source_id='topology-physical-fixture',source_sha256=hashlib.sha256(b'topology-fixture').hexdigest()))
    for _ in range(30): rec.step()
    z=rec.arrays(); p=z['native_physical']
    z.update(time_s=p[:,0],root=z['native_root'],quat_wxyz=z['native_quat'],
        qpos=p[:,1:1+model.nq],qvel=p[:,1+model.nq:1+model.nq+model.nv],
        contacts=z['native_support'],initial_qpos=p[0,1:1+model.nq],
        initial_qvel=p[0,1+model.nq:1+model.nq+model.nv])
    if mutate: mutate(model,z)
    return z


def check(z, expected):
    status,missing=validate_native_evidence(z,'flat_tracking',1.)
    assert status['verified'] is expected,(status,missing)
    if expected:
        assert np.any(z['native_support']), 'fixture must actually contact terrain'
    else: assert missing


@pytest.mark.parametrize('eq',[
    '<joint joint1="left_joint" joint2="right_joint"/>',
    '<joint joint1="left_joint"/>',
    '<joint joint1="left_joint" active="false"/>',
    '<connect body1="leftbody" body2="rightbody" anchor="0 0 1"/>',
    '<weld body1="leftbody" body2="rightbody"/>',
    '<connect site1="leftsite" site2="rightsite"/>',
    '<weld site1="leftsite" site2="rightsite"/>',
])
def test_internal_equalities_actual_replay(eq):
    check(record(equality=eq),True)


@pytest.mark.parametrize('eq',[
    '<weld body1="root"/>', '<connect body1="root" anchor="0 0 1"/>',
    '<weld site1="rootsite" site2="worldsite"/>',
    '<connect site1="rootsite" site2="worldsite"/>',
    '<weld site1="rootsite" site2="rootsite2"/>',
    '<connect site1="rootsite" site2="rootsite2"/>',
    '<weld body1="leftbody" body2="groundbody"/>',
])
def test_world_anchors_or_degenerate_same_body_rejected(eq):
    extra='<body name="groundbody"/>' if 'groundbody' in eq else ''
    check(record(equality=eq,extra=extra),False)


FLOOR='<geom name="floor" type="plane" size="20 20 .1"/>'


def test_multilevel_fixed_ground_fk_compensation_is_legal():
    ground='<body pos="0 0 .4" euler="0 0 30"><body pos="0 0 -.4" euler="0 0 -30">'+FLOOR+'</body></body>'
    check(record(ground=ground),True)


@pytest.mark.parametrize('pose',['pos="0 0 .01"','euler="0 3 0"'])
def test_local_flat_but_world_nonflat_ground_rejected(pose):
    check(record(ground=f'<body {pose}>{FLOOR}</body>'),False)


def test_jointless_ground_child_under_dynamic_parent_rejected():
    # MuJoCo itself forbids a plane on a moving body; use a real moving box
    # whose top surface is z=0 so compilation, not the engine, reaches our gate.
    ground='<body><joint type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/><body pos="0 0 -.1"><geom name="floor" type="box" size="20 20 .1"/></body></body>'
    check(record(ground=ground),False)


def test_undeclared_nonrobot_geom_rejected():
    check(record(extra='<geom name="hidden" type="plane" size="20 20 .1"/>',omit_ground=True),False)


def test_passive_world_tendon_without_tendon_actuator_rejected():
    tendon='<tendon><spatial stiffness="10" springlength="1"><site site="worldsite"/><site site="rootsite"/></spatial></tendon>'
    check(record(tendon=tendon),False)


@pytest.mark.parametrize('array,row',[('native_after',0),('native_before',10)])
def test_equality_activation_journal_override_rejected(array,row):
    def change(model,z):
        data=mj.MjData(model)
        mj.mj_setState(model,data,z[array][row],mj.mjtState.mjSTATE_INTEGRATION)
        data.eq_active[0]=0
        mj.mj_getState(model,data,z[array][row],mj.mjtState.mjSTATE_INTEGRATION)
    z=record(equality='<joint joint1="left_joint"/>',mutate=change)
    status,missing=validate_native_evidence(z,'flat_tracking',1.)
    assert not status['verified'] and any('runtime_equality_override' in x for x in missing),(status,missing)


def terrain_record(exclude=False):
    # Frozen scene dimensions come from the independent scene specification;
    # compiled FK and collision routes are exercised by the real engine.
    boxes=expected_boxes('step_traversal',1.,[0.,0.],93510)
    geoms=FLOOR
    for name,(pos,size,quat) in boxes.items():
        fmt=lambda x:' '.join(map(str,x))
        geoms+=f'<geom name="{name}" type="box" pos="{fmt(pos)}" size="{fmt(size)}" quat="{fmt(quat)}"/>'
    ground='<body name="groundparent" pos="0 0 .4"><body name="groundchild" pos="0 0 -.4">'+geoms+'</body></body>'
    contact='<contact><exclude body1="groundchild" body2="leftbody"/></contact>' if exclude else ''
    return record(ground=ground,contact=contact,terrain_metadata=dict(
        schema='openmotion.native_terrain.v1',task_id='step_traversal',seed=93510,origin_xy=[0.,0.]))


def test_terrain_fixed_parent_actual_world_geometry_replays():
    z=terrain_record()
    status,missing=validate_native_evidence(z,'step_traversal',1.)
    assert status['verified'],(status,missing)
    assert status['terrain_evidence']['geometry_verified']


def test_terrain_actual_body_pair_exclusion_is_rejected():
    z=terrain_record(exclude=True)
    # Right support remains real, so this is a per-terrain collision-route test,
    # rather than a globally unsupported or no-contact fixture.
    assert np.any(z['native_support'][:,1])
    status,missing=validate_native_evidence(z,'step_traversal',1.)
    assert not status['verified'] and any('collision_unavailable' in x for x in missing),(status,missing)
