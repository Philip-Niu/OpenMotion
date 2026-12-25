"""Real CPU contacts: native self collisions versus common environment material."""
import hashlib
import numpy as np
import pytest

from openmotion.bench.native_mujoco_evidence import NativeMujocoEvidence, validate_native_evidence

mj = pytest.importorskip('mujoco')


def recorded(*, self_friction='.8', ground_dim=3, ground_friction='.8',
             nonfoot_ground=False, fixed_ground=False):
    floor='<geom name="floor" type="plane" size="10 10 .1"/>'
    if fixed_ground:
        floor='<body name="fixed_parent"><body name="fixed_child">'+floor+'</body></body>'
    extra=('<geom name="trunk_ground" pos="0 0 -.95" type="sphere" size=".05"/>'
           if nonfoot_ground else '')
    pair_geom='trunk_ground' if nonfoot_ground else 'left'
    xml=f'''<mujoco><option timestep=".002" gravity="0 0 -9.81"/>
    <default><geom friction=".8 .005 .0001"/></default><worldbody>{floor}
    <body name="robot" pos="0 0 1"><freejoint/>
      <inertial pos="0 0 0" mass="2" diaginertia=".1 .1 .1"/>{extra}
      <body pos="0 .2 -.95"><joint name="lj" axis="0 1 0"/>
        <geom name="left" type="box" size=".2 .1 .05" mass="1"/></body>
      <body pos="0 -.2 -.95"><joint name="rj" axis="0 1 0"/>
        <geom name="right" type="box" size=".2 .1 .05" mass="1"/></body>
      <body pos="0 .09 -.4"><joint name="aj" axis="0 1 0"/>
        <geom name="arm" size=".1" mass=".1"/></body>
      <body pos="0 -.09 -.4"><joint name="bj" axis="0 1 0"/>
        <geom name="thigh" size=".1" mass=".1"/></body>
    </body></worldbody><actuator><motor joint="lj"/><motor joint="rj"/></actuator>
    <contact><pair geom1="arm" geom2="thigh" condim="1"
      friction="{self_friction} {self_friction} .005 .0001 .0001"/>
    <pair geom1="floor" geom2="{pair_geom}" condim="{ground_dim}"
      friction="{ground_friction} {ground_friction} .005 .0001 .0001"/></contact></mujoco>'''
    m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m)
    gid=lambda name:mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,name)
    root=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'robot')
    rec=NativeMujocoEvidence(m,d,root_body=root,foot_geoms=[[gid('left')],[gid('right')]],
        terrain_geoms=[gid('floor')],nominal_qpos=d.qpos.copy(),
        nominal_source=dict(kind='external_frozen_qpos',source_id='contact-scope-fixture',
            source_sha256=hashlib.sha256(xml.encode()).hexdigest()))
    for _ in range(10):rec.step()
    z=rec.arrays();p=z['native_physical']
    z.update(time_s=p[:,0],root=z['native_root'],quat_wxyz=z['native_quat'],
        qpos=p[:,1:1+m.nq],qvel=p[:,1+m.nq:1+m.nq+m.nv],contacts=z['native_support'],
        initial_qpos=p[0,1:1+m.nq],initial_qvel=p[0,1+m.nq:1+m.nq+m.nv])
    self_rows=np.where(((z['native_contact_rows'][:,0]==gid('arm')) &
                       (z['native_contact_rows'][:,1]==gid('thigh'))) |
                      ((z['native_contact_rows'][:,0]==gid('thigh')) &
                       (z['native_contact_rows'][:,1]==gid('arm'))))[0]
    assert len(self_rows)>0 and np.any(z['native_contact_rows'][self_rows,6]>0)
    assert z['native_support'].any()
    return z,self_rows


@pytest.mark.parametrize('self_friction,fixed_ground',[('.8',False),('.2',False),('.2',True)])
def test_native_normal_only_self_contact_preserves_physics(self_friction,fixed_ground):
    z,rows=recorded(self_friction=self_friction,fixed_ground=fixed_ground)
    status,missing=validate_native_evidence(z,'flat_tracking',1.)
    assert status['verified'],missing
    assert status['contact_scope_observations']['self']==len(rows)
    assert status['contact_scope_observations']['environment']>0
    assert sum(status['contact_scope_observations'].values())==len(z['native_contact_rows'])


@pytest.mark.parametrize('nonfoot',[False,True])
def test_normal_only_environment_contact_is_still_rejected(nonfoot):
    z,_=recorded(ground_dim=1,nonfoot_ground=nonfoot)
    status,missing=validate_native_evidence(z,'flat_tracking',1.)
    assert not status['verified'] and 'effective_contact_friction' in missing[0]


def test_explicit_environment_material_is_still_rejected():
    z,_=recorded(ground_friction='.2')
    status,missing=validate_native_evidence(z,'flat_tracking',1.)
    assert not status['verified'] and 'explicit_pair_sliding_friction' in missing[0]


def test_self_contact_force_is_replayed_not_discarded():
    z,rows=recorded(self_friction='.2')
    z['native_contact_rows'][rows[0],6]+=1
    status,missing=validate_native_evidence(z,'flat_tracking',1.)
    assert not status['verified'] and 'native_contact_force_mismatch' in missing[0]


def test_self_geom_cannot_be_relabelled_as_terrain():
    z,rows=recorded()
    z['native_terrain_geoms']=np.r_[z['native_terrain_geoms'],int(z['native_contact_rows'][rows[0],0])]
    status,missing=validate_native_evidence(z,'flat_tracking',1.)
    assert not status['verified'] and 'incomplete_actual_scene_geometry' in missing[0]
