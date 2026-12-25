"""Real MuJoCo scene/replay acceptance; standing is never traversal success."""
import hashlib
import json
import numpy as np
import pytest
from test_native_mujoco_evidence import fixture
from openmotion.bench.native_mujoco_evidence import NativeMujocoEvidence, validate_native_evidence
from openmotion.bench.native_terrain_evidence import expected_boxes

mj = pytest.importorskip('mujoco')


def terrain_fixture(task, bad=None):
    # Use the same physical driven free-root robot, then append actual static
    # world boxes with MjSpec. The fixture stays at the level start floor.
    import ast, inspect
    tree=ast.parse(inspect.getsource(fixture))
    xml=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str) and '<mujoco>' in n.value)
    from types import SimpleNamespace
    from openmotion.bench.terrain_matrix import make_scene
    original=mj.MjModel.from_xml_string(xml)
    env=SimpleNamespace(model=original,model_xml=xml,model_assets={},
        profile=SimpleNamespace(standing_qpos=original.qpos0.copy(),trunk_body=1))
    robot=SimpleNamespace(env=env)
    seed=93510
    terrain_name={'slope_traversal':'ramp','step_traversal':'steps','rough_traversal':'rough'}[task]
    make_scene(robot,terrain_name,seed)
    model=env.model
    for g in range(model.ngeom):
        name=mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,g) or ''
        if not name.startswith('bench_'):continue
        if bad=='height':model.geom_size[g,2]*=1.2
        if bad=='position':model.geom_pos[g,0]+=.01
        if bad=='angle':model.geom_quat[g]=[1,0,0,0]
        if bad=='material':model.geom_friction[g,0]=.7
        if bad=='transparent':model.geom_contype[g]=1024;model.geom_conaffinity[g]=1024
    d=mj.MjData(model);nominal=d.qpos.copy()
    if bad=='no_contact':d.qpos[2]+=10
    terrain=np.flatnonzero(model.geom_bodyid==0)
    feet=[[mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,n)] for n in ['left','right']]
    rec=NativeMujocoEvidence(model,d,root_body=1,foot_geoms=feet,terrain_geoms=terrain,
        nominal_qpos=nominal,nominal_source=dict(kind='external_frozen_qpos',source_id='test',source_sha256=hashlib.sha256(b'test').hexdigest()))
    for _ in range(15):rec.step()
    z=rec.arrays();p=z['native_physical'];n=len(p)
    z.update(time_s=p[:,0],root=z['native_root'],quat_wxyz=z['native_quat'],qpos=p[:,1:1+model.nq],qvel=p[:,1+model.nq:1+model.nq+model.nv],contacts=z['native_support'],initial_qpos=p[0,1:1+model.nq],initial_qvel=p[0,1+model.nq:1+model.nq+model.nv])
    z['native_terrain_metadata']=np.asarray(json.dumps(dict(schema='openmotion.native_terrain.v1',task_id=task,seed=seed+(bad=='seed'),origin_xy=[.01 if bad=='origin' else 0.,0.])))
    if bad=='missing_geom':z['native_terrain_geoms']=terrain[:-1]
    if bad=='contact_force':z['native_contact_rows'][0,-6]+=1
    return z


@pytest.mark.parametrize('task',['slope_traversal','step_traversal','rough_traversal'])
def test_actual_frozen_terrain_standing_valid_evidence(task):
    status,missing=validate_native_evidence(terrain_fixture(task),task,1.)
    assert status['verified'],missing
    assert status['terrain_evidence']['geometry_verified']
    assert not status['gait_classified']


@pytest.mark.parametrize('bad',['height','position','material','origin','missing_geom','no_contact','contact_force','transparent'])
def test_actual_steps_invalid_evidence(bad):
    status,missing=validate_native_evidence(terrain_fixture('step_traversal',bad),'step_traversal',1.)
    assert not status['verified'] and missing


@pytest.mark.parametrize('task,bad',[('slope_traversal','angle'),('rough_traversal','seed')])
def test_slope_and_seeded_rough_are_not_labels(task,bad):
    status,missing=validate_native_evidence(terrain_fixture(task,bad),task,1.)
    assert not status['verified'] and missing


def test_rough_generator_matches_independent_pcg64_draw():
    # Independently check order, normalized extents, and displaced origin.
    rng=np.random.Generator(np.random.PCG64(93510+47000))
    heights=rng.uniform(.005,.05,120)*.7925
    boxes=expected_boxes('rough_traversal',.7925,[2.,-3.],93510)
    pos,size,_=boxes['bench_tile_11_9']
    assert size[2]==heights[-1]/2
    assert np.allclose(pos,[2.+(.8+11.5*.3)*.7925,-3.+4.5*.3*.7925,heights[-1]/2])
