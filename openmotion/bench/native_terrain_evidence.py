"""Compiled geometry checks for the frozen figure1_final_v2 terrain scenes.

Names identify candidate geoms only: every actual pose/type/extent is checked.
The declared rough seed is reproducible input, not producer-origin attestation.
"""
import json
import math
import numpy as np

TASKS = {'slope_traversal': 'ramp', 'step_traversal': 'steps', 'rough_traversal': 'rough'}
VALIDATOR_ID = 'openmotion.native_mujoco_terrain_evidence.v4'


def expected_boxes(task_id, H, origin_xy, seed):
    """Independent transcription of frozen make_scene(difficulty=1) geometry."""
    boxes = {}
    def box(name, pos, size, quat=(1, 0, 0, 0)):
        boxes[name] = (np.asarray(pos)+np.r_[origin_xy, 0.], size, quat)
    start = .8*H
    if task_id == 'slope_traversal':
        a = math.radians(8); length = 4*H; thick = .05*H
        box('bench_ramp', [start+length/2, 0, length*math.tan(a)/2-thick/math.cos(a)],
            [length/(2*math.cos(a)), 2*H, thick], [math.cos(a/2), 0, -math.sin(a/2), 0])
        height = length*math.tan(a)
        box('bench_ramp_exit', [24.8*H, 0, height/2], [20*H, 2*H, height/2])
    elif task_id == 'step_traversal':
        for i in range(4):
            height = (i+1)*.06*H; width = .55*H
            box(f'bench_step_{i}', [start+(i+.5)*width, 0, height/2], [width/2, 2*H, height/2])
        box('bench_steps_exit', [23*H, 0, .12*H], [20*H, 2*H, .12*H])
    elif task_id == 'rough_traversal':
        rng = np.random.default_rng(seed+47000); tile = .3*H
        for i in range(12):
            for j in range(10):
                h = rng.uniform(.005, .05)*H
                box(f'bench_tile_{i}_{j}', [start+(i+.5)*tile, (j-4.5)*tile, h/2], [tile/2, tile/2, h/2])
    else:
        raise ValueError('unsupported_native_terrain_task')
    return boxes


def validate_geometry(mj, model, terrain, task_id, H, nominal_data, root, metadata, feet):
    def require(ok, label):
        if not ok: raise ValueError(label)
    require(isinstance(metadata, dict) and metadata.get('schema') == 'openmotion.native_terrain.v1', 'native_terrain_metadata_schema')
    require(metadata.get('task_id') == task_id, 'native_terrain_task_mismatch')
    seed = metadata.get('seed')
    require(isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed < 2**63-47000, 'native_terrain_seed')
    origin = nominal_data.xpos[root, :2]
    claimed_origin = np.asarray(metadata.get('origin_xy', []), dtype=float)
    require(claimed_origin.shape == (2,) and np.allclose(claimed_origin, origin, rtol=0, atol=1e-9), 'native_terrain_nominal_origin_mismatch')
    expected = expected_boxes(task_id, H, origin, seed)
    found = set(); floors = set()
    for g in terrain:
        # A box with unused collision bits is physically transparent even when
        # its declared contype is nonzero. Check each actual foot's route.
        for foot in feet:
            def can_contact(f):
                explicit = np.any(((model.pair_geom1 == g) & (model.pair_geom2 == f)) |
                                  ((model.pair_geom2 == g) & (model.pair_geom1 == f)))
                bodies = sorted([int(model.geom_bodyid[g]), int(model.geom_bodyid[f])])
                signature = (bodies[0] << 16) + bodies[1]
                excluded = signature in model.exclude_signature
                masks = ((int(model.geom_contype[g]) & int(model.geom_conaffinity[f])) or
                         (int(model.geom_contype[f]) & int(model.geom_conaffinity[g])))
                return explicit or (bool(masks) and not excluded)
            require(any(can_contact(f) for f in foot), 'native_terrain_foot_collision_unavailable')
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, g)
        if name in expected:
            pos, size, quat = expected[name]
            require(model.geom_type[g] == mj.mjtGeom.mjGEOM_BOX, 'native_terrain_box_type')
            for actual, wanted, label in [(nominal_data.geom_xpos[g], pos, 'position'), (model.geom_size[g], size, 'size')]:
                require(np.allclose(actual, wanted, rtol=0, atol=1e-9), 'native_terrain_'+label+'_mismatch:'+name)
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation, np.asarray(quat,dtype=float))
            require(np.allclose(nominal_data.geom_xmat[g],rotation,rtol=0,atol=1e-9), 'native_terrain_orientation_mismatch:'+name)
            require(model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0, 'native_terrain_collision_disabled')
            found.add(name)
        else:
            require(model.geom_type[g] == mj.mjtGeom.mjGEOM_PLANE and
                    np.allclose(nominal_data.geom_xmat[g].reshape(3,3)[:,2], [0,0,1], rtol=0, atol=1e-12) and
                    abs(nominal_data.geom_xpos[g,2]) < 1e-12, 'unexpected_native_terrain_geometry')
            require(model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0, 'native_floor_collision_disabled')
            floors.add(g)
    require(found == set(expected) and bool(floors), 'native_terrain_geometry_incomplete')
    return {'schema': 'openmotion.native_terrain.v1', 'terrain': TASKS[task_id], 'seed': seed,
            'origin_xy': origin.tolist(), 'difficulty': 1., 'added_geometries': len(found),
            'level_floor_geometries': len(floors), 'geometry_verified': True,
            'scope': 'actual compiled geometry matches frozen dimensions and seeded profile; no controller terrain-perception claim'}
