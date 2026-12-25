"""Presentation curriculum v1: traversable geometry with real gaps and moving supports.

This is a separate task profile, not a revision of the frozen challenge cohort.

The progression is a display curriculum, not an empirically calibrated score.
Native robot indices and contact templates are retained. All new geoms live in
appended world child bodies, so robot geom indices do not move when a course is
added. Platform motion is prescribed kinematics, never an extra robot joint.
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from openmotion.sim.terrain_contacts import floor_geom_names


LEVELS = ('flat', 'ramp', 'stairs', 'rough', 'low_obstacles', 'narrow_bridge',
          'stepping_stones', 'moving_platform', 'swing_bridge', 'parkour_combo')
PREFIX = 'om_showcase_'
RECEIVER_Z_H = -.55
PARAMETERS = {
    'flat': {'course_width_H': 3.},
    'ramp': {'rise_H': .22, 'run_each_H': 2.25, 'slope_degrees': math.degrees(math.atan(.22/2.25))},
    'stairs': {'step_rise_H': .045, 'tread_H': .56, 'maximum_top_H': .18},
    'rough': {'tile_H': .3, 'height_range_H': [.01, .06], 'geometry_seed': 20261002},
    'low_obstacles': {'bar_heights_H': [.025, .035, .045, .055], 'bar_width_H': .08},
    'narrow_bridge': {'deck_width_H': 1.2, 'entry_exit_gap_H': .05, 'deck_top_H': .01},
    'stepping_stones': {'stone_length_H': .55, 'stone_width_H': 1.2, 'spacing_H': .60,
                        'alternating_y_H': .04, 'inter_stone_gap_H': .05,
                        'top_heights_H': [.015, .025, .035, .025, .035, .025, .015]},
    'moving_platform': {'platform_lengths_H': [1.55, 1.75], 'width_H': 1.3,
                        'translation_x_amplitudes_H': [.06, .08], 'periods_s': [3.2, 3.8],
                        'vertical_amplitude_H': .01},
    'swing_bridge': {'deck_width_H': 1.2, 'entry_exit_gap_H': .05, 'sway_y_H': .035,
                     'roll_degrees': 2., 'pitch_degrees': .7, 'period_s': 3.6},
    'parkour_combo': {'ramp_rise_H': .06, 'stone_top_H': .06, 'moving_tile_xy_amplitude_H': .025,
                      'moving_tile_period_s': 3.2, 'final_sway_roll_degrees': 1.5,
                      'support_width_H': 1.3, 'static_gap_H': .05},
}


def _quat_multiply(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return np.array([w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
                     w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v])


def _euler_quat(angles):
    result = np.array([1., 0., 0., 0.])
    for axis, angle in enumerate(angles):
        part = np.zeros(4)
        part[0], part[axis+1] = math.cos(angle/2), math.sin(angle/2)
        result = _quat_multiply(result, part)
    return result


def _pose(scene, support, t):
    center = np.asarray(support['center_m'], dtype=float).copy()
    quat = np.asarray(support['quat'], dtype=float).copy()
    motion = support.get('motion')
    if motion:
        phase = 2*math.pi*float(t)/motion['period_s'] + motion.get('phase_rad', 0.)
        center += float(scene['height_m'])*np.asarray(motion.get('translation_amplitude_H', [0, 0, 0]))*math.sin(phase)
        angles = np.radians(motion.get('rotation_amplitude_deg', [0, 0, 0]))*math.sin(phase)
        quat = _quat_multiply(quat, _euler_quat(angles))
    return center, quat/np.linalg.norm(quat)


def _copy_contact_templates(spec, floor_names, recipient_names):
    """Clone exact native explicit pairs onto static and mocap course geoms."""
    templates = {}
    world_names = {geom.name for geom in spec.worldbody.geoms}
    scalar = ('condim', 'margin', 'gap', 'adhesion')
    vector = ('friction', 'solref', 'solreffriction', 'solimp')
    originals = list(spec.pairs)
    for pair in originals:
        ends = (pair.geomname1, pair.geomname2)
        if sum(name in floor_names for name in ends) != 1:
            continue
        floor_at = 0 if ends[0] in floor_names else 1
        robot_geom = ends[1-floor_at]
        if robot_geom in world_names:
            continue
        values = {name: getattr(pair, name) for name in scalar}
        values.update({name: getattr(pair, name).tolist() for name in vector})
        if robot_geom in templates and templates[robot_geom][1] != values:
            raise ValueError(f'Conflicting native floor contacts for {robot_geom}')
        templates[robot_geom] = (floor_at, values)
    existing = {frozenset((pair.geomname1, pair.geomname2)) for pair in originals}
    added = []
    for template_index, (robot_geom, (floor_at, values)) in enumerate(templates.items()):
        for surface_index, name in enumerate(recipient_names):
            pair_key = frozenset((robot_geom, name))
            if pair_key in existing:
                continue
            ends = [robot_geom, robot_geom]
            ends[floor_at] = name
            pair_name = f'{PREFIX}contact_{template_index}_{surface_index}'
            spec.add_pair(name=pair_name, geomname1=ends[0], geomname2=ends[1], **values)
            added.append(pair_name)
            existing.add(pair_key)
    return added


def _set_style(spec, H, origin):
    texture = spec.add_texture(name=PREFIX+'grid', type=mujoco.mjtTexture.mjTEXTURE_2D,
                               builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                               rgb1=[.72, .74, .76], rgb2=[.77, .79, .81], width=256, height=256)
    material = spec.add_material(name=PREFIX+'surface', rgba=[1, 1, 1, 1],
                                 texuniform=True, texrepeat=[2/H, 2/H],
                                 reflectance=.05, shininess=.15, specular=.15)
    material.textures[0] = texture.name
    skyboxes = [item for item in spec.textures if item.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX]
    if not skyboxes:
        skyboxes = [spec.add_texture(name=PREFIX+'sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX)]
    for sky in skyboxes:
        sky.file = ''
        sky.cubefiles = ['', '', '', '', '', '']
        sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
        sky.rgb1, sky.rgb2 = [.88, .90, .93], [.96, .97, .98]
        sky.width, sky.height = 512, 3072
    for light in spec.lights:
        light.active = False
    for index, (position, direction, diffuse) in enumerate([
            ([1, -3, 7], [.1, .3, -1], [.65, .65, .65]),
            ([5, 4, 5], [-.3, -.4, -1], [.3, .3, .3])]):
        spec.worldbody.add_light(name=f'{PREFIX}light_{index}',
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=[origin[0]+position[0]*H, origin[1]+position[1]*H, position[2]*H],
            dir=direction, diffuse=diffuse, ambient=[.12, .12, .12],
            specular=[.1, .1, .1], castshadow=index == 0)
    spec.visual.headlight.active = 1
    spec.visual.headlight.ambient = [.4, .4, .4]
    spec.visual.headlight.diffuse = [.5, .5, .5]
    spec.visual.headlight.specular = [.1, .1, .1]
    spec.visual.rgba.haze = [.88, .90, .93, 1.]
    spec.visual.map.fogstart = 10.
    spec.visual.map.fogend = 30.
    return material.name


def create_arena(model_path, H, origin_xy, level):
    """Compile a course while keeping all existing robot indices unchanged.

    ``level`` is 1..10 or a slug in LEVELS. H is the robot's nominal trunk
    height in metres; origin_xy is the starting trunk position in world metres.
    Scene dictionaries are JSON serializable. Call apply_motion at t=0 after
    every reset and before each physics step; record both mocap arrays in traces.
    """
    H = float(H)
    origin = np.asarray(origin_xy, dtype=float)
    if not np.isfinite(H) or H <= 0 or origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError('H must be positive and origin_xy must contain two finite values')
    if isinstance(level, (int, np.integer)):
        if not 1 <= int(level) <= len(LEVELS):
            raise ValueError('Level must be 1..10')
        level = LEVELS[int(level)-1]
    if level not in LEVELS:
        raise ValueError(f'Unknown showcase level: {level}')
    spec = mujoco.MjSpec.from_file(str(Path(model_path).resolve()))
    # Keep this spec uncompiled until the floor has been converted. MuJoCo's
    # compiled-spec cache can retain an inferred hfield type after type/name
    # assignments (the native T1 floor), producing a stale hfieldid error.
    original = mujoco.MjModel.from_xml_path(str(Path(model_path).resolve()))
    if any(item.name.startswith(PREFIX) for item in spec.geoms):
        raise ValueError('Refusing to add a second arena to an arena model')
    material = _set_style(spec, H, origin)
    floors = floor_geom_names(spec)
    floor_objects = [geom for geom in spec.worldbody.geoms if geom.name in floors]
    for index, geom in enumerate(floor_objects):
        if not geom.name:
            geom.name = f'{PREFIX}native_floor_{index}'
    floors = {geom.name for geom in floor_objects}
    # Keep the original named ground as the low receiving surface. Additional
    # original world collision geoms are retained out of the way, preserving
    # their ids and pair declarations instead of duplicating coincident floors.
    receiver = next((geom for geom in floor_objects if geom.type == mujoco.mjtGeom.mjGEOM_PLANE),
                    floor_objects[0] if floor_objects else None)
    if receiver is None:
        receiver_body = spec.worldbody.add_body(name=PREFIX+'receiver_body')
        receiver = receiver_body.add_geom(name=PREFIX+'receiver', type=mujoco.mjtGeom.mjGEOM_PLANE,
                                           size=[0, 0, .1*H], mass=0, density=0)
    for geom in floor_objects:
        if geom is receiver:
            continue
        geom.pos = [origin[0], origin[1], -100*H]
        geom.rgba = [0, 0, 0, 0]
    receiver.type = mujoco.mjtGeom.mjGEOM_PLANE
    receiver.pos = [origin[0], origin[1], RECEIVER_Z_H*H]
    receiver.quat = [1, 0, 0, 0]
    receiver.size = [0, 0, .1*H]
    receiver.hfieldname = receiver.meshname = ''
    receiver.material = material
    receiver.rgba = [1, 1, 1, 1]
    receiver.friction = [.8, .005, .0001]
    supports = []
    added_mocap = []

    def box(name, center, half_size, *, quat=(1, 0, 0, 0), motion=None):
        full_name = PREFIX+name
        position = [origin[0]+center[0]*H, origin[1]+center[1]*H, center[2]*H]
        body = spec.worldbody.add_body(name=full_name+'_body', pos=position,
                                      quat=quat, mocap=motion is not None)
        body.add_geom(name=full_name, type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=np.asarray(half_size)*H, contype=int(receiver.contype), conaffinity=int(receiver.conaffinity),
                      condim=int(receiver.condim), priority=int(receiver.priority),
                      solref=receiver.solref, solimp=receiver.solimp,
                      friction=[.8, .005, .0001], material=material, mass=0, density=0,
                      rgba=[.76, .86, .88, 1] if motion else [1, 1, 1, 1])
        item = {'name': full_name, 'body_name': body.name, 'center_m': position,
                'half_size_m': (np.asarray(half_size)*H).tolist(), 'quat': list(quat)}
        if motion:
            item['motion'] = motion
            added_mocap.append(item)
        supports.append(item)
        return item

    def deck(name, start, end, width=3., top=0., y=0.):
        bottom = RECEIVER_Z_H
        return box(name, [(start+end)/2, y, (top+bottom)/2],
                   [(end-start)/2, width/2, (top-bottom)/2])

    def ramp(name, start, end, z0, z1, width=3.):
        angle = math.atan2(z1-z0, end-start)
        thickness = .12
        center = [(start+end)/2 + math.sin(angle)*thickness/2, 0,
                  (z0+z1)/2-math.cos(angle)*thickness/2]
        return box(name, center, [(end-start)/(2*math.cos(angle)), width/2, thickness/2],
                   quat=[math.cos(angle/2), 0, -math.sin(angle/2), 0])

    deck('start', -2., 1.)
    deck('finish', 5.5, 8.)
    gap_probe = None
    if level == 'flat':
        deck('flat', 1., 5.5)
    elif level == 'ramp':
        ramp('ramp_up', 1., 3.25, 0., .22)
        ramp('ramp_down', 3.25, 5.5, .22, 0.)
    elif level == 'stairs':
        for index, top in enumerate([.045, .09, .135, .18, .135, .09, .045]):
            deck(f'step_{index}', 1.+index*.56, 1.+(index+1)*.56, top=top)
        deck('stairs_exit', 4.92, 5.5)
    elif level == 'rough':
        rng = np.random.default_rng(PARAMETERS[level]['geometry_seed'])
        for i in range(15):
            for j in range(10):
                deck(f'rough_{i}_{j}', 1+i*.3, 1+(i+1)*.3, width=.3,
                     top=float(rng.uniform(.01, .06)), y=(j-4.5)*.3)
    elif level == 'low_obstacles':
        deck('obstacle_base', 1., 5.5)
        for index, top in enumerate(PARAMETERS[level]['bar_heights_H']):
            x = 1.55+.95*index
            box(f'bar_{index}', [x, 0, top/2], [.04, 1.5, top/2])
    elif level == 'narrow_bridge':
        box('narrow_bridge', [3.25, 0, -.05], [2.2, .6, .06])
        gap_probe = [1.025, 0.]
    elif level == 'stepping_stones':
        for index, top in enumerate(PARAMETERS[level]['top_heights_H']):
            x = 1.325+index*.6
            box(f'stone_{index}', [x, .04*(-1 if index % 2 else 1), top-.06], [.275, .6, .06])
        deck('stones_exit', 5.25, 5.5, width=1.3)
        gap_probe = [1.025, 0.]
    elif level == 'moving_platform':
        deck('middle_island', 2.55, 3.55, width=1.3, top=.025)
        for index, (x, length, amplitude, period) in enumerate([(1.8, 1.55, .06, 3.2), (4.5, 1.75, .08, 3.8)]):
            box(f'moving_platform_{index}', [x, 0, -.035], [length/2, .65, .06],
                motion={'period_s': period, 'phase_rad': 0.,
                        'translation_amplitude_H': [amplitude, 0., .01]})
        gap_probe = [1.01, 0.]
    elif level == 'swing_bridge':
        box('swing_bridge', [3.25, 0, -.035], [2.2, .6, .06],
            motion={'period_s': 3.6, 'phase_rad': 0., 'translation_amplitude_H': [0., .035, .01],
                    'rotation_amplitude_deg': [2., .7, 0.]})
        gap_probe = [1.025, 0.]
    elif level == 'parkour_combo':
        ramp('parkour_ramp', 1., 1.7, 0., .06, width=1.3)
        deck('parkour_takeoff', 1.7, 2.05, width=1.3, top=.06)
        box('parkour_stone', [2.45, .04, 0.], [.35, .65, .06])
        box('parkour_shuttle', [3.25, -.04, 0.], [.4, .65, .06],
            motion={'period_s': 3.2, 'phase_rad': 0., 'translation_amplitude_H': [.025, .025, .01]})
        box('parkour_landing', [4.05, .04, -.02], [.35, .65, .06])
        box('parkour_sway', [4.95, 0, -.035], [.5, .65, .06],
            motion={'period_s': 3.6, 'phase_rad': 0., 'translation_amplitude_H': [0., .025, .01],
                    'rotation_amplitude_deg': [1.5, 0., 0.]})
        gap_probe = [2.075, 0.]

    # Visual start/goal marks never introduce collision or extra path support.
    for name, x, color in [('start_mark', 0., [.25, .60, .66, 1]), ('goal_mark', 6., [.35, .65, .43, 1])]:
        marker = spec.worldbody.add_body(name=PREFIX+name+'_body',
                                        pos=[origin[0]+x*H, origin[1], .001*H])
        marker.add_geom(name=PREFIX+name, type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=[.025*H, 1.49*H, .001*H], rgba=color, contype=0, conaffinity=0,
                        group=2, mass=0, density=0)
    pair_names = _copy_contact_templates(spec, floors, [receiver.name]+[item['name'] for item in supports])
    # Native keyframes may carry existing mocap values. Pad only the appended
    # mocap bodies, retaining the exact native prefix for every keyframe.
    for index, key in enumerate(spec.keys):
        key.mpos = original.key_mpos[index].tolist()+[value for item in added_mocap for value in item['center_m']]
        key.mquat = original.key_mquat[index].tolist()+[value for item in added_mocap for value in item['quat']]
    model = spec.compile()
    if (model.nq, model.nv, model.nu) != (original.nq, original.nv, original.nu):
        raise AssertionError('Arena changed robot state or actuator dimensions')
    for field, count in [('body_parentid', original.nbody), ('body_mocapid', original.nbody),
                         ('body_mass', original.nbody), ('body_inertia', original.nbody),
                         ('geom_bodyid', original.ngeom), ('jnt_qposadr', original.njnt),
                         ('jnt_dofadr', original.njnt), ('actuator_trnid', original.nu),
                         ('sensor_adr', original.nsensor), ('sensor_objid', original.nsensor)]:
        if not np.array_equal(getattr(model, field)[:count], getattr(original, field)):
            raise AssertionError(f'Arena changed native {field}')
    if np.any(model.body_mass[original.nbody:]):
        raise AssertionError('Arena body masses must not contaminate robot total-mass estimates')
    for item in supports:
        item['geom_id'] = int(model.geom(item['name']).id)
        item['body_id'] = int(model.body(item['body_name']).id)
        if 'motion' in item:
            item['mocap_id'] = int(model.body_mocapid[item['body_id']])
    receiver_id = int(model.geom(receiver.name).id)
    scene = {'schema': 1, 'kind': 'normalized_presentation_arena_v2_native_contacts', 'level': LEVELS.index(level)+1,
             'level_name': level, 'height_m': H, 'origin_xy': origin.tolist(),
             'goal_heights': 6., 'goal_x_m': float(origin[0]+6*H), 'run_in_heights': 1.,
             'receiver_height_m': RECEIVER_Z_H*H, 'receiver_is_failure': True,
             'receiver_geom_ids': [receiver_id], 'receiver_geom_names': [receiver.name],
             'course_geom_ids': [item['geom_id'] for item in supports],
             'environment_geom_ids': [receiver_id]+[item['geom_id'] for item in supports],
             'native_dimensions': {key: int(getattr(original, key)) for key in ['nq', 'nv', 'nu', 'nbody', 'ngeom', 'nsensor', 'nmocap']},
             'supports': supports, 'mocap_ids': [item['mocap_id'] for item in supports if 'motion' in item],
             'added_contact_pairs': pair_names, 'native_floor_names': sorted(floors),
             'parameters': PARAMETERS[level], 'gap_probe_H': gap_probe,
             'motion_type': 'prescribed kinematic mocap; no passive compliance or extra joints',
             'style': {'name': 'light_gray_standard_arena_v1', 'checker_rgb': [[.72, .74, .76], [.77, .79, .81]],
                       'sky_rgb': [[.88, .90, .93], [.96, .97, .98]], 'course_friction': [.8, .005, .0001],
                       'native_explicit_pair_parameters': 'preserved exactly'}}
    return model, scene


def apply_motion(model, data, scene, t):
    """Write arena mocap poses only; callers forward/step and save both arrays."""
    if not np.isfinite(t):
        raise ValueError('Motion time must be finite')
    for support in scene['supports']:
        if 'motion' not in support:
            continue
        index = support['mocap_id']
        if not 0 <= index < model.nmocap or model.body_mocapid[support['body_id']] != index:
            raise ValueError('Scene mocap mapping does not match the supplied model')
        data.mocap_pos[index], data.mocap_quat[index] = _pose(scene, support, t)


def support_height(scene, x, y, t):
    """Highest physical box/receiving-plane intersection with a vertical ray.

    The full oriented box calculation includes the current swing pitch/roll.
    A gap returns the low receiving-plane height, never an imaginary deck.
    """
    if not np.isfinite([x, y, t]).all():
        raise ValueError('Support query must be finite')
    highest = float(scene['receiver_height_m'])
    for support in scene['supports']:
        center, quat = _pose(scene, support, t)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        rotation = rotation.reshape(3, 3)
        offset = rotation.T @ (np.array([x, y, 0.])-center)
        direction = rotation[2, :]
        lower, upper = -math.inf, math.inf
        for coordinate, component, size in zip(offset, direction, support['half_size_m']):
            if abs(component) < 1e-12:
                if abs(coordinate) > size+1e-10:
                    upper = -math.inf
                    break
            else:
                a, b = (-size-coordinate)/component, (size-coordinate)/component
                lower, upper = max(lower, min(a, b)), min(upper, max(a, b))
        if lower <= upper+1e-10:
            highest = max(highest, upper)
    return float(highest)
