"""Generic normalized obstacle-arena builder shared by showcase course families.

The frozen v2 presentation arena (``showcase_presentation_arena.py``) stays
untouched so its recorded source hashes remain valid. This module reproduces
that builder generically and imports the proven primitives (contact-template
cloning, arena styling, mocap pose evaluation) from the frozen module instead
of copying them.

A course family supplies a ``course_fn(builder)`` that appends boxes, decks and
ramps. Everything else is handled here: native floor conversion, receiver
plane, contact templates, keyframe padding, robot-index preservation checks and
the JSON scene description consumed by the runner, renderer and audits.
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from openmotion.bench.showcase_presentation_arena import (
    PREFIX,
    RECEIVER_Z_H,
    _copy_contact_templates,
    _pose,
    _set_style,
)
from openmotion.sim.terrain_contacts import floor_geom_names

__all__ = ['CourseBuilder', 'build_arena', 'apply_motion', 'support_height',
           'ARENA_PREFIX', 'RECEIVER_HEIGHT_H']


ARENA_PREFIX = PREFIX
RECEIVER_HEIGHT_H = RECEIVER_Z_H


class CourseBuilder:
    """Append-only geometry helper; every new geom lives in a world child body."""

    def __init__(self, spec, H, origin, receiver, material):
        self.spec = spec
        self.H = float(H)
        self.origin = np.asarray(origin, dtype=float)
        self.receiver = receiver
        self.material = material
        self.supports = []
        self.moving = []

    def box(self, name, center, half_size, *, quat=(1, 0, 0, 0), motion=None, rgba=None):
        full_name = ARENA_PREFIX + name
        position = [self.origin[0] + center[0] * self.H,
                    self.origin[1] + center[1] * self.H,
                    center[2] * self.H]
        body = self.spec.worldbody.add_body(name=full_name + '_body', pos=position,
                                            quat=quat, mocap=motion is not None)
        body.add_geom(name=full_name, type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=np.asarray(half_size) * self.H,
                      contype=int(self.receiver.contype), conaffinity=int(self.receiver.conaffinity),
                      condim=int(self.receiver.condim), priority=int(self.receiver.priority),
                      solref=self.receiver.solref, solimp=self.receiver.solimp,
                      friction=[.8, .005, .0001], material=self.material, mass=0, density=0,
                      rgba=list(rgba) if rgba else ([.76, .86, .88, 1] if motion else [1, 1, 1, 1]))
        item = {'name': full_name, 'body_name': body.name, 'center_m': position,
                'half_size_m': (np.asarray(half_size) * self.H).tolist(), 'quat': list(quat)}
        if motion:
            item['motion'] = motion
            self.moving.append(item)
        self.supports.append(item)
        return item

    def deck(self, name, start, end, width=3., top=0., y=0., **kwargs):
        bottom = RECEIVER_Z_H
        return self.box(name, [(start + end) / 2, y, (top + bottom) / 2],
                        [(end - start) / 2, width / 2, (top - bottom) / 2], **kwargs)

    def ramp(self, name, start, end, z0, z1, width=3., thickness=.12):
        angle = math.atan2(z1 - z0, end - start)
        center = [(start + end) / 2 + math.sin(angle) * thickness / 2, 0,
                  (z0 + z1) / 2 - math.cos(angle) * thickness / 2]
        return self.box(name, center,
                        [(end - start) / (2 * math.cos(angle)), width / 2, thickness / 2],
                        quat=[math.cos(angle / 2), 0, -math.sin(angle / 2), 0])

    def step_run(self, name, start, tops, tread, width=3., y=0., descend=False, hold=0.):
        """Consecutive level decks; ``tops`` are absolute top heights in H units."""
        tops = list(tops)
        cursor = float(start)
        for index, top in enumerate(tops):
            self.deck(f'{name}_{index}', cursor, cursor + tread, width=width, top=top, y=y)
            cursor += tread
        if hold > 0:
            self.deck(f'{name}_hold', cursor, cursor + hold, width=width, top=tops[-1], y=y)
            cursor += hold
        if descend:
            for index, top in enumerate(list(reversed(tops))[1:]):
                self.deck(f'{name}_down_{index}', cursor, cursor + tread, width=width, top=top, y=y)
                cursor += tread
            self.deck(f'{name}_exit', cursor, cursor + tread, width=width, top=0., y=y)
            cursor += tread
        return cursor


def build_arena(model_path, H, origin_xy, *, level_name, course_fn, parameters,
                kind, goal_heights=7., run_in_heights=1., schema=1):
    """Compile a course family level while keeping every native robot index.

    Returns ``(model, scene)``. The scene is JSON serializable and carries the
    same field contract as the frozen v2 arena so existing renderers, audits and
    trace tooling keep working with a new ``kind``.
    """
    H = float(H)
    origin = np.asarray(origin_xy, dtype=float)
    if not np.isfinite(H) or H <= 0 or origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError('H must be positive and origin_xy must contain two finite values')
    spec = mujoco.MjSpec.from_file(str(Path(model_path).resolve()))
    # Uncompiled spec until the floor is converted: the compiled-spec cache can
    # retain an inferred hfield type and then raise a stale hfieldid error.
    original = mujoco.MjModel.from_xml_path(str(Path(model_path).resolve()))
    if any(item.name.startswith(ARENA_PREFIX) for item in spec.geoms):
        raise ValueError('Refusing to add a second arena to an arena model')
    material = _set_style(spec, H, origin)
    floors = floor_geom_names(spec)
    floor_objects = [geom for geom in spec.worldbody.geoms if geom.name in floors]
    for index, geom in enumerate(floor_objects):
        if not geom.name:
            geom.name = f'{ARENA_PREFIX}native_floor_{index}'
    floors = {geom.name for geom in floor_objects}
    receiver = next((geom for geom in floor_objects if geom.type == mujoco.mjtGeom.mjGEOM_PLANE),
                    floor_objects[0] if floor_objects else None)
    if receiver is None:
        receiver_body = spec.worldbody.add_body(name=ARENA_PREFIX + 'receiver_body')
        receiver = receiver_body.add_geom(name=ARENA_PREFIX + 'receiver',
                                          type=mujoco.mjtGeom.mjGEOM_PLANE,
                                          size=[0, 0, .1 * H], mass=0, density=0)
    for geom in floor_objects:
        if geom is receiver:
            continue
        geom.pos = [origin[0], origin[1], -100 * H]
        geom.rgba = [0, 0, 0, 0]
    receiver.type = mujoco.mjtGeom.mjGEOM_PLANE
    receiver.pos = [origin[0], origin[1], RECEIVER_Z_H * H]
    receiver.quat = [1, 0, 0, 0]
    receiver.size = [0, 0, .1 * H]
    receiver.hfieldname = receiver.meshname = ''
    receiver.material = material
    receiver.rgba = [1, 1, 1, 1]
    receiver.friction = [.8, .005, .0001]

    builder = CourseBuilder(spec, H, origin, receiver, material)
    course_info = course_fn(builder) or {}
    start = -2.
    builder.deck('start_base', start, 1., width=parameters.get('course_width_H', 3.))
    finish = float(course_info.get('finish_start', goal_heights - .5))
    builder.deck('finish', finish, finish + 3., width=parameters.get('course_width_H', 3.))

    for name, x, color in [('start_mark', 0., [.25, .60, .66, 1]),
                           ('goal_mark', goal_heights, [.35, .65, .43, 1])]:
        marker = spec.worldbody.add_body(name=ARENA_PREFIX + name + '_body',
                                         pos=[origin[0] + x * H, origin[1], .001 * H])
        marker.add_geom(name=ARENA_PREFIX + name, type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=[.025 * H, 1.49 * H, .001 * H], rgba=color, contype=0, conaffinity=0,
                        group=2, mass=0, density=0)

    supports = builder.supports
    pair_names = _copy_contact_templates(spec, floors,
                                         [receiver.name] + [item['name'] for item in supports])
    for index, key in enumerate(spec.keys):
        key.mpos = original.key_mpos[index].tolist() + [value for item in builder.moving
                                                        for value in item['center_m']]
        key.mquat = original.key_mquat[index].tolist() + [value for item in builder.moving
                                                          for value in item['quat']]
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
    scene = {'schema': schema, 'kind': kind, 'level_name': level_name,
             'height_m': H, 'origin_xy': origin.tolist(), 'goal_heights': float(goal_heights),
             'goal_x_m': float(origin[0] + goal_heights * H), 'run_in_heights': float(run_in_heights),
             'receiver_height_m': RECEIVER_Z_H * H, 'receiver_is_failure': True,
             'receiver_geom_ids': [receiver_id], 'receiver_geom_names': [receiver.name],
             'course_geom_ids': [item['geom_id'] for item in supports],
             'environment_geom_ids': [receiver_id] + [item['geom_id'] for item in supports],
             'native_dimensions': {key: int(getattr(original, key))
                                   for key in ['nq', 'nv', 'nu', 'nbody', 'ngeom', 'nsensor', 'nmocap']},
             'supports': supports,
             'mocap_ids': [item['mocap_id'] for item in supports if 'motion' in item],
             'added_contact_pairs': pair_names, 'native_floor_names': sorted(floors),
             'parameters': parameters, 'gap_probe_H': course_info.get('gap_probe'),
             'motion_type': 'prescribed kinematic mocap; no passive compliance or extra joints',
             'style': {'name': 'light_gray_standard_arena_v1',
                       'checker_rgb': [[.72, .74, .76], [.77, .79, .81]],
                       'sky_rgb': [[.88, .90, .93], [.96, .97, .98]],
                       'course_friction': [.8, .005, .0001],
                       'native_explicit_pair_parameters': 'preserved exactly'}}
    scene.update(course_info.get('scene_fields', {}))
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
    """Highest physical box/receiving-plane intersection with a vertical ray."""
    if not np.isfinite([x, y, t]).all():
        raise ValueError('Support query must be finite')
    highest = float(scene['receiver_height_m'])
    for support in scene['supports']:
        center, quat = _pose(scene, support, t)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        rotation = rotation.reshape(3, 3)
        offset = rotation.T @ (np.array([x, y, 0.]) - center)
        direction = rotation[2, :]
        lower, upper = -math.inf, math.inf
        for coordinate, component, size in zip(offset, direction, support['half_size_m']):
            if abs(component) < 1e-12:
                if abs(coordinate) > size + 1e-10:
                    upper = -math.inf
                    break
            else:
                a, b = (-size - coordinate) / component, (size - coordinate) / component
                lower, upper = max(lower, min(a, b)), min(upper, max(a, b))
        if lower <= upper + 1e-10:
            highest = max(highest, upper)
    return float(highest)
