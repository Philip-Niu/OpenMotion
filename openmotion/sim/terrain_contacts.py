"""Preserve explicit native floor contact contracts on generated terrain."""
from __future__ import annotations


def floor_geom_names(spec, *, exclude=()) -> set[str]:
    """World geoms that collide by masks or an explicit robot/world pair.

    Call before adding terrain, or exclude the new terrain names. Explicit
    pairs bypass collision masks, so checking only contype/conaffinity misses
    legitimate ground surfaces. Names are preserved for contact sensors.
    """
    excluded = set(exclude)
    world = {g.name: g for g in spec.worldbody.geoms if g.name not in excluded}
    names = {name for name, geom in world.items() if geom.contype or geom.conaffinity}
    for pair in spec.pairs:
        first, second = pair.geomname1, pair.geomname2
        if (first in world) != (second in world):
            names.add(first if first in world else second)
    return names


def clone_floor_pairs(spec, new_geom_names, *, floor_names=None) -> list[str]:
    """Give every new terrain geom the native explicit robot/floor pairs.

    Copies condim, all friction axes, margin/gap, solver parameters and adhesion.
    Collision masks and robot self-contact pairs are unchanged. Idempotent;
    conflicting templates for the same robot geom fail rather than arbitrarily
    selecting one. The benchmark may set task friction on the compiled model.
    """
    new_names = tuple(dict.fromkeys(new_geom_names))
    world_names = {g.name for g in spec.worldbody.geoms}
    missing = set(new_names) - world_names
    if missing:
        raise ValueError(f"Terrain geoms must be existing world geoms: {sorted(missing)}")
    floors = set(floor_names) if floor_names is not None else floor_geom_names(spec, exclude=new_names)
    scalar = ("condim", "margin", "gap", "adhesion")
    vector = ("friction", "solref", "solreffriction", "solimp")
    templates = {}
    existing = {frozenset((p.geomname1, p.geomname2)) for p in spec.pairs}
    pair_names = {p.name for p in spec.pairs}
    for pair in list(spec.pairs):
        ends = (pair.geomname1, pair.geomname2)
        if sum(name in floors for name in ends) != 1:
            continue
        floor_at = 0 if ends[0] in floors else 1
        robot_geom = ends[1 - floor_at]
        if robot_geom in world_names:
            continue
        kwargs = {key: getattr(pair, key) for key in scalar}
        kwargs.update({key: getattr(pair, key).tolist() for key in vector})
        if robot_geom in templates and templates[robot_geom][2] != kwargs:
            raise ValueError(f"Conflicting floor-pair contact settings for {robot_geom}")
        templates[robot_geom] = (floor_at, pair.name or f"floor_pair_{robot_geom}", kwargs)
    added = []
    for robot_geom, (floor_at, source_name, kwargs) in templates.items():
        for terrain_name in new_names:
            key = frozenset((robot_geom, terrain_name))
            if key in existing:
                continue
            name = f"bench_{source_name}__{terrain_name}"
            if name in pair_names:
                raise ValueError(f"Generated contact-pair name already exists: {name}")
            ends = [robot_geom, robot_geom]
            ends[floor_at] = terrain_name
            spec.add_pair(name=name, geomname1=ends[0], geomname2=ends[1], **kwargs)
            pair_names.add(name)
            existing.add(key)
            added.append(name)
    return added


def raise_spawn_to_clearance(robot, *, clearance=.002, max_lift=.1) -> dict:
    """Remove initial world-contact overlap by translating only root z.

    Use immediately after seeded reset, before saving the initial state. This
    is an explicit benchmark reset adaptation, not a native policy behavior.
    Actual contact distances include pairs whose collision masks are zero.
    Joint state, root orientation, velocities and simulation time are retained.
    """
    import numpy as np
    env = robot.env
    model, data, mj = env.model, env.data, env.mujoco
    if not np.isfinite(clearance) or not 0 <= clearance < max_lift:
        raise ValueError("Spawn clearance must be finite, nonnegative and below max_lift")
    free = env._free_joint_id()
    if free < 0:
        raise ValueError("Spawn clearance requires a floating root")
    root_z = int(model.jnt_qposadr[free]) + 2
    original_z = float(data.qpos[root_z])

    def minimum():
        distances = [float(c.dist) for c in data.contact
                     if (model.geom_bodyid[c.geom1] == 0) != (model.geom_bodyid[c.geom2] == 0)]
        return min(distances) if distances else None

    mj.mj_forward(model, data)
    before = minimum()
    for _ in range(4):
        distance = minimum()
        if distance is None or distance >= 0:
            break
        lift = clearance - distance
        if float(data.qpos[root_z]) + lift - original_z > max_lift:
            raise ValueError("Initial world overlap exceeds allowed spawn correction")
        data.qpos[root_z] += lift
        mj.mj_forward(model, data)
    after = minimum()
    if after is not None and after < -1e-9:
        raise ValueError("Root-z translation could not resolve initial world overlap")
    env._reset_pose = data.qpos.copy()
    return {"adaptation": "root-z lift from actual world contact distances",
            "lift_m": float(data.qpos[root_z]) - original_z,
            "clearance_m": clearance, "min_contact_before_m": before,
            "min_contact_after_m": after}
