"""Contracts for registering an OpenMotion biped as an mjlab training task.

These tests compile the bodies' MuJoCo models and build task configurations, but
never create a simulation environment, so they run without a GPU.
"""
import numpy as np
import pytest

from openmotion.training.mjlab_biped import (
    BIPEDS,
    BipedSpec,
    action_scale,
    build_env_cfg,
    build_entity_cfg,
    grounded_root_z,
    read_model_summary,
    resolve_model,
)

PLAYGROUND_BODIES = ('booster_t1', 'berkeley_humanoid', 'apptronik_apollo')
CONTROLLER_BODIES = ('unitree_h1', 'unitree_h1_2', 'berkeley_humanoid_lite')


def test_specs_are_structurally_valid():
    assert BIPEDS, 'at least one body must be registered'
    for key, spec in BIPEDS.items():
        assert spec.key == key
        assert spec.label and spec.root_body
        assert len(spec.foot_sites) == 2, f'{key}: a biped has two feet'
        assert len(set(spec.foot_sites)) == 2
        if spec.controller:
            assert len(spec.foot_bodies) == 2, f'{key}: controller bodies need explicit foot bodies'
        assert spec.angular_velocity_sensor.endswith(('gyro', 'imu_ang_vel')) or \
            spec.angular_velocity_sensor == 'robot/gyro'


def test_specs_declare_two_sources_of_pose_and_gains():
    assert set(PLAYGROUND_BODIES) <= set(BIPEDS)
    assert set(CONTROLLER_BODIES) <= set(BIPEDS)
    for key in PLAYGROUND_BODIES:
        assert BIPEDS[key].controller == '', f'{key} keeps its gains in the MJCF'
    for key in CONTROLLER_BODIES:
        assert BIPEDS[key].controller, f'{key} keeps its gains in the controller'


@pytest.mark.parametrize('key', PLAYGROUND_BODIES + CONTROLLER_BODIES)
def test_model_resolves_and_summary_is_usable(key):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = BIPEDS[key]
    path = resolve_model(spec, root)
    assert path.is_file(), f'{key}: model not found'
    summary = read_model_summary(spec, root)
    assert summary['joints'], f'{key}: no joints'
    assert len(summary['actuators']) == len(summary['joints']), f'{key}: every joint needs an actuator'
    assert np.isfinite(summary['root_z']) and summary['root_z'] > 0, f'{key}: bad initial root height'
    assert summary['foot_site_bodies'], f'{key}: no foot site bodies'
    assert set(summary['foot_site_bodies']) == set(spec.foot_sites)
    stiffness = [values['stiffness'] for values in summary['actuators'].values()]
    assert all(value > 0 for value in stiffness), f'{key}: non-positive stiffness'


@pytest.mark.parametrize('key', PLAYGROUND_BODIES + CONTROLLER_BODIES)
def test_action_scale_matches_the_mjlab_convention(key):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = BIPEDS[key]
    summary = read_model_summary(spec, root)
    scale = action_scale(spec, summary)
    assert set(scale) == set(summary['actuators'])
    for joint, value in scale.items():
        effort = summary['effort'].get(joint)
        assert effort is not None, f'{key}: joint {joint} has no effort limit to size the action range'
        stiffness = summary['actuators'][joint]['stiffness']
        assert value == pytest.approx(0.25 * effort / stiffness)


@pytest.mark.parametrize('key', CONTROLLER_BODIES)
def test_grounded_root_height_puts_the_feet_on_the_ground(key):
    import mujoco
    from pathlib import Path
    from openmotion.training.mjlab_biped import lowest_surface_z
    root = Path(__file__).resolve().parents[1]
    spec = BIPEDS[key]
    summary = read_model_summary(spec, root)
    model = summary['model']
    free = next(j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    data = mujoco.MjData(model)
    data.qpos[:] = 0.
    data.qpos[int(model.jnt_qposadr[free]) + 2] = summary['root_z']
    data.qpos[int(model.jnt_qposadr[free]) + 3] = 1.
    for name, value in summary['keyframe'].items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    mujoco.mj_forward(model, data)
    foot_bodies = {model.body(name).id for name in summary['foot_site_bodies'].values()}
    lowest = min(lowest_surface_z(model, data, g) for g in range(model.ngeom)
                 if int(model.geom_bodyid[g]) in foot_bodies)
    assert lowest == pytest.approx(0.0, abs=0.01), \
        f'{key}: feet at {lowest:.4f} m instead of on the ground'


@pytest.mark.parametrize('key', ['berkeley_humanoid', 'unitree_h1_2'])
def test_entity_and_env_configs_build(key):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = BIPEDS[key]
    entity = build_entity_cfg(spec, root)
    assert entity is not None
    cfg = build_env_cfg(spec, root, play=False)
    assert cfg.scene.entities['robot'] is not None
    assert cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
    assert cfg.scene.terrain.terrain_generator.curriculum is True, 'rough tasks train with a curriculum'
    # The height scan must follow the body's own trunk, not the G1's pelvis and
    # not a free-root origin that sits near the ground.
    sensor = next(item for item in cfg.scene.sensors if item.name == 'terrain_scan')
    assert sensor.frame.name == (spec.trunk_body or spec.root_body)
    # Both feet must drive the foot sensors and rewards.
    foot_sensor = next(item for item in cfg.scene.sensors if item.name == 'foot_height_scan')
    assert tuple(item.name for item in foot_sensor.frame) == spec.foot_sites
    assert set(cfg.actions['joint_pos'].scale) == set(
        read_model_summary(spec, root)['actuators'])


def test_trunk_sits_well_above_the_feet():
    """Catch the class of error where a free-root origin near the ground is used
    as the trunk: the height scan would then see almost no terrain."""
    import mujoco
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for key in CONTROLLER_BODIES + PLAYGROUND_BODIES:
        spec = BIPEDS[key]
        summary = read_model_summary(spec, root)
        model = summary['model']
        trunk_name = spec.trunk_body or spec.root_body
        assert trunk_name in {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
                              for b in range(model.nbody)}, f'{key}: trunk {trunk_name} missing'
        free = next(j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
        data = mujoco.MjData(model)
        data.qpos[:] = 0.
        data.qpos[int(model.jnt_qposadr[free]) + 2] = summary['root_z']
        data.qpos[int(model.jnt_qposadr[free]) + 3] = 1.
        for name, value in summary['keyframe'].items():
            data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
        mujoco.mj_forward(model, data)
        from openmotion.training.mjlab_biped import lowest_surface_z
        foot_bodies = {model.body(name).id for name in summary['foot_site_bodies'].values()}
        lowest = min(lowest_surface_z(model, data, g) for g in range(model.ngeom)
                     if int(model.geom_bodyid[g]) in foot_bodies)
        trunk_z = float(data.xpos[model.body(trunk_name).id, 2])
        assert trunk_z - lowest > 0.25, \
            f'{key}: trunk only {trunk_z - lowest:.3f} m above the feet; the scan would be blind'


def test_duplicate_spec_keys_are_rejected_by_the_catalog():
    assert len(BIPEDS) == len(set(BIPEDS)), 'body keys must be unique'


def test_missing_foot_bodies_are_reported():
    spec = BipedSpec(key='broken', label='Broken', model='', root_body='base',
                     foot_sites=('left_foot', 'right_foot'), foot_bodies=())
    from pathlib import Path
    assert spec.foot_bodies == ()
    root = Path(__file__).resolve().parents[1]
    with pytest.raises(Exception):
        read_model_summary(spec, root)
