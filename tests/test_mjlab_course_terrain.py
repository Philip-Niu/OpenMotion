"""Contracts for the hard-course terrain training task.

The point of this task is that the training terrain contains the same features
the evaluation course uses; these tests fail if that stops being true, without
which a policy trained here would have no reason to succeed on the course.
"""
import pytest

from openmotion.training.mjlab_course_terrain import (
    build_g1_hard_course_env_cfg,
    hard_course_terrain_cfg,
    register_g1_hard_course_task,
)

REQUIRED_FEATURES = ('stepping_stones', 'narrow_beams', 'tilted_grid')
BASELINE_FEATURES = ('flat', 'pyramid_stairs', 'random_rough')


@pytest.fixture(scope='module')
def terrain():
    return hard_course_terrain_cfg()


def test_terrain_covers_every_hard_course_feature(terrain):
    names = set(terrain.sub_terrains)
    for feature in REQUIRED_FEATURES:
        assert feature in names, f'training terrain lost the {feature} feature'
    for feature in BASELINE_FEATURES:
        assert feature in names, f'training terrain lost the {feature} baseline'


def test_terrain_proportions_are_positive_and_normalised(terrain):
    proportions = [item.proportion for item in terrain.sub_terrains.values()]
    assert all(value > 0 for value in proportions)
    assert sum(proportions) == pytest.approx(1.0, abs=1e-6)
    assert terrain.curriculum is True, 'difficulty must ramp along terrain rows'
    assert terrain.num_rows >= 5, 'a curriculum needs several difficulty rows'


def test_stone_and_beam_geometry_matches_the_course_scale(terrain):
    stones = terrain.sub_terrains['stepping_stones']
    beams = terrain.sub_terrains['narrow_beams']
    # The course gaps are 0.18 H (~0.14 m for the G1) between 0.34 H stones;
    # the trained range must bracket that rather than sit below it.
    assert stones.stone_distance_range[0] <= 0.10
    assert stones.stone_distance_range[1] >= 0.35
    assert stones.stone_size_range[0] <= 0.34 <= stones.stone_size_range[1]
    # The course beam is 0.50 H (~0.38 m) wide.
    assert beams.beam_width_range[0] <= 0.38 <= beams.beam_width_range[1]


def test_hard_course_task_reuses_the_g1_robot_and_actuators():
    cfg = build_g1_hard_course_env_cfg(play=False)
    assert cfg.scene.terrain is not None
    assert cfg.scene.terrain.terrain_generator is not None
    assert set(cfg.scene.terrain.terrain_generator.sub_terrains) >= set(REQUIRED_FEATURES)
    # Same robot and action contract as mjlab's own G1 velocity task, so a
    # policy trained here deploys through the same adapter.
    assert cfg.scene.entities['robot'] is not None
    from mjlab.asset_zoo.robots import G1_ACTION_SCALE
    assert cfg.actions['joint_pos'].scale == G1_ACTION_SCALE, \
        'the hard-course task must keep the G1 action scale of the stock task'
    groups = {name: tuple(cfg.observations[name].terms) for name in ('actor', 'critic')}
    assert 'height_scan' in groups['actor'], 'the policy must observe terrain height'
    assert 'command' in groups['actor']


def test_play_variant_uses_a_static_terrain_grid():
    cfg = build_g1_hard_course_env_cfg(play=True)
    generator = cfg.scene.terrain.terrain_generator
    assert generator is not None
    assert generator.curriculum is False
    assert generator.num_rows == 5 and generator.num_cols == 5
    assert cfg.episode_length_s >= int(1e8), 'play episodes are effectively endless'


def test_task_registration_exposes_the_expected_id():
    task_id = register_g1_hard_course_task('OpenMotion-G1-HardCourse-Test')
    assert task_id == 'OpenMotion-G1-HardCourse-Test'
    from mjlab.tasks.registry import list_tasks
    assert task_id in list_tasks(), 'the task must be visible to mjlab'
