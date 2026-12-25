"""Train a policy on the terrain family the hard course actually uses.

mjlab's stock rough set (``ROUGH_TERRAINS_CFG``) contains flat ground, stairs,
slopes, uniform noise and waves. The hard course adds features that never occur
in it, so a policy trained on the stock set has no reason to succeed there:
sparse stepping stones with real gaps, narrow beams, tilted grids and raised
platforms with drop edges.

This module composes mjlab's own box-terrain primitives into a terrain set that
covers those features, and registers a Unitree G1 task on it. The robot,
actuators, observations and rewards are exactly mjlab's G1 rough task, so the
resulting policy deploys through the same contract as ``Mjlab-Velocity-Rough``.
"""
from __future__ import annotations

__all__ = ['hard_course_terrain_cfg', 'build_g1_hard_course_env_cfg', 'register_g1_hard_course_task']


def hard_course_terrain_cfg(flat_proportion: float = 0.08):
    """Terrain set covering every feature the hard course contains.

    ``flat_proportion`` is the share of flat ground in the mix, and it is the one
    parameter that has measured consequences. Training on flat terrain alone
    produced the only policy that completes a hard-course level, and velocity
    tracking degrades monotonically as the flat share falls:

    ====================  ================  ==========================
    terrain mix           flat share        training error_vel_xy
    ====================  ================  ==========================
    flat only (blind)     1.00              0.537
    stock rough           0.20              0.633
    hard course (v1)      0.08              1.537
    ====================  ================  ==========================

    The default keeps the original v1 mix so existing cohorts stay comparable;
    pass a larger value for a mix that still rewards command tracking.
    """
    from mjlab.terrains import (
        BoxNarrowBeamsTerrainCfg,
        BoxSteppingStonesTerrainCfg,
        BoxTiltedGridTerrainCfg,
        TerrainGeneratorCfg,
    )
    from mjlab.terrains.config import (
        flat,
        hf_pyramid_slope,
        hf_pyramid_slope_inv,
        pyramid_stairs,
        pyramid_stairs_inv,
        random_rough,
        wave_terrain,
    )

    if not 0.0 < flat_proportion < 1.0:
        raise ValueError('flat_proportion must lie strictly between 0 and 1')
    # The remaining share is divided in the v1 ratio so the feature mix is
    # unchanged and only the flat share moves.
    v1 = {'pyramid_stairs': 0.12, 'pyramid_stairs_inv': 0.10, 'hf_pyramid_slope': 0.06,
          'hf_pyramid_slope_inv': 0.06, 'random_rough': 0.10, 'wave_terrain': 0.06,
          'stepping_stones': 0.14, 'narrow_beams': 0.14, 'tilted_grid': 0.14}
    scale = (1.0 - flat_proportion) / sum(v1.values())

    return TerrainGeneratorCfg(
        size=(8.0, 8.0), border_width=20.0, num_rows=10, num_cols=20, curriculum=True,
        sub_terrains={
            'flat': flat(proportion=flat_proportion),
            # Hard-course step risers are 0.10 H (~0.076 m for the G1); keep the
            # trained range up to mjlab's own 0.2 m maximum.
            'pyramid_stairs': pyramid_stairs(proportion=v1['pyramid_stairs'] * scale,
                                             step_height_range=(0.0, 0.20), step_width=0.35),
            'pyramid_stairs_inv': pyramid_stairs_inv(proportion=v1['pyramid_stairs_inv'] * scale,
                                                     step_height_range=(0.0, 0.20),
                                                     step_width=0.35),
            'hf_pyramid_slope': hf_pyramid_slope(proportion=v1['hf_pyramid_slope'] * scale,
                                                 slope_range=(0.0, 0.9)),
            'hf_pyramid_slope_inv': hf_pyramid_slope_inv(
                proportion=v1['hf_pyramid_slope_inv'] * scale, slope_range=(0.0, 0.9)),
            # Hard-course rough tiles are 0.03-0.13 H; noise_range is metres.
            'random_rough': random_rough(proportion=v1['random_rough'] * scale,
                                         noise_range=(0.02, 0.14)),
            'wave_terrain': wave_terrain(proportion=v1['wave_terrain'] * scale,
                                         amplitude_range=(0.0, 0.25)),
            # Hard-course sparse stones: 0.18 H gaps between 0.34 H stones.
            'stepping_stones': BoxSteppingStonesTerrainCfg(
                proportion=v1['stepping_stones'] * scale,
                stone_size_range=(0.30, 0.70), stone_distance_range=(0.10, 0.45),
                stone_height=0.22, stone_height_variation=0.15, stone_size_variation=0.15,
                displacement_range=0.12, platform_width=1.0, floor_depth=1.5),
            # Hard-course narrow beam: 0.50 H wide; narrow beams train the same skill.
            'narrow_beams': BoxNarrowBeamsTerrainCfg(
                proportion=v1['narrow_beams'] * scale, num_beams=16,
                beam_width_range=(0.22, 0.55), beam_height=0.18, spacing=0.8,
                platform_width=1.0, floor_depth=1.5),
            # Hard-course tilted beam: 8 deg cross slope on a narrow deck.
            'tilted_grid': BoxTiltedGridTerrainCfg(
                proportion=v1['tilted_grid'] * scale, grid_width=1.0, tilt_range_deg=12.0,
                height_range=0.12, platform_width=1.0, floor_depth=1.5),
        },
        add_lights=True)


def build_g1_hard_course_env_cfg(play: bool = False, flat_proportion: float = 0.08):
    """mjlab's G1 rough task with the hard-course terrain family."""
    from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_rough_env_cfg

    cfg = unitree_g1_rough_env_cfg(play=play)
    assert cfg.scene.terrain is not None
    generator = hard_course_terrain_cfg(flat_proportion)
    if play:
        generator.curriculum = False
        generator.num_cols = 5
        generator.num_rows = 5
        generator.border_width = 10.0
    cfg.scene.terrain.terrain_generator = generator
    return cfg


def register_g1_hard_course_task(task_id: str = 'OpenMotion-G1-HardCourse',
                                 flat_proportion: float = 0.08):
    """Register a hard-course G1 task next to mjlab's built-in ones."""
    from mjlab.rl import RslRlOnPolicyRunnerCfg
    from mjlab.tasks.registry import register_mjlab_task
    from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
    from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

    runner = unitree_g1_ppo_runner_cfg()
    assert isinstance(runner, RslRlOnPolicyRunnerCfg)
    runner.experiment_name = 'g1_hard_course'
    runner.max_iterations = 30_000
    register_mjlab_task(task_id=task_id,
                        env_cfg=build_g1_hard_course_env_cfg(play=False,
                                                             flat_proportion=flat_proportion),
                        play_env_cfg=build_g1_hard_course_env_cfg(play=True,
                                                                  flat_proportion=flat_proportion),
                        rl_cfg=runner, runner_cls=VelocityOnPolicyRunner)
    return task_id

