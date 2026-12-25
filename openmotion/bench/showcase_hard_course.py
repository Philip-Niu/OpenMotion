"""Hard course v3: a deliberately demanding traversal ladder for bipeds.

Separate task family from the frozen v2 presentation arena. Geometry is
normalized by the robot's nominal trunk height ``H`` so the same course is
meaningful for a 0.2 m and a 1.0 m biped, and every level is a physical
challenge rather than a background change:

1 ``flat_run``          level deck (control)
2 ``step_ascent``       0.10 H risers to +0.30 H, plateau, descent
3 ``platform_drop``     climb to +0.30 H then a 0.30 H ledge drop
4 ``rough_hard``        0.22 H tiles, 0.03-0.13 H height noise
5 ``narrow_beam``       0.50 H wide beam at +0.10 H
6 ``sparse_stones``     8 stones, 0.18 H inter-stone gaps, alternating offset
7 ``moving_platforms``  0.22/0.28 H surge amplitude plus 0.05 H heave
8 ``tilted_beam``       0.55 H beam, 8 deg cross slope, 3 deg pitch
9 ``chasm_crossing``    0.55 H and 0.70 H unsupported spans
10 ``parkour_final``    step, catwalk, drop, sparse stones, shuttle, finish

Difficulty is a property of the geometry, not of the success threshold. The
success rule, horizon and per-body command remain in the runner so that a new
cohort can be compared against the frozen v2 evidence without redefining it.

No terrain-perception weights are installed in this project; every policy in
``openmotion.policies`` is proprioceptive. These levels therefore measure how
far robust blind locomotion reaches, and the recorded frontier is expected to
include real failures.
"""
from __future__ import annotations

import math

import numpy as np

from openmotion.bench.arena_builder import build_arena, apply_motion, support_height
from openmotion.bench.showcase_presentation_arena import _euler_quat

LEVELS = ('flat_run', 'step_ascent', 'platform_drop', 'rough_hard', 'narrow_beam',
          'sparse_stones', 'moving_platforms', 'tilted_beam', 'chasm_crossing',
          'parkour_final')

KIND = 'normalized_hard_course_v3_native_contacts'
GOAL_HEIGHTS = 7.
COURSE_WIDTH_H = 3.

PARAMETERS = {
    'flat_run': {'course_width_H': COURSE_WIDTH_H, 'finish_start_H': 6.5},
    'step_ascent': {'riser_H': .10, 'tread_H': .50, 'hold_H': .60, 'course_width_H': 2.2,
                    'finish_start_H': 4.9},
    'platform_drop': {'climb_top_H': .30, 'climb_run_H': 1.20, 'plateau_H': 1.20,
                      'drop_H': .30, 'course_width_H': 2.2, 'finish_start_H': 4.6},
    'rough_hard': {'tile_H': .22, 'rows': 8, 'row_width_H': .30,
                   'height_range_H': [.03, .13], 'geometry_seed': 20261003,
                   'course_width_H': 2.4, 'finish_start_H': 5.6},
    'narrow_beam': {'deck_width_H': .50, 'deck_top_H': .10, 'beam_start_H': 1.0,
                    'beam_end_H': 5.60, 'course_width_H': 2.4, 'finish_start_H': 5.60},
    'sparse_stones': {'stones': 8, 'stone_length_H': .34, 'inter_stone_gap_H': .18,
                      'stone_width_H': .50, 'alternating_y_H': .06,
                      'top_heights_H': [.04, .07, .10, .14, .10, .07, .12, .05],
                      'entry_H': 1.20, 'course_width_H': 2.4, 'finish_start_H': 5.60},
    'moving_platforms': {'island_a_H': [1.00, 1.70], 'island_b_H': [3.30, 4.00],
                         'platform_a': {'center_H': 2.40, 'length_H': 1.10, 'period_s': 3.0,
                                        'amplitude_H': [.20, 0., .05]},
                         'platform_b': {'center_H': 4.75, 'length_H': 1.10, 'period_s': 3.4,
                                        'amplitude_H': [.22, 0., .05]},
                         'width_H': 1.10, 'top_H': .02, 'island_top_H': .04,
                         'course_width_H': 2.4, 'finish_start_H': 5.55},
    'tilted_beam': {'deck_width_H': .55, 'beam_length_H': 4.40, 'beam_start_H': 1.00,
                    'roll_degrees': 8., 'pitch_degrees': 3., 'slab_half_thickness_H': .35,
                    'top_H': .08, 'course_width_H': 2.4, 'finish_start_H': 5.40},
    'chasm_crossing': {'runup_H': [1.00, 2.00], 'gap_a_H': .55, 'landing_H': [2.55, 3.90],
                       'gap_b_H': .70, 'landing_b_H': [4.60, 5.80],
                       'course_width_H': 2.4, 'finish_start_H': 5.80},
    'parkour_final': {'step_top_H': .15, 'step_deck_H': [1.00, 1.70],
                      'catwalk_H': [1.70, 3.00], 'catwalk_width_H': .70,
                      'stone_top_H': .10, 'stone_count': 3, 'stone_first_H': 3.20,
                      'stone_length_H': .34, 'stone_gap_H': .18, 'stone_width_H': .50,
                      'shuttle': {'center_H': 5.15, 'length_H': .90, 'period_s': 3.2,
                                  'amplitude_H': [.15, 0., .04]},
                      'shuttle_width_H': 1.10, 'course_width_H': 2.4, 'finish_start_H': 5.80},
}


def _course(level):
    def builder(course):
        parameters = PARAMETERS[level]
        finish = float(parameters['finish_start_H'])
        info = {'finish_start': finish}
        if level == 'flat_run':
            course.deck('flat', 1.0, finish, width=COURSE_WIDTH_H)
        elif level == 'step_ascent':
            riser, tread = parameters['riser_H'], parameters['tread_H']
            width = parameters['course_width_H']
            course.step_run('ascend', 1.0, [riser, 2 * riser, 3 * riser], tread,
                            width=width, descend=True, hold=parameters['hold_H'])
            course.deck('ascent_out', 4.1, finish, width=width)
        elif level == 'platform_drop':
            width = parameters['course_width_H']
            course.ramp('climb', 1.0, 1.0 + parameters['climb_run_H'], 0., parameters['climb_top_H'],
                        width=width)
            course.deck('plateau', 2.20, 2.20 + parameters['plateau_H'],
                        width=width, top=parameters['climb_top_H'])
            course.deck('after_drop', 3.40, finish, width=width)
        elif level == 'rough_hard':
            rng = np.random.default_rng(parameters['geometry_seed'])
            tile, rows = parameters['tile_H'], parameters['rows']
            low, high = parameters['height_range_H']
            count = int(round((finish - 1.0) / tile))
            for i in range(count):
                for j in range(rows):
                    course.deck(f'rough_{i}_{j}', 1.0 + i * tile, 1.0 + (i + 1) * tile,
                                width=parameters['row_width_H'],
                                top=float(rng.uniform(low, high)),
                                y=(j - (rows - 1) / 2) * parameters['row_width_H'])
        elif level == 'narrow_beam':
            course.deck('beam', parameters['beam_start_H'], parameters['beam_end_H'],
                        width=parameters['deck_width_H'], top=parameters['deck_top_H'])
            info['gap_probe'] = [parameters['beam_start_H'] + .5, 0.]
        elif level == 'sparse_stones':
            for index in range(parameters['stones']):
                x = parameters['entry_H'] + index * (parameters['stone_length_H'] +
                                                     parameters['inter_stone_gap_H'])
                course.deck(f'stone_{index}', x, x + parameters['stone_length_H'],
                            width=parameters['stone_width_H'],
                            top=parameters['top_heights_H'][index],
                            y=parameters['alternating_y_H'] * (-1 if index % 2 else 1))
            course.deck('stones_exit', finish - .30, finish, width=1.3)
            info['gap_probe'] = [parameters['entry_H'] + parameters['stone_length_H'] +
                                 parameters['inter_stone_gap_H'] / 2, 0.]
        elif level == 'moving_platforms':
            top, width = parameters['top_H'], parameters['width_H']
            for name, span in (('island_a', parameters['island_a_H']), ('island_b', parameters['island_b_H'])):
                course.deck(name, span[0], span[1], width=width, top=parameters['island_top_H'])
            for name in ('platform_a', 'platform_b'):
                spec = parameters[name]
                length = spec['length_H']
                thickness = .30
                course.box(name, [spec['center_H'], 0., top - thickness],
                           [length / 2, width / 2, thickness],
                           motion={'period_s': spec['period_s'], 'phase_rad': 0.,
                                   'translation_amplitude_H': list(spec['amplitude_H'])})
                info.setdefault('gap_probe', [spec['center_H'] - length / 2 - .25, 0.])
        elif level == 'tilted_beam':
            half_length = parameters['beam_length_H'] / 2
            center_x = parameters['beam_start_H'] + half_length
            half_thickness = parameters['slab_half_thickness_H']
            center_z = parameters['top_H'] - half_thickness
            quat = _euler_quat([math.radians(parameters['roll_degrees']),
                                math.radians(parameters['pitch_degrees']), 0.])
            course.box('tilted_beam', [center_x, 0., center_z],
                       [half_length, parameters['deck_width_H'] / 2, half_thickness],
                       quat=quat.tolist(), rgba=[.94, .90, .82, 1])
            info['gap_probe'] = [parameters['beam_start_H'] + .5, 0.]
        elif level == 'chasm_crossing':
            a, b = parameters['runup_H']
            course.deck('runup', a, b, width=parameters['course_width_H'])
            la, lb = parameters['landing_H']
            course.deck('landing_a', la, lb, width=parameters['course_width_H'])
            lba, lbb = parameters['landing_b_H']
            course.deck('landing_b', lba, lbb, width=parameters['course_width_H'])
            info['gap_probe'] = [b + parameters['gap_a_H'] / 2, 0.]
            info['scene_fields'] = {'gaps_H': [parameters['gap_a_H'], parameters['gap_b_H']],
                                    'gap_spans_H': [[b, b + parameters['gap_a_H']],
                                                    [lb, lb + parameters['gap_b_H']]]}
        elif level == 'parkour_final':
            width = parameters['catwalk_width_H']
            course.deck('step', parameters['step_deck_H'][0], parameters['step_deck_H'][1],
                        width=parameters['course_width_H'], top=parameters['step_top_H'])
            course.deck('catwalk', parameters['catwalk_H'][0], parameters['catwalk_H'][1],
                        width=width, top=parameters['step_top_H'])
            for index in range(parameters['stone_count']):
                x = parameters['stone_first_H'] + index * (parameters['stone_length_H'] +
                                                           parameters['stone_gap_H'])
                course.deck(f'stone_{index}', x, x + parameters['stone_length_H'],
                            width=parameters['stone_width_H'], top=parameters['stone_top_H'],
                            y=.05 * (-1 if index % 2 else 1))
            spec = parameters['shuttle']
            thickness = .30
            course.box('shuttle', [spec['center_H'], 0., parameters['stone_top_H'] - thickness],
                       [spec['length_H'] / 2, parameters['shuttle_width_H'] / 2, thickness],
                       motion={'period_s': spec['period_s'], 'phase_rad': 0.,
                               'translation_amplitude_H': list(spec['amplitude_H'])})
            info['gap_probe'] = [spec['center_H'] - spec['length_H'] / 2 - .25, 0.]
        return info

    return builder


def course_parameters(level):
    if isinstance(level, (int, np.integer)):
        level = LEVELS[int(level) - 1]
    if level not in LEVELS:
        raise ValueError(f'Unknown hard-course level: {level}')
    return dict(PARAMETERS[level], goal_heights_H=GOAL_HEIGHTS)


def create_arena(model_path, H, origin_xy, level):
    """Compile one hard-course level; ``level`` is 1..10 or a slug in LEVELS."""
    if isinstance(level, (int, np.integer)):
        if not 1 <= int(level) <= len(LEVELS):
            raise ValueError('Level must be 1..10')
        level = LEVELS[int(level) - 1]
    if level not in LEVELS:
        raise ValueError(f'Unknown hard-course level: {level}')
    return build_arena(model_path, H, origin_xy, level_name=level, course_fn=_course(level),
                       parameters=course_parameters(level), kind=KIND, goal_heights=GOAL_HEIGHTS)


__all__ = ['LEVELS', 'KIND', 'GOAL_HEIGHTS', 'PARAMETERS', 'create_arena',
           'course_parameters', 'apply_motion', 'support_height']
