"""Physical geometry and native-index contracts for the hard course (v3).

The synthetic native model follows the same pattern as the frozen v2 arena
tests so the two course families are checked against identical guarantees:
native indices, masses, keyframes and contact templates must survive arena
construction, and the designed gaps must exist as real unsupported spans.
"""
import math

import mujoco
import numpy as np
import pytest

from openmotion.bench.showcase_hard_course import (
    GOAL_HEIGHTS,
    KIND,
    LEVELS,
    PARAMETERS,
    apply_motion,
    create_arena,
    support_height,
)

NATIVE_XML = '''<mujoco><option gravity="0 0 -9.81"/>
  <worldbody><geom name="floor" type="plane" size="0 0 .1" contype="0" conaffinity="0"/>
  <body name="native_mocap" mocap="true" pos="10 0 1"><geom name="marker" type="sphere" size=".01" contype="0" conaffinity="0"/></body>
  <body name="robot" pos="0 0 .045"><freejoint name="root"/>
    <geom name="left_foot" type="sphere" pos="-.1 0 0" size=".04" mass="1" contype="0" conaffinity="0"/>
    <geom name="right_foot" type="sphere" pos=".1 0 0" size=".04" mass="1" contype="0" conaffinity="0"/>
    <body name="link" pos="0 0 .1"><joint name="hinge" axis="0 1 0"/><geom name="link_geom" type="sphere" size=".02" mass=".1" contype="0" conaffinity="0"/></body>
  </body></worldbody><contact>
  <pair geom1="left_foot" geom2="floor" condim="4" friction=".8 .8 .002 .0002 .0002" solref=".01 1"/>
  <pair geom1="floor" geom2="right_foot" condim="6" friction=".6 .6 .003 .0003 .0003" solref=".02 1"/>
  </contact><actuator><motor name="motor" joint="hinge"/></actuator>
  <sensor><jointpos name="hinge_pos" joint="hinge"/></sensor>
  <keyframe><key name="home" mpos="10 0 1" mquat="1 0 0 0"/></keyframe></mujoco>'''


@pytest.fixture
def native_model(tmp_path):
    path = tmp_path / 'native.xml'
    path.write_text(NATIVE_XML)
    return path


def unsupported_spans(scene, step=.01):
    """Contiguous centreline ranges whose highest support is the receiver."""
    H, receiver = float(scene['height_m']), float(scene['receiver_height_m'])
    spans, current = [], None
    x = scene['run_in_heights']
    while x <= scene['goal_heights'] + 1e-9:
        height = support_height(scene, scene['origin_xy'][0] + x * H, scene['origin_xy'][1], 0.)
        if abs(height - receiver) < 1e-9:
            current = [x, x] if current is None else [current[0], x]
        elif current is not None:
            spans.append((round(current[0], 3), round(current[1], 3)))
            current = None
        x = round(x + step, 6)
    if current is not None:
        spans.append((round(current[0], 3), round(current[1], 3)))
    return [(a, b) for a, b in spans if b - a >= step - 1e-9]


def test_level_catalog_is_complete_and_unique():
    assert len(LEVELS) == 10
    assert len(set(LEVELS)) == 10
    assert set(PARAMETERS) == set(LEVELS)
    for name in LEVELS:
        assert PARAMETERS[name]['finish_start_H'] > 1.0
        assert PARAMETERS[name]['course_width_H'] > 0
    assert KIND.startswith('normalized_hard_course_v3')
    assert GOAL_HEIGHTS > 6.0


@pytest.mark.parametrize('level', LEVELS)
def test_course_preserves_every_native_index(native_model, level):
    native = mujoco.MjModel.from_xml_path(str(native_model))
    model, scene = create_arena(native_model, 1., [0., 0.], level)
    assert (model.nq, model.nv, model.nu, model.nsensor) == (native.nq, native.nv, native.nu, native.nsensor)
    for object_type, count in [(mujoco.mjtObj.mjOBJ_BODY, native.nbody),
                               (mujoco.mjtObj.mjOBJ_GEOM, native.ngeom),
                               (mujoco.mjtObj.mjOBJ_JOINT, native.njnt),
                               (mujoco.mjtObj.mjOBJ_ACTUATOR, native.nu)]:
        for index in range(count):
            assert mujoco.mj_id2name(model, object_type, index) == mujoco.mj_id2name(native, object_type, index)
    assert model.nmocap == native.nmocap + len(scene['mocap_ids'])
    assert np.sum(model.body_mass) == pytest.approx(np.sum(native.body_mass))
    np.testing.assert_array_equal(model.key_qpos, native.key_qpos)
    assert scene['kind'] == KIND
    assert scene['receiver_is_failure'] is True
    assert scene['goal_x_m'] == pytest.approx(scene['origin_xy'][0] + GOAL_HEIGHTS * 1.0)
    assert scene['supports'], 'a course must add at least one support'
    for support in scene['supports']:
        assert len(support['half_size_m']) == 3
        assert all(value > 0 for value in support['half_size_m'])


def test_flat_run_has_no_unsupported_span(native_model):
    _, scene = create_arena(native_model, 1., [0., 0.], 'flat_run')
    assert unsupported_spans(scene) == []


def test_step_ascent_rises_then_descends(native_model):
    _, scene = create_arena(native_model, 1., [0., 0.], 'step_ascent')
    riser = PARAMETERS['step_ascent']['riser_H']
    tops = sorted({round(support['center_m'][2] + support['half_size_m'][2], 4)
                   for support in scene['supports']})
    assert max(tops) == pytest.approx(3 * riser, abs=1e-6)
    assert unsupported_spans(scene) == []
    heights = [support_height(scene, x, 0., 0.) for x in (1.1, 2.6, 4.2)]
    assert heights[0] < heights[1] > heights[2], 'the course must climb then descend'


def test_platform_drop_has_a_ledge(native_model):
    _, scene = create_arena(native_model, 1., [0., 0.], 'platform_drop')
    drop = PARAMETERS['platform_drop']['drop_H']
    heights = [support_height(scene, x, 0., 0.) for x in (2.6, 3.6)]
    assert heights[0] - heights[1] == pytest.approx(drop, abs=1e-6)


def test_sparse_stones_have_real_gaps(native_model):
    _, scene = create_arena(native_model, 1., [0., 0.], 'sparse_stones')
    spans = unsupported_spans(scene)
    stones = PARAMETERS['sparse_stones']['stones']
    designed = PARAMETERS['sparse_stones']['inter_stone_gap_H']
    # One entry gap, one gap between each consecutive pair of stones, and the
    # step down to the exit deck.
    assert len(spans) == stones + 1, f'expected {stones + 1} gaps, got {spans}'
    widths = sorted(end - start for start, end in spans)
    assert all(width < 0.25 for width in widths), f'a gap is too wide to step: {widths}'
    interior = widths[1:-1]
    assert len(interior) == stones - 1
    for width in interior:
        assert width == pytest.approx(designed, abs=0.05), f'interior gap {width} differs from design'
    tops = {round(support['center_m'][2] + support['half_size_m'][2], 4)
            for support in scene['supports']
            if any(support['name'].endswith(f'stone_{index}') for index in range(stones))}
    wanted = {round(value, 4) for value in PARAMETERS['sparse_stones']['top_heights_H']}
    assert tops == wanted, 'every stone keeps its designed height'


def test_chasm_gaps_match_the_design(native_model):
    _, scene = create_arena(native_model, 1., [0., 0.], 'chasm_crossing')
    spans = unsupported_spans(scene)
    widths = [end - start for start, end in spans]
    designed = [PARAMETERS['chasm_crossing']['gap_a_H'], PARAMETERS['chasm_crossing']['gap_b_H']]
    assert len(widths) == 2
    for width, wanted in zip(widths, designed):
        assert width == pytest.approx(wanted, abs=0.03)
    assert scene['gaps_H'] == designed


def test_narrow_beam_is_narrow_and_supported(native_model):
    _, scene = create_arena(native_model, 1., [0., 0.], 'narrow_beam')
    beam = next(support for support in scene['supports'] if support['name'].endswith('beam'))
    width = 2 * beam['half_size_m'][1]
    assert width == pytest.approx(PARAMETERS['narrow_beam']['deck_width_H'], abs=1e-6)
    assert width < 0.6, 'the beam must be genuinely narrow'
    assert unsupported_spans(scene) == []
    off_beam = support_height(scene, beam['center_m'][0], width, 0.)
    assert off_beam < 0, 'stepping off the beam must fall to the low receiver'


def test_tilted_beam_is_actually_tilted(native_model):
    _, scene = create_arena(native_model, 1., [0., 0.], 'tilted_beam')
    beam = next(support for support in scene['supports'] if support['name'].endswith('tilted_beam'))
    quat = np.asarray(beam['quat'], dtype=float)
    assert not np.allclose(quat, [1, 0, 0, 0], atol=1e-6)
    roll = math.degrees(2 * math.asin(float(quat[1])))
    assert abs(roll) == pytest.approx(PARAMETERS['tilted_beam']['roll_degrees'], abs=0.5)
    left = support_height(scene, beam['center_m'][0], -0.2, 0.)
    right = support_height(scene, beam['center_m'][0], 0.2, 0.)
    assert abs(left - right) > 0.03, 'a cross slope must produce a lateral height difference'


def test_moving_platforms_actually_move_and_return(native_model):
    model, scene = create_arena(native_model, 1., [0., 0.], 'moving_platforms')
    data = mujoco.MjData(model)
    moving = [support for support in scene['supports'] if 'motion' in support]
    assert len(scene['mocap_ids']) == 2
    assert len(moving) == 2
    # Each platform has its own period, so the phase must be evaluated per
    # platform rather than against a shared clock.
    for support in moving:
        # The native model may already own mocap bodies, so the platform's pose
        # must be read through its recorded mocap id, not by enumeration order.
        index = support['mocap_id']
        period = support['motion']['period_s']
        apply_motion(model, data, scene, 0.)
        start = data.mocap_pos[index].copy()
        apply_motion(model, data, scene, period / 4)
        quarter = data.mocap_pos[index].copy()
        apply_motion(model, data, scene, period / 2)
        half = data.mocap_pos[index].copy()
        apply_motion(model, data, scene, period)
        full = data.mocap_pos[index].copy()
        assert np.max(np.abs(quarter - start)) > 0.05, 'a platform must translate over a quarter period'
        assert np.max(np.abs(half - start)) < 1e-6, 'a half period must return the platform'
        assert np.max(np.abs(full - start)) < 1e-6, 'a full period must return the platform'
    with pytest.raises(ValueError):
        apply_motion(model, data, scene, float('nan'))


def test_moving_platform_gaps_narrow_at_the_closest_phase(native_model):
    _, scene = create_arena(native_model, 1., [0., 0.], 'moving_platforms')
    platform = next(support for support in scene['supports'] if support['name'].endswith('platform_b'))
    half_length = platform['half_size_m'][0]
    amplitude = platform['motion']['translation_amplitude_H']
    finish = min(support['center_m'][0] - support['half_size_m'][0]
                 for support in scene['supports'] if support['name'].endswith('finish'))
    closest = platform['center_m'][0] + half_length + amplitude[0] - finish
    farthest = platform['center_m'][0] + half_length - amplitude[0] - finish
    assert closest >= -0.05, 'the platform must reach the far deck at its closest phase'
    assert farthest <= 0.35, 'the largest gap must stay within a reachable step'


def test_parkour_combination_contains_every_feature(native_model):
    _, scene = create_arena(native_model, 1., [0., 0.], 'parkour_final')
    names = [support['name'] for support in scene['supports']]
    for token in ('step', 'catwalk', 'stone_0', 'shuttle'):
        assert any(name.endswith(token) for name in names), f'parkour must contain {token}'
    assert len(scene['mocap_ids']) == 1
    assert unsupported_spans(scene), 'the combination must include real gaps'


def test_support_height_rejects_nonfinite_input(native_model):
    _, scene = create_arena(native_model, 1., [0., 0.], 'flat_run')
    with pytest.raises(ValueError):
        support_height(scene, float('inf'), 0., 0.)


def test_unknown_level_is_rejected(native_model):
    with pytest.raises(ValueError):
        create_arena(native_model, 1., [0., 0.], 'not_a_level')
    with pytest.raises(ValueError):
        create_arena(native_model, 1., [0., 0.], 11)
