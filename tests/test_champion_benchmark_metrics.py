import math

import numpy as np

from openmotion.bench import champion_benchmark as cb

GATES = {'max_tilt_rad': 0.8, 'max_lateral_H': 1.0, 'flat_rmse_normalized': 0.45,
         'stop_speed_fraction': 0.15, 'restart_forward_H': 1.5,
         'stop_go_final_speed_fraction': 0.5, 'push_max_tilt_rad': 0.8,
         'push_lateral_H': 1.0, 'push_final_speed_fraction': 0.5}


def make_row(H=0.8, command=0.3, full=True, fell=False, fall_reason=None):
    return {'height_m': H, 'command_mps': command, 'full_horizon': full, 'fell': fell,
            'fall_reason': fall_reason, 'status': 'completed'}


def make_trace(times, vel, pos, tilt, scale=None):
    times = np.asarray(times, dtype=float)
    return {'time_s': times,
            'velocity_world': np.asarray(vel, dtype=float),
            'base_pos': np.asarray(pos, dtype=float),
            'tilt': np.asarray(tilt, dtype=float),
            'command_scale': np.asarray(scale if scale is not None else np.ones(len(times)), dtype=float)}


def test_flat_tracking_success_and_rmse_definition():
    # Two equal-duration samples with planar error norm 0 and 2 m/s.
    # Mean error norm = 1.0 m/s; RMSE = sqrt((0+4)/2) = sqrt(2) m/s.
    row = make_row()
    times = [0.0, 1.0, 2.0]
    vel = [[0.3, 0.0], [0.3, 0.0], [2.3, 0.0]]
    pos = [[0.0, 0.0], [0.3, 0.0], [0.6, 0.0]]
    out = cb.score_episode(row, make_trace(times, vel, pos, [0.1, 0.1, 0.1]), 'flat_tracking', GATES)
    assert math.isclose(out['metrics']['tracking_rmse_mps'], math.sqrt(2.0), rel_tol=1e-9)
    assert math.isclose(out['metrics']['planar_error_norm_mean_mps'], 1.0, rel_tol=1e-9)
    # the frozen flat gate is normalized RMSE <= 0.45; sqrt(2)/sqrt(g*H) is far above it
    assert out['task_success'] is False
    assert 'speed_error' in out['metrics']['failure_gates']


def test_flat_tracking_clean_pass():
    row = make_row()
    times = [0.0, 1.0, 2.0, 3.0]
    vel = [[0.3, 0.0]] * 4
    pos = [[i * 0.3, 0.0] for i in range(4)]
    out = cb.score_episode(row, make_trace(times, vel, pos, [0.05] * 4), 'flat_tracking', GATES)
    assert out['task_success'] is True
    assert out['metrics']['failure_gates'] == []


def test_timeout_is_not_success():
    row = make_row(full=False)
    times = [0.0, 1.0]
    vel = [[0.3, 0.0], [0.3, 0.0]]
    pos = [[0.0, 0.0], [0.3, 0.0]]
    out = cb.score_episode(row, make_trace(times, vel, pos, [0.05, 0.05]), 'flat_tracking', GATES)
    assert out['task_success'] is False
    assert out['horizon_completed'] is False
    assert 'horizon_incomplete' in out['metrics']['failure_gates']


def test_stop_go_gate():
    times = np.arange(0.0, 20.0, 0.1)
    # good: slow during 5-9 s, restarts afterwards
    vel_good = np.tile([0.3, 0.0], (len(times), 1))
    vel_good[(times >= 5.0) & (times < 9.0)] = 0.0
    pos_good = np.zeros((len(times), 3))
    pos_good[:, 0] = 0.3 * times
    out = cb.score_episode(make_row(), make_trace(times, vel_good, pos_good, np.full(len(times), 0.05)),
                           'stop_go', GATES)
    assert out['task_success'] is True
    # bad: keeps walking through the stop window
    vel_bad = np.tile([0.3, 0.0], (len(times), 1))
    pos_bad = pos_good.copy()
    out_bad = cb.score_episode(make_row(), make_trace(times, vel_bad, pos_bad, np.full(len(times), 0.05)),
                               'stop_go', GATES)
    assert out_bad['task_success'] is False
    assert 'stop_speed' in out_bad['metrics']['failure_gates']


def test_push_recovery_tilt_gate():
    times = np.arange(0.0, 20.0, 0.1)
    vel = np.tile([0.3, 0.0], (len(times), 1))
    pos = np.zeros((len(times), 3))
    pos[:, 0] = 0.3 * times
    good = np.full(len(times), 0.1)
    bad = np.full(len(times), 0.1)
    bad[(times >= 4.0) & (times <= 6.0)] = 0.9
    ok = cb.score_episode(make_row(), make_trace(times, vel, pos, good), 'push_recovery', GATES)
    assert ok['task_success'] is True
    failed = cb.score_episode(make_row(), make_trace(times, vel, pos, bad), 'push_recovery', GATES)
    assert failed['task_success'] is False
    assert any(g.startswith('push_') and g.endswith('_tilt') for g in failed['metrics']['failure_gates'])
