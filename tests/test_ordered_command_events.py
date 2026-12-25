"""Causality and sampling of real-time command journals with a paused clock."""
import numpy as np
import pytest

from openmotion.bench.command_events import ORDERED_SCHEMA
from test_common_task_scoring_v3 import trace, score, V


def journal(tmp_path, preparation=True):
    a, m = trace(tmp_path, 'stop_go', dt=.01)
    m['command_event_schema'] = ORDERED_SCHEMA
    records = {
        'requested': [(0, 3, 'task', V, -1), (5, 20, 'task', 0, -1), (9, 30, 'task', V, -1)],
        'applied': [(0, 1, 'preparation', 0, -1), (.004, 4, 'task', V, 0),
                    (.009, 6, 'task', V, 0), (5.004, 21, 'task', 0, 1), (9.004, 31, 'task', V, 2)],
        'consumed': [(0, 2, 'preparation', 0, 0), (.009, 5, 'task', .6*V, 1),
                     (.009, 7, 'task', .8*V, 2), (5.009, 22, 'task', .4*V, 3), (9.009, 32, 'task', .8*V, 4)],
    }
    if not preparation:
        records['applied'] = records['applied'][1:]
        records['consumed'] = [(*r[:4], r[4]-1) for r in records['consumed'][1:]]
    for stage, rows in records.items():
        t, seq, phase, value, parent = zip(*rows)
        a[stage+'_event_time_s'] = np.array(t, dtype=float)
        a[stage+'_event_sequence'] = np.array(seq, dtype=np.int64)
        a[stage+'_event_phase'] = np.array(phase)
        a[stage+'_event_command'] = np.c_[value, np.zeros((len(rows), 2))]
        if stage == 'applied': a['applied_requested_index'] = np.array(parent)
        if stage == 'consumed': a['consumed_applied_index'] = np.array(parent)
    resample(a)
    return a, m


def resample(a):
    for stage in ('requested', 'applied', 'consumed'):
        ix = np.searchsorted(a[stage+'_event_time_s'], a['time_s'], side='right') - 1
        valid = ix >= 0
        a[stage+'_command_available'] = valid
        out = np.zeros((len(ix), 3))
        out[valid] = a[stage+'_event_command'][ix[valid]]
        a[stage+'_command'] = out
        task = np.zeros(len(ix), dtype=bool)
        task[valid] = a[stage+'_event_phase'][ix[valid]] == 'task'
        a[stage+'_task_command_available'] = task


@pytest.mark.parametrize('preparation', [True, False])
def test_delayed_first_delivery_and_equal_time_updates_preserve_requested_score(tmp_path, preparation):
    a, m = journal(tmp_path, preparation)
    r = score(tmp_path, a, m)
    assert r['ok'] and r['measurement_gates_pass'] and r['task_success'] is None
    assert r['metrics']['tracking_rmse_mps'] == pytest.approx(0, abs=1e-12)
    d = r['command_legality']['journal']['stages']['consumed']
    assert d['equal_time_updates'] == 1
    assert d['first_task_event_delay_s'] == .009
    assert d['unavailable_samples'] == (0 if preparation else 1)
    assert d['task_unavailable_samples'] == 1
    assert d['preparation_events'] == int(preparation)
    assert a['consumed_command'][1, 0] == pytest.approx(.8*V)


def test_many_updates_at_paused_initial_sim_time_are_retained(tmp_path):
    a, m = journal(tmp_path, preparation=False)
    a['applied_event_time_s'][:2] = 0
    a['consumed_event_time_s'][:2] = 0
    resample(a)
    r = score(tmp_path, a, m)
    assert r['ok']
    assert r['command_legality']['journal']['stages']['consumed']['equal_time_updates'] == 1
    assert a['consumed_command'][0, 0] == pytest.approx(.8*V)


@pytest.mark.parametrize('bad', [
    'same_time_future_parent', 'duplicate_sequence', 'reversed_time', 'late_preparation',
    'nonzero_preparation', 'moving_preparation', 'hidden_availability',
    'future_fill', 'prep_as_task', 'phase_mismatch', 'wrong_frame', 'applied_scale',
    'unconsumed_stop', 'missing_sequence', 'unsigned_wrap',
])
def test_bad_async_provenance_is_rejected_before_scoring(tmp_path, bad):
    a, m = journal(tmp_path)
    if bad == 'same_time_future_parent': a['consumed_applied_index'][1] = 2
    elif bad == 'duplicate_sequence': a['consumed_event_sequence'][1] = 4
    elif bad == 'reversed_time': a['consumed_event_time_s'][2] = .008
    elif bad == 'late_preparation': a['requested_event_sequence'][0] = 0
    elif bad == 'nonzero_preparation': a['applied_event_command'][0, 0] = V
    elif bad == 'moving_preparation': a['applied_event_time_s'][0] = -.001
    elif bad == 'hidden_availability': a['consumed_command_available'][0] = False
    elif bad == 'future_fill':
        a, m = journal(tmp_path, False)
        a['consumed_command'][0, 0] = V
    elif bad == 'prep_as_task': a['consumed_task_command_available'][0] = True
    elif bad == 'phase_mismatch': a['consumed_event_phase'][0] = 'task'
    elif bad == 'wrong_frame': m['applied_command_frame'] = 'body'
    elif bad == 'applied_scale': a['applied_event_command'][1, 0] = .5*V
    elif bad == 'unconsumed_stop':
        a['consumed_applied_index'][3] = 2
    elif bad == 'missing_sequence': del a['applied_event_sequence']
    elif bad == 'unsigned_wrap':
        a['applied_event_sequence'] = np.array([1, 4, 6, 21, 2**64-1], dtype=np.uint64)
    if bad not in ('hidden_availability', 'future_fill', 'prep_as_task'):
        resample(a)
    r = score(tmp_path, a, m)
    assert not r['ok'] and r['task_success'] is None and r['measurement_gates_pass'] is None


def test_consuming_the_stop_request_after_restart_is_not_valid_delivery(tmp_path):
    a, m = journal(tmp_path)
    a['consumed_event_time_s'][3] = 9.008
    a['consumed_event_sequence'][3] = 31
    a['applied_event_sequence'][-1] = 32
    a['applied_event_time_s'][-1] = 9.009
    a['consumed_event_sequence'][-1] = 33
    a['consumed_event_time_s'][-1] = 9.010
    resample(a)
    r = score(tmp_path, a, m)
    assert not r['ok'] and 'unconsumed physical task command' in r['problems'][0]


def test_unknown_schema_does_not_fall_back_to_legacy(tmp_path):
    a, m = journal(tmp_path)
    m['command_event_schema'] = 'openmotion.command_events.unreviewed'
    r = score(tmp_path, a, m)
    assert not r['ok'] and 'unsupported command_event_schema' in r['problems'][0]


def test_same_timestamp_last_request_cannot_hide_a_wrong_task_request(tmp_path):
    a, m = journal(tmp_path, preparation=False)
    # A zero request before the real initial walking request, both at t=0.
    # It is mislabeled as task, causally delivered, then hidden by ZOH sampling.
    a['requested_event_time_s'] = np.r_[0., a['requested_event_time_s']]
    a['requested_event_sequence'] = np.r_[0, a['requested_event_sequence']]
    a['requested_event_phase'] = np.concatenate((['task'], a['requested_event_phase']))
    a['requested_event_command'] = np.vstack(([0.,0.,0.], a['requested_event_command']))
    a['applied_requested_index'] += 1
    for stage, seq in [('applied', 1), ('consumed', 2)]:
        a[stage+'_event_time_s'] = np.r_[0., a[stage+'_event_time_s']]
        a[stage+'_event_sequence'] = np.r_[seq, a[stage+'_event_sequence']]
        a[stage+'_event_phase'] = np.concatenate((['task'], a[stage+'_event_phase']))
        a[stage+'_event_command'] = np.vstack(([0.,0.,0.], a[stage+'_event_command']))
    a['applied_requested_index'] = np.r_[0, a['applied_requested_index']]
    a['consumed_applied_index'] = np.r_[0, a['consumed_applied_index']+1]
    resample(a)
    r = score(tmp_path, a, m)
    assert not r['ok'] and 'frozen task schedule' in r['problems'][0]
