"""Ordered physical command journals for asynchronous controllers.

Simulator time can remain fixed while a solver prepares or updates a command.
The journal's global sequence preserves causality at equal timestamps. Sampled
arrays are right-continuous projections of this journal, not invented callbacks.
"""
from __future__ import annotations

import numpy as np

ORDERED_SCHEMA = 'openmotion.command_events.ordered.v1'
STAGES = ('requested', 'applied', 'consumed')


def validate_ordered_command_events(z, time_s, contract):
    """Return canonical events and explicit preparation/delivery information.

All velocities must already have physically justified conversion into the
contract frame. This function does not infer a rotation or attest a recorder.
"""
    if str(np.asarray(z['command_event_schema']).item()) != ORDERED_SCHEMA:
        raise ValueError('unsupported command_event_schema')
    events, sequences, phases, indices = {}, {}, {}, {}
    details = {'schema': ORDERED_SCHEMA,
               'sampling': 'right_continuous_last_event', 'stages': {}}
    start, end = float(time_s[0]), float(time_s[-1])
    from openmotion.bench.physical_preparation import task_window
    window=task_window(z,time_s)
    dynamic=window is not None
    task_start=window['task_start_time_s'] if dynamic else start
    for stage in STAGES:
        for key in ('unit', 'frame'):
            a = np.asarray(z[f'{stage}_command_{key}'])
            expected = contract['command_contract'][key]
            if a.ndim != 0 or str(a.item()) != expected:
                raise ValueError(f'{stage}_command_{key} must explicitly be {expected!r}')
        t = np.asarray(z[f'{stage}_event_time_s'], dtype=float)
        v = np.asarray(z[f'{stage}_event_command'], dtype=float)
        s = np.asarray(z[f'{stage}_event_sequence'])
        p = np.asarray(z[f'{stage}_event_phase'])
        if (t.ndim != 1 or not len(t) or not np.isfinite(t).all()
                or np.any(np.diff(t) < 0) or v.shape != (len(t), 3)
                or not np.isfinite(v).all() or s.shape != t.shape
                or s.dtype.kind not in 'iu' or np.any(s < 0)
                or any(int(b) <= int(a) for a, b in zip(s[:-1], s[1:]))
                or p.shape != t.shape or p.dtype.kind not in 'US'
                or not np.isin(p, ('preparation', 'task')).all()):
            raise ValueError(f'invalid ordered {stage} command events')
        if t[-1] > end + 1e-9:
            raise ValueError(f'{stage} event extends beyond the physical trace')
        prep = p == 'preparation'
        if not dynamic and stage == 'requested' and (prep.any() or t[0] > start + 1e-9):
            raise ValueError('physical task request must initialize the episode')
        if prep.any():
            if (np.any(t[prep] < start-1e-9) or np.any(t[prep] > task_start+1e-9)
                    or (not dynamic and np.any(t[prep] != start)) or np.any(v[prep] != 0)
                    or np.any(np.diff(prep.astype(int)) > 0)):
                raise ValueError('preparation must be zero-command, ordered before task delivery' if dynamic else
                                 'preparation must be zero-command, paused at episode start, before task delivery')
        if dynamic:
            if np.any(t[~prep]<task_start-1e-9) or (len(t[~prep]) and stage=='requested' and abs(t[~prep][0]-task_start)>1e-9):
                raise ValueError('first physical task request must match task_start_time_s')
            if stage=='requested' and not len(t[~prep]):
                raise ValueError('physical preparation needs explicit task request')
        # Unavailable numeric slots are explicitly masked. They are not a
        # future command, a zero request, or evidence of task consumption.
        ix = np.searchsorted(t, time_s, side='right') - 1
        available = ix >= 0
        declared = np.asarray(z[f'{stage}_command_available'])
        sampled = np.asarray(z[f'{stage}_command'], dtype=float)
        if (declared.dtype.kind != 'b' or declared.shape != time_s.shape
                or not np.array_equal(declared, available)
                or sampled.shape != (len(time_s), 3)
                or not np.isfinite(sampled).all()
                or np.any(sampled[~available] != 0)
                or not np.allclose(sampled[available], v[ix[available]], rtol=0, atol=1e-9)):
            raise ValueError(f'{stage} sampled command or availability disagrees with its ordered journal')
        task_available = np.zeros(len(time_s), dtype=bool)
        task_available[available] = p[ix[available]] == 'task'
        if f'{stage}_task_command_available' in z:
            explicit = np.asarray(z[f'{stage}_task_command_available'])
            if explicit.dtype.kind != 'b' or not np.array_equal(explicit, task_available):
                raise ValueError(f'{stage} task availability mislabels preparation')
        task_times = t[~prep]
        details['stages'][stage] = {
            'preparation_events': int(prep.sum()),
            'task_events': int((~prep).sum()),
            'unavailable_samples': int((~available).sum()),
            'task_unavailable_samples': int((~task_available).sum()),
            'first_task_event_delay_s': float(task_times[0] - task_start) if len(task_times) else None,
            'equal_time_updates': int((np.diff(t) == 0).sum()),
        }
        if dynamic:
            details['stages'][stage]['first_task_event_since_physical_start_s']=float(task_times[0]-start) if len(task_times) else None
        events[stage], sequences[stage], phases[stage] = (t, v), s, p
    journal = sorted((int(s), float(t), stage) for stage in STAGES
                     for s, t in zip(sequences[stage], events[stage][0]))
    if (len({row[0] for row in journal}) != len(journal)
            or any(b[1] < a[1] - 1e-9 for a, b in zip(journal[:-1], journal[1:]))):
        raise ValueError('global command sequence is duplicated or reverses simulator time')
    first_request = int(sequences['requested'][np.flatnonzero(phases['requested']=='task')[0]]) if dynamic else int(sequences['requested'][0])
    for stage in ('applied', 'consumed'):
        if any(int(s) >= first_request for s in sequences[stage][phases[stage] == 'preparation']):
            raise ValueError('preparation event follows the first physical task request')
    for stage, parent in (('applied', 'requested'), ('consumed', 'applied')):
        key = f'{stage}_{parent}_index'
        raw = np.asarray(z[key])
        t, v = events[stage]
        pt, pv = events[parent]
        if raw.shape != t.shape or raw.dtype.kind not in 'iu':
            raise ValueError(f'{key} must be an integer event-index vector')
        ix = raw.astype(np.int64)
        prep = phases[stage] == 'preparation'
        linked = (~prep if not dynamic else ~(prep & (ix==-1))) if stage=='applied' else np.ones(len(t),dtype=bool)
        if ((stage == 'applied' and not dynamic and np.any(ix[prep] != -1))
                or np.any(ix[linked] < 0) or np.any(ix[linked] >= len(pt))
                or np.any(np.diff(ix[linked]) < 0)):
            raise ValueError(f'{key} has invalid or reversed event lineage')
        child = np.flatnonzero(linked)
        pix = ix[linked]
        if (np.any(pt[pix] > t[linked] + 1e-9)
                or any(int(sequences[parent][j]) >= int(sequences[stage][i])
                       for i, j in zip(child, pix))):
            raise ValueError(f'{stage} command uses a future {parent} event')
        if stage == 'applied':
            if not np.allclose(v[linked], pv[pix], rtol=0, atol=1e-9):
                raise ValueError('applied physical command differs from its referenced requested event')
            if dynamic and not np.array_equal(phases[stage][linked],phases[parent][pix]):
                raise ValueError('application phase differs from its actual requested parent')
        elif not np.array_equal(phases[stage], phases[parent][ix]):
            raise ValueError('consumption phase differs from its actual applied parent')
        indices[stage] = ix
    rt, rv = events['requested']
    changes = np.r_[0, np.flatnonzero(np.any(np.diff(rv, axis=0) != 0, axis=1)) + 1]
    task_consumption = phases['consumed'] == 'task'
    consumed_requests = indices['applied'][indices['consumed'][task_consumption]]
    consumption_times = events['consumed'][0][task_consumption]
    for lo, hi in zip(changes, np.r_[changes[1:], len(rt)]):
        segment_end = rt[hi] if hi < len(rt) else end
        if rt[lo] >= end or segment_end <= task_start:
            continue
        if not np.any((consumed_requests >= lo) & (consumed_requests < hi)
                      & (consumption_times >= max(rt[lo], start) - 1e-9)
                      & (consumption_times < segment_end)):
            raise ValueError('unconsumed physical task command transition')
    return events, details
