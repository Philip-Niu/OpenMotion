"""Analyze the TWIST2 formal motion-tracking track against the frozen gates."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(r'/path/to/openmotion')
DATA = ROOT / 'Paper' / 'data' / 'twist2_motion_track_v1'
OUT = DATA


def wilson(success, n, z=1.959963984540054):
    if n == 0:
        return None
    p = success / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def main():
    protocol = json.loads((DATA / 'protocols.json').read_text(encoding='utf-8'))
    gates = protocol['gates']
    episodes = [json.loads(line) for line in (DATA / 'formal_episodes.jsonl').read_text(encoding='utf-8').splitlines() if line]
    for ep in episodes:
        failures = []
        if not ep['horizon_completed']:
            failures.append('fall:' + str(ep.get('fall_reason')))
        if ep['joint_tracking_rmse_rad'] is None or ep['joint_tracking_rmse_rad'] > gates['joint_tracking_rmse_rad']:
            failures.append('joint_tracking')
        if ep['root_height_rmse_m'] is None or ep['root_height_rmse_m'] > gates['root_height_rmse_m']:
            failures.append('root_height')
        ep['task_success'] = not failures
        ep['failure_gates'] = failures
    by_clip = defaultdict(list)
    for ep in episodes:
        by_clip[ep['clip']].append(ep)
    rows = []
    for clip, eps in sorted(by_clip.items()):
        n = len(eps)
        success = sum(1 for e in eps if e['task_success'])
        joint = [e['joint_tracking_rmse_rad'] for e in eps if e['joint_tracking_rmse_rad'] is not None]
        height = [e['root_height_rmse_m'] for e in eps if e['root_height_rmse_m'] is not None]
        rows.append({'clip': clip, 'episodes': n, 'successes': success,
                     'success_rate': success / n,
                     'wilson95': json.dumps(wilson(success, n)),
                     'falls': sum(1 for e in eps if not e['horizon_completed']),
                     'mean_joint_tracking_rmse_rad': sum(joint) / len(joint) if joint else None,
                     'mean_root_height_rmse_m': sum(height) / len(height) if height else None})
    n = len(episodes)
    success = sum(1 for e in episodes if e['task_success'])
    overall = {'episodes': n, 'successes': success, 'success_rate': success / n,
               'wilson95': wilson(success, n),
               'falls': sum(1 for e in episodes if not e['horizon_completed']),
               'mean_joint_tracking_rmse_rad': sum(e['joint_tracking_rmse_rad'] for e in episodes) / n,
               'mean_root_height_rmse_m': sum(e['root_height_rmse_m'] for e in episodes) / n}
    with (OUT / 'test_summary.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / 'analysis.json').write_text(json.dumps({'protocol_id': protocol['protocol_id'],
                                                   'gates': gates,
                                                   'overall': overall,
                                                   'per_clip': rows},
                                                  indent=2), encoding='utf-8')
    motion_manifest = json.loads((ROOT / 'Source' / 'openmotion' / 'catalog' / 'twist2_motion_manifest_v1.json').read_text(encoding='utf-8'))
    clips = protocol['motion_holdout']['formal_clips']
    provenance = {
        'schema': 'openmotion.twist2_motion_track_provenance.v1',
        'protocol_sha256': hashlib.sha256((DATA / 'protocols.json').read_bytes()).hexdigest(),
        'episodes_sha256': hashlib.sha256((DATA / 'formal_episodes.jsonl').read_bytes()).hexdigest(),
        'policy_assets': 'assets/ckpts/twist2_1017_20k.onnx + assets/g1/g1_sim2sim_29dof.xml at pinned commit',
        'repo_commit': protocol['method']['repo_commit'],
        'motion_files': {clip: motion_manifest['motions'][clip] for clip in clips},
        'initial_state_seeds': protocol['initial_state']['test_seeds'],
        'held_out_motions': protocol['motion_holdout']['held_out_clips'],
        'execution': {'physics_dt_s': 0.001, 'policy_hz': 100, 'device': 'cpu', 'horizon_s': 8.0},
    }
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'overall': overall, 'per_clip': rows}, indent=2))


if __name__ == '__main__':
    main()
