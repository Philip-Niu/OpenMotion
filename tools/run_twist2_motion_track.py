"""G3: TWIST2 whole-body motion-tracking formal track (independent from speed control).

One method (frozen TWIST2 policy), three formal clips from the official example set,
twenty unseen initial phases per clip, frozen horizon and tracking gates. The seven
remaining official clips are held out and never used here.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TWIST2_ROOT = Path(__file__).resolve().parents[1] / 'external' / 'TWIST2'


def load_protocol(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _qpos_tilt(quat_wxyz) -> float:
    w, x, y, z = [float(v) for v in quat_wxyz]
    return math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y))))


def run_clip_episodes(args) -> list[dict]:
    clip, phases, seeds, root, horizon, fall_height = args
    import sys
    sys.path.insert(0, str(ROOT))
    from openmotion.integrations.twist2 import runtime
    replay = runtime.Replay(str(root), motion=clip, phase_s=0.0)
    episodes = []
    for phase, seed in zip(phases, seeds):
        replay.phase_s = float(phase)
        replay.set_initial_from_reference(joint_noise_std=0.005, seed=int(seed))
        steps = int(round(horizon / 0.001))
        joint_sq, height_sq, samples = 0.0, 0.0, 0
        fell = False
        reason = None
        max_tilt = 0.0
        for i in range(steps):
            replay.tick()
            if i % 10 == 0:
                pos, rot, vel, angular, dof = replay.reference.frame(phase + i * 0.001)[:5]
                qpos = replay.data.qpos
                qdof = qpos[7:36]
                rdof = dof[0].numpy()
                diff = qdof - rdof
                joint_sq += float(diff @ diff)
                z = float(qpos[2])
                rz = float(pos[0, 2])
                height_sq += (z - rz) ** 2
                samples += 1
                tilt = _qpos_tilt(qpos[3:7])
                max_tilt = max(max_tilt, tilt)
                if z < fall_height:
                    fell, reason = True, 'height'
                elif tilt > 1.0:
                    fell, reason = True, 'tilt'
                if fell:
                    break
        joint_rmse = math.sqrt(joint_sq / samples / 29.0) if samples else None
        height_rmse = math.sqrt(height_sq / samples) if samples else None
        episodes.append({
            'schema': 'openmotion.twist2_motion_episode.v1',
            'clip': clip,
            'initial_phase_s': float(phase),
            'initial_state_seed': int(seed),
            'horizon_s': horizon,
            'physics_steps': steps,
            'exposure_s': (i + 1) * 0.001 if samples else 0.0,
            'fell': fell,
            'fall_reason': reason,
            'horizon_completed': bool(not fell),
            'joint_tracking_rmse_rad': joint_rmse,
            'root_height_rmse_m': height_rmse,
            'max_tilt_rad': max_tilt,
        })
    return episodes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--phase', choices=['dev', 'formal'], required=True)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args(argv)
    protocol = load_protocol(Path(args.protocol))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    root = TWIST2_ROOT
    horizon = float(protocol['scheduling']['horizon_s'])
    fall_height = 0.35
    import sys
    sys.path.insert(0, str(ROOT))
    from openmotion.integrations.twist2 import runtime
    jobs = []
    if args.phase == 'dev':
        clips = protocol['motion_holdout']['formal_clips'][:2]
        dev_phases = protocol['initial_state']['development_phases_s']
        dev_seeds = protocol['initial_state']['test_seeds'][:2]
        for clip in clips:
            ref = runtime.Reference(root, motion=clip)
            length = float(ref.lib.get_motion_length(ref.torch.zeros(1, dtype=ref.torch.int)).item())
            phases = [p for p in dev_phases if p < length - horizon]
            jobs.append((clip, phases, dev_seeds[:len(phases)], root, horizon, fall_height))
    else:
        clips = protocol['motion_holdout']['formal_clips']
        seeds = protocol['initial_state']['test_seeds']
        for clip in clips:
            ref = runtime.Reference(root, motion=clip)
            length = float(ref.lib.get_motion_length(ref.torch.zeros(1, dtype=ref.torch.int)).item())
            lo, hi = 1.0, length - horizon - 1.0
            phases = [lo + (hi - lo) * (k + 0.5) / len(seeds) for k in range(len(seeds))]
            jobs.append((clip, phases, seeds, root, horizon, fall_height))
    if args.limit:
        jobs = jobs[:args.limit]
    tic = time.perf_counter()
    episodes = []
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run_clip_episodes, jobs):
            episodes.extend(result)
    episodes.sort(key=lambda e: (e['clip'], e['initial_phase_s']))
    (out / 'episodes.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in episodes), encoding='utf-8')
    valid = [e for e in episodes if e['horizon_completed']]
    summary = {
        'protocol_id': protocol['protocol_id'],
        'phase': args.phase,
        'episodes': len(episodes),
        'horizon_completed': len(valid),
        'falls': len(episodes) - len(valid),
        'mean_joint_tracking_rmse_rad': (sum(e['joint_tracking_rmse_rad'] for e in valid) / len(valid)) if valid else None,
        'mean_root_height_rmse_m': (sum(e['root_height_rmse_m'] for e in valid) / len(valid)) if valid else None,
        'wall_s': time.perf_counter() - tic,
    }
    (out / f'{args.phase}_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
