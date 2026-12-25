"""Identity-bound queue for the Cassie native six-task profile.

This is deliberately separate from the common 19-actuator Figure-1 runner. The
native CassieSim closed-chain model, passive joints and released controller are
preserved. The adapter only adds an immutable queue identity and rewrites the
native trace-v2 metadata so the result cannot be confused with a common-protocol
Playground row.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from openmotion.bench import champion_contract_v2 as cc
from openmotion.bench import run_identity as ri
from openmotion.bench import trace_v2
from tools import run_cassie_native_six_tasks as native

BODY = 'agility_cassie'
DEPLOYMENT_ID = 'agility_cassie_native_v1'
SCHEMA = 'openmotion.native_six_queue.v1'


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _protocol(tasks, horizon: float) -> dict:
    gates = {
        'max_tilt_rad': 0.8, 'max_lateral_H': 1.0,
        'flat_min_speed_fraction': 0.5, 'flat_relative_rmse': 0.45,
        'stop_speed_fraction': 0.15, 'restart_forward_H': 1.5,
        'stop_go_final_speed_fraction': 0.5, 'push_max_tilt_rad': 0.8,
        'push_lateral_H': 1.0, 'push_final_speed_fraction': 0.5,
    }
    doc = {
        'protocol_id': 'native-cassie-six-task-v1',
        'status': 'frozen',
        'frozen_utc': '2026-11-30T00:00:00Z',
        'native_backend': 'cassie',
        'tasks': {
            task: {
                'gates': dict(gates),
                'duration_s': float(horizon),
                'goal_H': float(native.TASKS[task]['goal_H']),
                'terrain': native.TASKS[task]['terrain'],
            }
            for task in tasks
        },
    }
    doc['protocol_sha256'] = cc.canonical_protocol_digest(doc)
    return doc


def _deployment(actor_path: Path, tasks) -> dict:
    resources = []
    xml_hashes = {}
    for task in tasks:
        terrain = native.TASKS[task]['terrain']
        xml = native.SOURCE / 'cassie/cassiemujoco' / f'cassie_bench_{terrain}.xml'
        digest = _sha(xml)
        xml_hashes[terrain] = digest
        resources.append({'key': f'cassie:model:{terrain}', 'role': 'model_xml',
                          'path': str(xml), 'sha256': digest, 'size': xml.stat().st_size})
    actor_digest = _sha(actor_path)
    resources.append({'key': 'cassie:actor', 'role': 'policy_weights',
                      'path': str(actor_path), 'sha256': actor_digest,
                      'size': actor_path.stat().st_size})
    config = {
        'backend': 'native_cassie_xhn_osu',
        'adapter_sha256': _sha(Path(__file__).resolve()),
        'control_dt_s': 0.03,
        'physics_dt_s': 0.0005,
        'horizon_s': 20.0,
        'command_mps': native.COMMAND_MPS,
        'checkpoint': native.CHECKPOINT,
        'stop_schedule': native.STOP_SCHEDULE,
        'pushes': native.PUSHES,
        'push_force_n': native.PUSH_FORCE_N,
    }
    return {
        'deployment_id': DEPLOYMENT_ID,
        'body_id': BODY,
        'method': 'native_xhn_osu_ppo',
        'algorithm_id': 'native_xhn_osu_ppo',
        'family': 'reward_driven_rl',
        'backend': 'native_cassie',
        'controller_implementation': 'cassie_native_xhn_osu_ppo',
        'policy_not_applicable': False,
        'checkpoint_sha256': actor_digest,
        'config_sha256': ri.canonical_sha256(config),
        'model_sha256': ri.canonical_sha256(xml_hashes),
        'resources': resources,
    }


def _write_snapshot(out: Path, spec: dict, protocol: dict, deployment: dict,
                    identity: dict) -> None:
    snap = out / 'snapshot'
    snap.mkdir(parents=True, exist_ok=True)
    (snap / 'spec.json').write_text(json.dumps(spec, indent=2, sort_keys=True) + '\n',
                                    encoding='utf-8')
    (snap / 'protocol.json').write_text(json.dumps(protocol, indent=2, sort_keys=True) + '\n',
                                        encoding='utf-8')
    (snap / 'deployment.json').write_text(
        json.dumps(ri.deployment_content(deployment), indent=2, sort_keys=True) + '\n',
        encoding='utf-8')
    (out / 'run_identity.json').write_text(json.dumps(identity, indent=2, sort_keys=True) + '\n',
                                           encoding='utf-8')


def _rewrite_trace(raw_path: Path, out_path: Path, protocol: dict, deployment: dict,
                   identity: dict, task: str, seed: int) -> None:
    with np.load(raw_path, allow_pickle=False) as raw:
        arrays = {key: np.asarray(raw[key]) for key in trace_v2.REQUIRED_ARRAYS}
        metadata = {key: np.asarray(raw[key]) for key in trace_v2.REQUIRED_METADATA}
    metadata.update({
        'task_id': task,
        'deployment_id': DEPLOYMENT_ID,
        'episode_id': f'{DEPLOYMENT_ID}__{task}__s{int(seed)}',
        'protocol_sha256': protocol['protocol_sha256'],
        'deployment_sha256': ri.deployment_sha256(deployment),
        'code_sha256': identity['code_sha256'],
        'split': 'development',
        'reset_seed': int(seed),
    })
    trace_v2.write_trace_v2(out_path, arrays, metadata)


def _existing_completed(out: Path, identity: dict) -> set[str]:
    identity_path = out / 'run_identity.json'
    rows_path = out / 'episodes.jsonl'
    if identity_path.is_file():
        old = json.loads(identity_path.read_text(encoding='utf-8'))
        if old.get('identity_sha256') != identity['identity_sha256']:
            raise RuntimeError(
                'native queue identity changed; refusing to resume. '
                f"expected={old.get('identity_sha256')} actual={identity['identity_sha256']}")
    completed = set()
    if rows_path.is_file():
        for line in rows_path.read_text(encoding='utf-8').splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            uri = row.get('trace_v2_uri')
            if (row.get('execution_status') == 'completed' and uri
                    and Path(uri).is_file()):
                completed.add(row.get('key'))
    return completed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--tasks', default=','.join(native.TASKS))
    ap.add_argument('--seeds', default='8001,8002,8003')
    ap.add_argument('--horizon', type=float, default=20.0)
    args = ap.parse_args()
    tasks = [task.strip() for task in args.tasks.split(',') if task.strip()]
    seeds = [int(seed) for seed in args.seeds.split(',') if seed.strip()]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    protocol = _protocol(tasks, args.horizon)
    env, policy, torch, cm, actor_path = native._load_env()
    deployment = _deployment(actor_path, tasks)
    spec = {
        'schema': 'openmotion.native_six_queue_spec.v1',
        'status': 'development',
        'split': 'development',
        'backend': 'cassie',
        'protocol': str(out / 'snapshot' / 'protocol.json'),
        'bodies': [BODY],
        'tasks': tasks,
        'seeds': seeds,
        'horizon_s': args.horizon,
        'method': 'native_xhn_osu_ppo',
    }
    identity = ri.queue_identity(protocol, 'development',
                                 {BODY: deployment}, spec)
    completed = _existing_completed(out, identity)
    _write_snapshot(out, spec, protocol, deployment, identity)
    rows_path = out / 'episodes.jsonl'
    errors = 0
    skipped = 0
    episodes = []
    for task in tasks:
        for seed in seeds:
            key = ri.episode_key(identity, DEPLOYMENT_ID, task, seed)
            if key in completed:
                skipped += 1
                continue
            raw_dir = out / 'raw' / key
            raw_dir.mkdir(parents=True, exist_ok=True)
            row = {
                'schema': SCHEMA, 'key': key, 'split': 'development',
                'protocol_id': protocol['protocol_id'],
                'protocol_sha256': protocol['protocol_sha256'],
                'code_sha256': identity['code_sha256'],
                'deployment_sha256': ri.deployment_sha256(deployment),
                'deployment_id': DEPLOYMENT_ID, 'body_id': BODY,
                'algorithm_id': deployment['algorithm_id'], 'family': deployment['family'],
                'task_id': task, 'reset_seed': seed,
                'started_local': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            }
            try:
                episode = native.run_task(env, policy, torch, cm, task, args.horizon,
                                          seed, raw_dir)
                out_dir = out / 'episodes' / key
                out_dir.mkdir(parents=True, exist_ok=True)
                trace_path = out_dir / 'trace.v2.npz'
                _rewrite_trace(Path(episode['trace_v2_path']), trace_path, protocol,
                               deployment, identity, task, seed)
                check = trace_v2.validate_trace_v2(trace_path)
                if not check['ok']:
                    raise ValueError('trace-v2 validation failed: ' + ','.join(check['problems']))
                row.update({
                    'execution_status': 'completed',
                    'run_status': 'completed',
                    'contract_task_success': bool(episode['task_success']),
                    'contract_failure_gates': list(episode['failure_gates']),
                    'trace_v2_uri': str(trace_path),
                    'initial_state': {
                        'qpos_sha256': episode['initial_qpos_sha256'],
                        'qvel_sha256': episode['initial_qvel_sha256'],
                    },
                    'native_row': {
                        'forward_H': episode['forward_H'],
                        'max_tilt_rad': episode['max_tilt_rad'],
                        'max_lateral_H': episode['max_lateral_H'],
                        'survived_s': episode['survived_s'],
                        'task_success': episode['task_success'],
                        'failure_gates': episode['failure_gates'],
                        'command': episode['command'],
                        'push': episode['push'],
                    },
                })
                episodes.append(row)
            except Exception as exc:
                errors += 1
                row.update({'execution_status': 'infrastructure_error',
                            'error': f'{type(exc).__name__}: {exc}'})
                episodes.append(row)
            with rows_path.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(key, row['execution_status'], flush=True)
    all_rows = [json.loads(line) for line in rows_path.read_text(encoding='utf-8').splitlines()
                if line.strip()] if rows_path.is_file() else []
    completed_rows = [row for row in all_rows if row.get('execution_status') == 'completed']
    summary = {
        'schema': 'openmotion.native_six_queue.summary.v1',
        'protocol_id': protocol['protocol_id'],
        'protocol_sha256': protocol['protocol_sha256'],
        'run_identity_sha256': identity['identity_sha256'],
        'code_sha256': identity['code_sha256'],
        'deployment_sha256': ri.deployment_sha256(deployment),
        'body_id': BODY,
        'profile': 'native_closed_chain',
        'episodes': len(completed_rows),
        'successes': sum(1 for row in completed_rows if row.get('contract_task_success') is True),
        'errors': errors,
        'new_episodes': len(episodes) - errors,
        'skipped_completed': skipped,
        'by_task': {
            task: {
                'episodes': sum(1 for row in completed_rows if row['task_id'] == task),
                'successes': sum(1 for row in completed_rows
                               if row['task_id'] == task and row.get('contract_task_success') is True),
            }
            for task in tasks
        },
        'output': str(out),
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n',
                                      encoding='utf-8')
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if errors == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
