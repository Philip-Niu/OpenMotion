"""Identity-bound queue for the Unitree H1 native 10-actuator profile.

The upstream H1 velocity policy and native MJCF scene are preserved. The adapter
writes trace-v2 with protocol/deployment/code/split/seed identity and never
presents this 10-actuator profile as the common 19-actuator model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from openmotion.bench import champion_contract_v2 as cc
from openmotion.bench import run_identity as ri
from openmotion.bench import trace_v2
from tools import run_unitree_h1_six_tasks as native

BODY = 'unitree_h1'
DEPLOYMENT_ID = 'unitree_h1_native_v1'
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
        'protocol_id': 'native-h1-six-task-v1',
        'status': 'frozen',
        'frozen_utc': '2026-11-30T00:00:00Z',
        'native_backend': 'h1',
        'tasks': {
            task: {'gates': dict(gates), 'duration_s': float(horizon),
                   'goal_H': float(native.TASKS[task]['goal_H']),
                   'terrain': native.TASKS[task]['terrain']}
            for task in tasks
        },
    }
    doc['protocol_sha256'] = cc.canonical_protocol_digest(doc)
    return doc


def _deployment(tasks) -> dict:
    cfg = yaml.safe_load(native.CONFIG.read_text(encoding='utf-8'))
    policy_path = Path(str(cfg['policy_path']).replace('{LEGGED_GYM_ROOT_DIR}',
                                                       str(native.GYM)))
    resources = []
    xml_hashes = {}
    for task in tasks:
        terrain = native.TASKS[task]['terrain']
        xml = native.GYM / 'resources/robots/h1' / f'scene_bench_{terrain}.xml'
        digest = _sha(xml)
        xml_hashes[terrain] = digest
        resources.append({'key': f'h1:model:{terrain}', 'role': 'model_xml',
                          'path': str(xml), 'sha256': digest, 'size': xml.stat().st_size})
    policy_sha = _sha(policy_path)
    resources.append({'key': 'h1:actor', 'role': 'policy_weights',
                      'path': str(policy_path), 'sha256': policy_sha,
                      'size': policy_path.stat().st_size})
    config = {
        'backend': 'unitree_rl_gym_h1_ppo',
        'adapter_sha256': _sha(Path(__file__).resolve()),
        'simulation_dt': cfg['simulation_dt'],
        'control_decimation': cfg['control_decimation'],
        'num_obs': cfg['num_obs'],
        'num_actions': cfg['num_actions'],
        'action_scale': cfg['action_scale'],
        'cmd_scale': cfg['cmd_scale'],
        'default_angles': cfg['default_angles'],
        'kps': cfg['kps'],
        'kds': cfg['kds'],
        'command_mps': native.COMMAND,
        'horizon_s': 20.0,
    }
    return {
        'deployment_id': DEPLOYMENT_ID,
        'body_id': BODY,
        'method': 'unitree_rl_gym_h1_ppo',
        'algorithm_id': 'unitree_rl_gym_h1_ppo',
        'family': 'reward_driven_rl',
        'backend': 'native_h1',
        'controller_implementation': 'unitree_rl_gym_h1_ppo',
        'policy_not_applicable': False,
        'checkpoint_sha256': policy_sha,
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


def _existing_completed(out: Path, identity: dict) -> set[str]:
    identity_path = out / 'run_identity.json'
    rows_path = out / 'episodes.jsonl'
    if identity_path.is_file():
        old = json.loads(identity_path.read_text(encoding='utf-8'))
        if old.get('identity_sha256') != identity['identity_sha256']:
            raise RuntimeError(
                'native H1 queue identity changed; refusing to resume. '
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


def _write_trace(path: Path, episode: dict, protocol: dict, deployment: dict,
                 identity: dict, task: str, seed: int, cfg: dict) -> None:
    arrays = episode['v2_arrays']
    physics_dt = float(cfg['simulation_dt'])
    control_dt = physics_dt * int(cfg['control_decimation'])
    metadata = {
        'task_id': task,
        'deployment_id': DEPLOYMENT_ID,
        'episode_id': f'{DEPLOYMENT_ID}__{task}__s{int(seed)}',
        'control_dt_s': control_dt,
        'physics_dt_s': physics_dt,
        'horizon_s': float(episode['horizon_s']),
        'initial_qpos_sha256': episode['initial_qpos_sha256'],
        'initial_qvel_sha256': episode['initial_qvel_sha256'],
        'protocol_sha256': protocol['protocol_sha256'],
        'deployment_sha256': ri.deployment_sha256(deployment),
        'code_sha256': identity['code_sha256'],
        'split': 'development',
        'reset_seed': int(seed),
    }
    trace_v2.write_trace_v2(path, arrays, metadata)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--tasks', default=','.join(native.TASKS))
    ap.add_argument('--seed', type=int, default=8001)
    ap.add_argument('--horizon', type=float, default=20.0)
    args = ap.parse_args()
    tasks = [task.strip() for task in args.tasks.split(',') if task.strip()]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    protocol = _protocol(tasks, args.horizon)
    deployment = _deployment(tasks)
    cfg = yaml.safe_load(native.CONFIG.read_text(encoding='utf-8'))
    spec = {
        'schema': 'openmotion.native_six_queue_spec.v1',
        'status': 'development',
        'split': 'development',
        'backend': 'h1',
        'protocol': str(out / 'snapshot' / 'protocol.json'),
        'bodies': [BODY],
        'tasks': tasks,
        'seeds': [args.seed],
        'horizon_s': args.horizon,
        'method': 'unitree_rl_gym_h1_ppo',
    }
    identity = ri.queue_identity(protocol, 'development', {BODY: deployment}, spec)
    completed = _existing_completed(out, identity)
    _write_snapshot(out, spec, protocol, deployment, identity)
    rows_path = out / 'episodes.jsonl'
    errors = 0
    skipped = 0
    new_episodes = 0
    for task in tasks:
        key = ri.episode_key(identity, DEPLOYMENT_ID, task, args.seed)
        if key in completed:
            skipped += 1
            continue
        row = {
            'schema': SCHEMA, 'key': key, 'split': 'development',
            'protocol_id': protocol['protocol_id'],
            'protocol_sha256': protocol['protocol_sha256'],
            'code_sha256': identity['code_sha256'],
            'deployment_sha256': ri.deployment_sha256(deployment),
            'deployment_id': DEPLOYMENT_ID, 'body_id': BODY,
            'algorithm_id': deployment['algorithm_id'], 'family': deployment['family'],
            'task_id': task, 'reset_seed': args.seed,
            'started_local': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        }
        try:
            episode = native.run_task(task, args.horizon, include_v2=True)
            out_dir = out / 'episodes' / key
            out_dir.mkdir(parents=True, exist_ok=True)
            trace_path = out_dir / 'trace.v2.npz'
            _write_trace(trace_path, episode, protocol, deployment, identity, task,
                         args.seed, cfg)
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
                'native_row': {k: episode.get(k) for k in (
                    'forward_H', 'max_tilt_rad', 'max_lateral_H', 'exposure_s',
                    'task_success', 'failure_gates', 'command_mps')},
            })
            new_episodes += 1
        except Exception as exc:
            errors += 1
            row.update({'execution_status': 'infrastructure_error',
                        'error': f'{type(exc).__name__}: {exc}'})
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
        'profile': 'native_10_actuator',
        'episodes': len(completed_rows),
        'successes': sum(1 for row in completed_rows
                         if row.get('contract_task_success') is True),
        'errors': errors,
        'new_episodes': new_episodes,
        'skipped_completed': skipped,
        'by_task': {
            task: {
                'episodes': sum(1 for row in completed_rows if row['task_id'] == task),
                'successes': sum(1 for row in completed_rows
                               if row['task_id'] == task
                               and row.get('contract_task_success') is True),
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
