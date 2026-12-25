"""Small production-API Figure-1 batch runner (development or validation).

Writes one JSONL row per episode using figure1_runner.run_episode, with atomic append and
attempt records. This is the scheduler foundation; it is not a substitute for the frozen
final protocol.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _resolved_config_sha256(config: dict) -> str:
    from openmotion.bench.run_identity import canonical_sha256
    return canonical_sha256(config)


def _classical_config_sha256(method: str, ident: dict) -> str:
    """Hash the declared implementation and the actual policy code tree, not a name."""
    from openmotion.bench.run_identity import code_tree_sha256
    return _resolved_config_sha256({
        'method': method,
        'implementation': ident.get('implementation'),
        'policy_code_sha256': code_tree_sha256(),
    })


def _playground_config_sha256(ctrl) -> str:
    spec = ctrl.spec
    return _resolved_config_sha256({
        'robot_key': ctrl.robot_key,
        'implementation': 'mujoco_playground_onnxruntime',
        'control_hz': ctrl.control_hz,
        'keyframe': spec.keyframe,
        'reset_keyframe': spec.reset_keyframe or spec.keyframe,
        'action_scale': spec.action_scale,
        'observation_width': spec.obs_width,
        'actions': spec.actions,
        'phase': spec.phase,
        'zero_first_two': spec.zero_first_two,
        'native_sim_dt_s': spec.native_sim_dt,
        'action_scale_override': ctrl.provenance.get('action_scale_override'),
    })


def make_protocol(tasks, split, duration=20.0, command_lag=4, heading_gain=0.0):
    from openmotion.bench import champion_contract_v2 as c
    gates = {'max_tilt_rad': 0.8, 'max_lateral_H': 1.0, 'flat_min_speed_fraction': 0.5,
             'flat_relative_rmse': 0.35, 'flat_rmse_normalized': 0.042,
             'stop_speed_fraction': 0.15, 'restart_forward_H': 1.5,
             'stop_go_final_speed_fraction': 0.5, 'push_max_tilt_rad': 0.8,
             'push_lateral_H': 1.0, 'push_final_speed_fraction': 0.5}
    doc = {'protocol_id': f'figure1-{split}-batch', 'status': 'frozen',
           'frozen_utc': '2026-11-27T00:00:00Z',
           'tasks': {task: {'gates': dict(gates), 'duration_s': duration, 'goal_H': 2.0,
                            'command_max_lag_steps': command_lag,
                            'heading_gain': float(heading_gain)} for task in tasks},
           'require_resource_binding': True}
    doc['protocol_sha256'] = c.canonical_protocol_digest(doc)
    return doc


def classical_deployment(body, method):
    from hashlib import sha256
    from openmotion.runtime import resolve_model
    from openmotion.model_assets import capture_xml_model
    from openmotion.bench import champion_benchmark as cb
    from openmotion.bench.algorithm_identity import identity
    ident = identity(method)
    if body == 'agility_cassie':
        from openmotion.policies.native_cassie import NativeCassieController
        path = NativeCassieController(root=ROOT).model_path
    else:
        path = resolve_model(body)
    capture = capture_xml_model(path, key_prefix='model')
    resources = []
    for item in capture['resources']:
        p = item.get('original_path') or item.get('path')
        resources.append({'key': item.get('key') or item.get('role'),
                          'role': item.get('role') or item.get('key'),
                          'path': p, 'sha256': item['sha256'], 'size': int(item['size'])})
    return {'deployment_id': f'{body}_{method}_v1', 'body_id': body, 'method': method,
            'algorithm_id': ident['algorithm_id'], 'family': ident['family'],
            'implementation': ident['implementation'],
            'controller_implementation': method, 'policy_not_applicable': True,
            'checkpoint_sha256': 'not_applicable',
            'config_sha256': _classical_config_sha256(method, ident),
            'model_sha256': sha256(capture['xml'].encode('utf-8')).hexdigest(),
            'resources': resources}


def agile_deployment(body):
    from hashlib import sha256
    from openmotion.model_assets import capture_xml_model
    from openmotion.policies.agile import AgileController
    if body != 'unitree_g1':
        raise ValueError('AGILE is only defined for unitree_g1')
    ctrl = AgileController()
    capture = capture_xml_model(ctrl.model_path(), key_prefix='agile:model')
    bundle = ctrl._bundle_dir()
    resources = []
    for item in capture['resources']:
        path = item.get('original_path') or item.get('path')
        resources.append({'key': item.get('key') or item.get('role'),
                          'role': item.get('role') or item.get('key'),
                          'path': path, 'sha256': item['sha256'], 'size': int(item['size'])})
    def rec(key, role, path):
        data = Path(path).read_bytes()
        return {'key': key, 'role': role, 'path': str(Path(path)),
                'sha256': sha256(data).hexdigest(), 'size': len(data)}
    resources.append(rec('agile:weights', 'policy_weights', ctrl.onnx_path()))
    resources.append(rec('agile:metadata', 'policy_metadata', bundle / f'{ctrl.BUNDLE}.yaml'))
    resources.append(rec('agile:state', 'policy_state', bundle / f'{ctrl.BUNDLE}_initial_values.safetensors'))
    return {'deployment_id': f'{body}_agile_v1', 'body_id': body, 'method': 'agile',
            'algorithm_id': 'agile_wbc_onnx', 'family': 'reward_driven_rl',
            'checkpoint_sha256': resources[-3]['sha256'],
            'config_sha256': resources[-2]['sha256'],
            'model_sha256': sha256(capture['xml'].encode('utf-8')).hexdigest(),
            'resources': resources}


def playground_deployment(body):
    from openmotion.bench.run_identity import file_sha256
    from openmotion.policies.playground import PlaygroundController
    ctrl = PlaygroundController(body)
    resources = [{'key': rec['key'], 'role': rec['key'], 'path': rec['original_path'],
                  'sha256': rec['sha256'], 'size': int(rec['size'])}
                 for rec in ctrl.provenance.get('deployment_resources', [])]
    resources.append({'role': 'policy_weights', 'path': ctrl.provenance['checkpoint_path'],
                      'sha256': ctrl.provenance['checkpoint_sha256'],
                      'size': Path(ctrl.provenance['checkpoint_path']).stat().st_size})
    return {'deployment_id': f'{body}_playground', 'body_id': body, 'method': 'playground',
            'algorithm_id': 'playground_ppo_onnx', 'family': 'reward_driven_rl',
            'checkpoint_sha256': ctrl.provenance['checkpoint_sha256'],
            'config_sha256': _playground_config_sha256(ctrl),
            'model_sha256': ctrl.provenance['deployment_xml_sha256'],
            'adapter_sha256': file_sha256(Path(__file__).resolve()),
            'resources': resources}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bodies', nargs='+', required=True)
    ap.add_argument('--tasks', nargs='+', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, required=True)
    ap.add_argument('--split', default='development')
    ap.add_argument('--out', required=True)
    ap.add_argument('--protocol-json')
    ap.add_argument('--deployment-json')
    ap.add_argument('--method', choices=['playground', 'agile', 'cpg', 'raibert', 'dcm', 'cmaes', 'mpc', 'kinematic_qp', 'shooting_mpc'], default='playground')
    ap.add_argument('--command-lag', type=int, default=4)
    ap.add_argument('--heading-gain', type=float, default=0.0,
                    help='common task-level yaw stabilizer gain; 0 disables')
    ap.add_argument('--playground-action-scale', type=float)
    args = ap.parse_args()
    if args.playground_action_scale is not None:
        import os
        os.environ['OPENMOTION_PLAYGROUND_ACTION_SCALE'] = str(args.playground_action_scale)
    from openmotion.bench import figure1_runner as runner
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    episodes = out / 'episodes.jsonl'
    if args.protocol_json:
        protocol = json.loads(Path(args.protocol_json).read_text(encoding='utf-8'))
    else:
        protocol = make_protocol(args.tasks, args.split, command_lag=args.command_lag,
                                 heading_gain=args.heading_gain)
    if args.deployment_json:
        deployments = json.loads(Path(args.deployment_json).read_text(encoding='utf-8'))
        if isinstance(deployments, dict):
            deployments = deployments.get('deployments', [deployments])
    else:
        deployments = None
    for body in args.bodies:
        dep = (deployments[0] if deployments else (agile_deployment(body) if args.method == 'agile' else (classical_deployment(body, args.method) if args.method in ('cpg','raibert','dcm','cmaes','mpc','kinematic_qp','shooting_mpc') else playground_deployment(body))))
        runner.validate_protocol(protocol)
        runner.validate_deployment(dep)
        for task in args.tasks:
            for seed in args.seeds:
                key = f'{dep["deployment_id"]}__{task}__s{seed}'
                row = {'schema': 'openmotion.figure1_batch_attempt.v1', 'key': key,
                       'split': args.split, 'protocol_id': protocol['protocol_id'],
                       'protocol_sha256': protocol['protocol_sha256'],
                       'deployment_id': dep['deployment_id'], 'body_id': body,
                       'algorithm_id': dep['algorithm_id'], 'family': dep['family'],
                       'task_id': task, 'reset_seed': int(seed),
                       'started_local': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
                try:
                    episode = runner.run_episode(protocol, dep, task, seed, args.split,
                                                 out / 'episodes' / key)
                    # The selection/aggregation layer consumes flat validation rows.
                    # Keep the full episode for provenance, but expose its fields at the
                    # top level so contract_task_success cannot be disconnected again.
                    row.update(episode)
                    row.update({'execution_status': 'completed', 'episode': episode})
                except Exception as exc:
                    row.update({'execution_status': 'infrastructure_error',
                                'error': f'{type(exc).__name__}: {exc}',
                                'traceback': traceback.format_exc()[-2000:]})
                with episodes.open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                print(key, row['execution_status'])
    print('wrote', episodes)


if __name__ == '__main__':
    main()
