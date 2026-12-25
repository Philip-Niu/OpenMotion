"""Convert native-Cassie episodes into the common Figure-1 episode envelope.

The native controller keeps its own closed-chain simulator; this adapter records the common
protocol identity, task IDs, command verification and initial/terminal hashes. It does not
pretend the native backend is the generic RobotSession backend.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', required=True)
    ap.add_argument('--protocol', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='validation')
    args = ap.parse_args()
    protocol = json.loads(Path(args.protocol).read_text(encoding='utf-8'))
    native_descriptor = {
        'backend': 'native_cassie_xhn_osu',
        'height_m': 1.0,
        'control_dt_s': 0.03,
        'physics_dt_s': 0.0005,
        'horizon_s': 20.0,
        'command_formula': '0.12*sqrt(g*H)',
        'terrain_backend': 'native_cassie_bench_xml',
        'success_source': 'native_runner_local_gates',
    }
    native_protocol_sha = hashlib.sha256(
        json.dumps(native_descriptor, sort_keys=True).encode()).hexdigest()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for line in Path(args.episodes).read_text(encoding='utf-8').splitlines():
        native = json.loads(line)
        equivalence = {
            'common_protocol_id': protocol['protocol_id'],
            'common_protocol_sha256': protocol['protocol_sha256'],
            'native_protocol_sha256': native_protocol_sha,
            'common_protocol_equivalent': False,
            'status': 'refused: native backend has its own terrain, control clock, initial-state '
                      'generation and local task gates; no paired-state equivalence proof',
            'checks': {
                'same_terrain_geometry': False,
                'same_control_dt': False,
                'same_initial_state_pool': False,
                'same_contract_success_evaluator': False,
                'command_requested_applied_consumed_recorded': bool(
                    native.get('command', {}).get('consumed_verified')),
                'push_force_and_clear_timing_recorded': 'push' in native,
            },
        }
        episode = {
            'schema': 'openmotion.figure1_episode.native_cassie.v1',
            'protocol_id': 'cassie-native-v1',
            'protocol_sha256': native_protocol_sha,
            'common_protocol_ref': {'protocol_id': protocol['protocol_id'],
                                    'protocol_sha256': protocol['protocol_sha256']},
            'protocol_equivalence': equivalence,
            'split': args.split,
            'deployment': {'deployment_id': 'agility_cassie_native_v1',
                           'body_id': 'agility_cassie', 'method': 'native_cassie',
                           'algorithm_id': 'native_xhn_osu_ppo',
                           'family': 'reward_driven_rl',
                           'simulator_backend': native.get('simulator_backend')},
            'deployment_id': 'agility_cassie_native_v1',
            'body_id': 'agility_cassie', 'method_id': 'native_cassie',
            'algorithm_id': 'native_xhn_osu_ppo', 'family': 'reward_driven_rl',
            'task_id': native['task_id'], 'reset_seed': int(native['reset_seed']),
            'scenario_id': native['terrain'],
            'physical_elapsed_s': native['survived_s'],
            'control_dt_s': native['control_dt_s'], 'physics_dt_s': native['physics_dt_s'],
            'run_status': 'completed',
            # Native task success is not a common-contract success and must not be copied.
            'native_task_success': bool(native['task_success']),
            'contract_task_success': None,
            'contract_success_source': 'not_evaluated_common',
            'contract_failure_gates': list(native['failure_gates']),
            'command': {'consumed_verified': native['command']['consumed_verified'],
                        'trace_sha256': hashlib.sha256(
                            json.dumps(native['trace'], sort_keys=True).encode()).hexdigest()},
            'push': native.get('push'),
            'resource_binding': native['resource_binding'],
            'initial_state': {'qpos_sha256': native['initial_qpos_sha256'],
                              'qvel_sha256': native['initial_qvel_sha256'],
                              'observation_sha256': native.get('initial_observation_sha256')},
            'terminal_state': {'qpos_sha256': native['terminal_qpos_sha256'],
                               'qvel_sha256': native['terminal_qvel_sha256']},
            'simulator_backend': native.get('simulator_backend'),
            'native_row': {k: native.get(k) for k in ('forward_H', 'max_tilt_rad',
                                                      'max_lateral_H', 'mean_forward_speed_mps',
                                                      'command_mps', 'terrain_xml_sha256')},
        }
        rows.append({'schema': 'openmotion.figure1_batch_attempt.v1',
                     'execution_status': 'completed', 'key': f"cassie_{native['task_id']}_{native['reset_seed']}",
                     'split': args.split, 'protocol_sha256': native_protocol_sha,
                     'common_protocol_equivalent': False,
                     'deployment_id': 'agility_cassie_native_v1', 'body_id': 'agility_cassie',
                     'algorithm_id': 'native_xhn_osu_ppo', 'family': 'reward_driven_rl',
                     'task_id': native['task_id'], 'reset_seed': int(native['reset_seed']),
                     'episode': episode})
    (out / 'episodes.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n',
                                        encoding='utf-8')
    print('wrote', len(rows), 'episodes')


if __name__ == '__main__':
    main()
