"""Canonical algorithm identities for Figure-1 deployments.

The mapping is deliberately conservative: a method name is not a claim that a real optimizer
was executed. `mpc` and `cmaes` here are algebraic DCM-derived controllers and remain in the
template-feedback family until a real solver/search implementation is wired and evidenced.
"""
from __future__ import annotations

ALGORITHM_IDENTITY = {
    'playground': {'algorithm_id': 'playground_ppo_onnx', 'family': 'reward_driven_rl',
                   'implementation': 'playground_ppo_onnx'},
    'agile': {'algorithm_id': 'agile_wbc_onnx', 'family': 'reward_driven_rl',
              'implementation': 'agile_wbc_onnx'},
    'native_cassie': {'algorithm_id': 'native_xhn_osu_ppo', 'family': 'reward_driven_rl',
                      'implementation': 'native_xhn_osu_ppo'},
    'dcm': {'algorithm_id': 'dcm', 'family': 'template_feedback',
            'implementation': 'dcm'},
    'raibert': {'algorithm_id': 'raibert', 'family': 'template_feedback',
                'implementation': 'raibert'},
    'cpg': {'algorithm_id': 'cpg', 'family': 'template_feedback',
            'implementation': 'cpg'},
    # These names are retained for historical runs only; actual code is DCM-derived.
    'cmaes': {'algorithm_id': 'cmaes_dcm_params', 'family': 'template_feedback',
              'implementation': 'cmaes_dcm_params'},
    'mpc': {'algorithm_id': 'mpc_dcm_algebraic', 'family': 'template_feedback',
            'implementation': 'mpc_dcm_algebraic'},
    'kinematic_qp': {'algorithm_id': 'kinematic_qp', 'family': 'template_feedback',
                     'implementation': 'kinematic_qp'},
    'shooting_mpc': {'algorithm_id': 'shooting_mpc_cpg', 'family': 'template_feedback',
                     'implementation': 'shooting_mpc_cpg'},
}


def identity(method: str) -> dict:
    return ALGORITHM_IDENTITY.get(method, {'algorithm_id': method,
                                            'family': 'template_feedback',
                                            'implementation': method})
