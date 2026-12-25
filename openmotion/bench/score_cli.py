"""Public command-line scoring of native recorded trajectories."""
from __future__ import annotations

import math
from pathlib import Path

from openmotion.bench.champion_contract_v2 import scoring_contract
from openmotion.bench.trace_evaluator_v2 import evaluate_common_task_v3


def score_trace(path, task, height, *, command_mps=None, require_success=False):
    """Score an existing trace without changing it or running its controller.

    Native physics is replayed by the evaluator. Exit status 0 means a qualified
    measurement (success or failure); 1 means invalid/unqualified evidence, or
    task failure when require_success is requested. CLI input/IO errors use 2.
    """
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError('trace must be a file')
    # Distinguish unreadable input from an evidence refusal inside the evaluator.
    with path.open('rb') as stream:
        stream.read(1)
    height = float(height)
    if not math.isfinite(height) or height <= 0:
        raise ValueError('--height must be finite and positive')
    if command_mps is None:
        norm = scoring_contract()['normalization']
        command_mps = norm['speed_scale'] * math.sqrt(norm['gravity_m_s2'] * height)
    else:
        command_mps = float(command_mps)
        if not math.isfinite(command_mps) or command_mps <= 0:
            raise ValueError('--command-mps must be finite and positive')
    report = evaluate_common_task_v3(path, task, command_mps, height)
    qualified = (report.get('ok') is True and
                 report.get('task_evidence', {}).get('verified') is True and
                 isinstance(report.get('task_success'), bool))
    status = 0 if qualified and (not require_success or report['task_success']) else 1
    return report, status
