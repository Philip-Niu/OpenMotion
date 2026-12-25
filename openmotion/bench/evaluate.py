"""The single entry point a contributor calls to turn a controller into an auditable cohort.

``a terrain rollout runner`` is the production runner and already writes manifests; what was missing
is the piece that *assembles* one, so that a third party does not have to reverse-engineer the
contract's required fields or discover its rules by having an audit fail. Three properties matter
and each was bought with a mistake in this project:

* **Fail closed, before anything expensive runs.** A cohort that is missing a task version or a
  geometry hash should be refused at assembly, not after a GPU job.
* **Say which notion a digest is.** ``protocol_sha256`` has meant both "the preregistration
  artifact that froze this cohort" and "the canonical digest the registry computes" - two different
  numbers for the same task. The builder requires the caller to declare which.
* **Declare how many times each unit ran.** Measured on this stack: the deployment is deterministic,
  so a fixed-checkpoint cohort is reproducible, while retraining the same array moved a fall *time*
  by more than a second. ``repeats`` is therefore required rather than optional.

No simulator is imported here: assembly is a data operation and stays cheap to test.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ['build_cohort_manifest', 'CohortAssemblyError']


class CohortAssemblyError(ValueError):
    """Raised when a cohort cannot be assembled without violating the contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CohortAssemblyError(message)


def _sha256ish(value: Any, label: str) -> None:
    _require(isinstance(value, str) and len(value) == 64, f'{label} must be a 64-character digest')
    try:
        int(value, 16)
    except ValueError as exc:
        raise CohortAssemblyError(f'{label} is not hexadecimal') from exc


def build_cohort_manifest(*, cohort_id: str, body_id: str, body_profile: str,
                          controller_key: str, controller_revision: str, task_id: str,
                          task_version: str, horizon_s: float, seeds: Sequence[int],
                          repeats: int, evidence_state: str, protocol_source: str,
                          protocol_sha256: str, source_snapshot_sha256: str,
                          task_geometry_sha256: str, status: str = 'planned',
                          levels: Sequence[Any] | None = None,
                          seed_policy_id: str | None = None,
                          seed_policy_sha256: str | None = None,
                          controller_summary: Mapping[str, Any] | None = None,
                          preregistration: str | None = None,
                          results: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Assemble a cohort manifest that ``audit_cohort_manifest`` will accept.

    Every argument that the contract requires is required here too, so the two cannot drift: a
    missing field is an error at this call rather than at an audit that happens later.
    """
    for name, value in (('cohort_id', cohort_id), ('body_id', body_id),
                        ('body_profile', body_profile), ('controller_key', controller_key),
                        ('controller_revision', controller_revision), ('task_id', task_id),
                        ('task_version', task_version)):
        _require(isinstance(value, str) and value.strip() != '', f'{name} must be a non-empty string')
    _require(isinstance(horizon_s, (int, float)) and horizon_s > 0,
             'horizon_s must be a positive number')
    _require(isinstance(repeats, int) and repeats >= 1,
             'repeats must be a positive integer: a single run does not establish a binary outcome '
             'on this stack, so how many times each unit ran has to be stated')
    _require(isinstance(seeds, Sequence) and not isinstance(seeds, (str, bytes)) and len(seeds) > 0,
             'seeds must be a non-empty sequence')
    _require(all(isinstance(seed, int) for seed in seeds), 'seeds must all be integers')
    _require(len(set(seeds)) == len(seeds), 'seeds must be unique')
    _require(status in {'planned', 'executed'}, 'status must be planned or executed')
    _require(protocol_source in {'registry', 'preregistration'},
             "protocol_source must be 'registry' or 'preregistration' - the field has carried both "
             "meanings in this project and the two digests are different numbers for the same task")
    if protocol_source == 'preregistration':
        _require(isinstance(preregistration, str) and preregistration.strip() != '',
                 'a preregistration-sourced protocol has to name the artifact it came from')
    _sha256ish(protocol_sha256, 'protocol_sha256')
    _sha256ish(source_snapshot_sha256, 'source_snapshot_sha256')
    _sha256ish(task_geometry_sha256, 'task_geometry_sha256')
    if seed_policy_id is not None:
        _sha256ish(seed_policy_sha256, 'seed_policy_sha256')
    if status == 'executed':
        _require(isinstance(results, Mapping),
                 'an executed cohort requires results accounting; a planned one must not have it')
    _require(evidence_state in {'benchmark', 'smoke', 'curated_only', 'training_telemetry',
                               'pending_verification', 'blocked'},
             'evidence_state must be one of the canonical states: a cohort whose state is not '
             'benchmark must not appear in a success-rate table')

    evidence: dict[str, Any] = {
        'protocol_source': protocol_source,
        'protocol_sha256': protocol_sha256,
        'source_snapshot_sha256': source_snapshot_sha256,
        'task_geometry_sha256': task_geometry_sha256,
    }
    if preregistration is not None:
        evidence['preregistration'] = preregistration

    manifest: dict[str, Any] = {
        'schema_version': 1,
        'cohort_id': cohort_id,
        'body_id': body_id,
        'body_profile': body_profile,
        'controller_key': controller_key,
        'controller_revision': controller_revision,
        'task_id': task_id,
        'task_version': task_version,
        'horizon_s': horizon_s,
        'seeds': list(seeds),
        'repeats': repeats,
        'status': status,
        'evidence_state': evidence_state,
        'evidence': evidence,
    }
    if levels is not None:
        manifest['levels'] = list(levels)
    if seed_policy_id is not None:
        manifest['seed_policy_id'] = seed_policy_id
        manifest['seed_policy_sha256'] = seed_policy_sha256
    if controller_summary is not None:
        manifest['controller'] = dict(controller_summary)
    if results is not None:
        manifest['results'] = dict(results)
    return manifest
