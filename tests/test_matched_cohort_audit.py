import json
import importlib.util
from pathlib import Path


def _load():
    path = Path(__file__).parents[1] / "tools" / "audit_matched_cohort.py"
    spec = importlib.util.spec_from_file_location("openmotion_matched_audit", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_synthetic_pair_exposes_privilege_mismatch_and_level_intersection(synthetic_planned_pair):
    left, right = synthetic_planned_pair
    left['levels'] = ['L01', 'L02', 'L03']
    right['levels'] = ['L01', 'L02']
    right['privilege_profile'] = 'synthetic_extra_simulator_state'
    report = _load().audit(left, right)
    assert report['status'] == 'failed'
    assert report['matched_claim'] is False
    assert report['shared_levels'] == ['L01', 'L02']
    assert any('intersection' in warning for warning in report['warnings'])
    assert any('information privilege differs' in error for error in report['errors'])


def test_matched_audit_allows_body_specific_controller_fields():
    base = {
        "cohort_id": "a", "task_id": "hard_course_ladder", "task_version": "v1",
        "horizon_s": 30, "levels": ["L01"], "seeds": [1, 2, 3, 4, 5],
        "seed_policy_id": "stochastic_reset_v1", "seed_policy_sha256": "x",
        "privilege_profile": "same", "status": "planned", "results": None,
        "evidence": {"protocol_sha256": "p"}, "body_id": "a", "body_profile": "a",
        "controller_key": "a", "controller_revision": "a",
    }
    other = dict(base, cohort_id="b", body_id="b", body_profile="b",
                 controller_key="b", controller_revision="b")
    report = _load().audit(base, other)
    assert report["status"] == "passed"


def test_matched_manifest_reader_does_not_synthesize_missing_records(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        _load()._read(tmp_path / 'unavailable_historical_manifest.json')
