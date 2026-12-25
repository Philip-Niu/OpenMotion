"""Unit fixtures below are synthetic structural data, never release evidence."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace


def _load():
    path = Path(__file__).parents[1] / 'tools/audit_platform_surface.py'
    spec = importlib.util.spec_from_file_location('openmotion_platform_audit', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture(root, monkeypatch):
    # The cohort validator has its own tests; isolate this tool's structural gates.
    monkeypatch.setitem(sys.modules, 'openmotion.bench.cohort_contract',
                        SimpleNamespace(audit_cohort_manifest=lambda value: {'status': 'passed'}))
    snapshot = {'robot_profiles': 1, 'algorithm_records': 1, 'task_specifications': 1,
                'motion_domains': 1, 'seed_policies': 2, 'evidence_cohorts': 1,
                'benchmark_eligible_cohorts': 0, 'benchmark_claim': False}
    data = {
        'openmotion/catalog/robots.json': [{'id': 'synthetic_body'}],
        'openmotion/catalog/algorithms.json': {'algorithms': [{'id': 'synthetic_method'}]},
        'openmotion/catalog/task_registry_v1.json': {'tasks': [{'id': 'synthetic_task'}]},
        'openmotion/catalog/motion_domains_v1.json': {'schema': 'openmotion.motion_domains.v1', 'domains': [{'id': 'synthetic_domain'}]},
        'openmotion/catalog/seed_policy_v1.json': {'schema': 'openmotion.seed_policy.v1', 'policies': [
            {'id': 'deterministic_reset_v1', 'status': 'frozen'}, {'id': 'stochastic_reset_v1', 'status': 'planned'}]},
        'evidence/index_v05.json': {'summary': {'manifest_count': 1}},
        'evidence/coverage_graph_v1.json': {'summary': {'evidence_cohorts': 1, 'catalog_bodies': 1,
            'catalog_algorithms': 1, 'catalog_tasks': 1, 'benchmark_eligible_cohorts': 0}},
        'openmotion/catalog/program_inventory_20261003.json': {'next_platform_gates': ['synthetic gate']},
        'openmotion/catalog/program_contract_v1.json': {'schema': 'openmotion.program_contract.v1',
            'showcase_projection': {'is_project_boundary': False}, 'current_snapshot': snapshot,
            'surfaces': [{'id': name} for name in ['catalog', 'runtime', 'protocol', 'evidence', 'coverage', 'release']]},
        'evidence/clean_install_smoke_v04.json': {'schema': 'openmotion.clean_install_smoke.v1', 'status': 'passed'},
        'evidence/preregistration/synthetic_stochastic_v05.json': {'id': 'synthetic_only', 'results': None},
    }
    for name, value in data.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf8')


def test_synthetic_surface_is_structurally_synchronised(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    report = _load().audit(tmp_path)
    assert report['status'] == 'passed'
    assert report['benchmark_claim'] is False
    assert report['counts'] == {'bodies': 1, 'algorithms': 1, 'tasks': 1, 'domains': 1,
                               'seed_policies': 2, 'evidence_cohorts': 1, 'current_preregistrations': 1}
    assert report['clean_install_smoke']['status'] == 'passed'
    assert all(v == 'available' for v in report['input_status'].values())


def test_missing_historical_evidence_is_unavailable_not_a_pass(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    (tmp_path / 'evidence/index_v05.json').unlink()
    (tmp_path / 'evidence/clean_install_smoke_v04.json').unlink()
    report = _load().audit(tmp_path)
    assert report['status'] == 'unavailable'
    assert report['input_status']['evidence/index_v05.json'] == 'missing'
    assert report['clean_install_smoke']['status'] == 'missing'
    assert report['benchmark_claim'] is False
    assert any('required audit input missing' in e for e in report['errors'])


def test_count_disagreement_fails_even_with_all_inputs_available(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    path = tmp_path / 'evidence/coverage_graph_v1.json'
    value = json.loads(path.read_text())
    value['summary']['catalog_bodies'] = 2
    path.write_text(json.dumps(value), encoding='utf8')
    report = _load().audit(tmp_path)
    assert report['status'] == 'failed'
    assert 'coverage graph body count disagrees with catalog' in report['errors']


def test_unreadable_json_evidence_is_unavailable_not_missing(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    (tmp_path / 'evidence/clean_install_smoke_v04.json').write_text('{invalid', encoding='utf8')
    report = _load().audit(tmp_path)
    assert report['status'] == 'unavailable'
    assert report['clean_install_smoke']['status'] == 'unavailable'
    assert report['input_status']['evidence/clean_install_smoke_v04.json'] == 'unavailable'
