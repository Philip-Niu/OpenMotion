"""Synthetic structural fixtures and core/optional marker partitioning."""
import json
from pathlib import Path
import pytest

OPTIONAL_TEST_MODULES = frozenset({
    'test_bwc_public_adapter.py',
    'test_execution_review.py',
    'test_external_benchmarks.py',
    'test_method_discovery_integration.py',
    'test_mjlab_biped.py',
    'test_mjlab_course_terrain.py',
    'test_native_benchmark.py',
    'test_native_h1_queue.py',
    'test_native_mujoco_evidence.py',
    'test_native_six_queue.py',
    'test_native_terrain_evidence.py',
    'test_native_topology_evidence.py',
    'test_recipe_study.py',
    'test_research_catalog.py',
    'test_supermimic_diagnostic_cli.py',
    'test_supermimic_motion_conversion.py',
    'test_supermimic_source_snapshot.py',
    'test_terrain_bundle.py',
    'test_training_action_scale.py',
    'test_twist2_cpu.py',
})


def pytest_collection_modifyitems(items):
    """Automatically tag every test as either ``core`` or ``optional`` if unmarked."""
    for item in items:
        if item.get_closest_marker('core') or item.get_closest_marker('optional'):
            continue
        mod_name = Path(str(item.path)).name
        if mod_name in OPTIONAL_TEST_MODULES:
            item.add_marker(pytest.mark.optional)
        else:
            item.add_marker(pytest.mark.core)


@pytest.fixture
def synthetic_release_tree(tmp_path):
    """Small, internally consistent catalogs and non-benchmark evidence in tmpdir only."""
    records = [
        {'evidence_id': 'synthetic_curated', 'state': 'curated_only', 'robots': ['synthetic_body_a'],
         'methods': ['synthetic_method_a'], 'tasks': ['synthetic_task'], 'has_audit': True,
         'has_runs': True, 'has_traces': True},
        {'evidence_id': 'synthetic_pending', 'state': 'pending_verification', 'robots': ['synthetic_body_b'],
         'methods': ['synthetic_method_b'], 'tasks': ['synthetic_task'], 'has_audit': False,
         'has_runs': False, 'has_traces': False},
    ]
    data = {
        'openmotion/catalog/robots.json': [{'id': 'synthetic_body_a'}, {'id': 'synthetic_body_b'}],
        'openmotion/catalog/algorithms.json': {'algorithms': [{'id': 'synthetic_method_a'},
            {'id': 'synthetic_method_b'}, {'id': 'synthetic_catalog_only'}]},
        'openmotion/catalog/task_registry_v1.json': {'schema': 1, 'tasks': [{'task_id': 'synthetic_task'}]},
        'openmotion/catalog/motion_domains_v1.json': {'domains': [{'id': 'whole_body_contact',
            'status': 'planned', 'question': 'synthetic domain question', 'task_tracks': []}]},
        'openmotion/catalog/runtime_support.json': {'counts': {'registered_runtime_factories': 1}},
        'openmotion/catalog/program_contract_v1.json': {
            'coordinate_system': ['body', 'algorithm', 'task', 'information privilege', 'evidence'],
            'showcase_projection': {'id': 'biped_10x10', 'is_project_boundary': False},
            'current_snapshot': {'benchmark_claim': False}, 'surfaces': [], 'domains': [],
            'gate_status': {'synthetic_gate': 'planned'}},
        'openmotion/catalog/program_inventory_20261003.json': {'counts': {'robot_profiles': 2,
            'algorithm_records': 3, 'task_specifications': 1, 'motion_domains': 1}},
        'evidence/index_v05.json': {'index_id': 'synthetic_only', 'summary': {'manifest_count': 2}, 'records': records},
        'evidence/clean_install_smoke_v04.json': {'status': 'synthetic_not_executed'},
        'evidence/platform_surface_audit.json': {'status': 'synthetic_only', 'benchmark_claim': False},
    }
    for name, value in data.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf8')
    # Exercise the actual projection code rather than inventing a precomputed graph.
    from tools.build_coverage_graph import build_graph
    (tmp_path / 'evidence/coverage_graph_v1.json').write_text(json.dumps(build_graph(tmp_path)), encoding='utf8')
    return tmp_path


@pytest.fixture
def synthetic_planned_pair():
    """Synthetic identities bind genuine installed protocol and planned-seed digests."""
    from openmotion.bench.protocol_registry import protocol_digest
    from openmotion.bench.seed_policy import seed_policy_digest
    base = {
        'schema_version': 1, 'cohort_id': 'synthetic_planned_a', 'body_id': 'synthetic_body_a',
        'body_profile': 'synthetic_profile_a', 'controller_key': 'synthetic_controller_a',
        'controller_revision': 'fixture_v1', 'task_id': 'hard_course_ladder', 'task_version': 'v1',
        'horizon_s': 3, 'levels': ['L01', 'L02'], 'seeds': [1, 2], 'status': 'planned',
        'evidence_state': 'pending_verification', 'seed_policy_id': 'stochastic_reset_v1',
        'seed_policy_sha256': seed_policy_digest('stochastic_reset_v1'), 'privilege_profile': 'synthetic_same',
        'evidence': {'protocol_sha256': protocol_digest('hard_course_ladder'),
                     'source_snapshot_sha256': '0' * 64, 'task_geometry_sha256': '0' * 64},
        'results': None,
    }
    other = dict(base, cohort_id='synthetic_planned_b', body_id='synthetic_body_b',
                 body_profile='synthetic_profile_b', controller_key='synthetic_controller_b')
    return base, other
