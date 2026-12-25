"""Data-only validation of the P1 research-program catalog artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1]
CATALOG = SOURCE / 'openmotion' / 'catalog'


def load(name):
    return json.loads((CATALOG / name).read_text(encoding='utf-8'))


def test_reference_registry_unique_and_verified():
    data = load('references_verified_20261125.json')
    entries = data['entries']
    keys = [e['key'] for e in entries]
    assert len(keys) == len(set(keys)), 'duplicate reference keys'
    assert all(e.get('url') for e in entries)
    assert all(e.get('verification', {}).get('method') for e in entries)
    verified = [e for e in entries if e['verification']['status'] == 'verified']
    assert len(verified) >= 110, f'only {len(verified)} verified references'
    assert data['counts']['verified'] == len(verified)


def _known_ids():
    data = load('references_verified_20261125.json')
    ids = set()
    for e in data['entries']:
        if e.get('arxiv_id'):
            ids.add(e['arxiv_id'])
        if e.get('doi'):
            ids.add('doi:' + e['doi'].lower())
        url = e['url'].lower().rstrip('/')
        ids.add(url)
        if 'doi.org/' in url:
            ids.add('doi:' + url.split('doi.org/')[-1])
    return ids


def test_method_families_resolve_references_and_declare_evidence():
    data = load('method_families_v1.json')
    known = _known_ids()
    assert len(data['families']) == 12
    for family in data['families']:
        assert family['mechanism'] and family['role']
        assert family['evidence_level']
        assert family['reference_ids'], family['id']
        for ref in family['reference_ids']:
            assert ref.lower().rstrip('/') in known, f'{family["id"]}: unresolved reference {ref}'


def test_task_metrics_declare_units_and_denominators():
    data = load('task_metric_baselines_v1.json')
    assert len(data['task_families']) == 5
    frozen = [t for t in data['task_families'] if t['status'] == 'frozen']
    assert len(frozen) == 2
    for task in data['task_families']:
        for metric in task['metrics']:
            assert metric.get('name')
            assert metric.get('unit')
            assert metric.get('denominator'), (task['id'], metric['name'])
    rules = ' '.join(data['counting_rules']).lower()
    assert 'smoke' in rules and 'denominator' in rules


def test_coverage_audit_keeps_levels_separate():
    data = load('coverage_audit_20261125.json')
    assert (data['deployments']['benchmark_qualified_total'] ==
            data['targets']['benchmark_qualified_deployments'])
    assert data['deployments']['target_gap'] == 0
    assert data['bodies']['evaluated_under_frozen_native_protocol'] == 7
    smoke = ' '.join(d['status'] for d in data['deployments']['deployment_smoke_only'])
    assert 'api_smoke' in smoke and 'smoke' in smoke
    assert data['method_classes']['explicit_model_optimization']['status'] == 'not_executed'


def test_outline_has_target_figures_tables_and_words():
    data = json.loads((SOURCE.parent / 'Paper' / 'source' / 'OUTLINE.json').read_text(encoding='utf-8'))
    assert len(data['figures']) == 14
    assert len(data['tables']) == 12
    words = sum(s['words'] for s in data['sections'])
    assert words >= 8000, words
    claim_ids = {'C1', 'C2', 'C3', 'C4', 'C5', 'C6'}
    used = {c for s in data['sections'] for c in s['claims']}
    assert used == claim_ids

def test_controlled_studies_keep_frozen_counts_and_pending_status():
    data = load('controlled_studies_v1.json')
    by_id = {s['id']: s for s in data['studies']}
    native = by_id['native_benchmark_v1_heldout']
    assert native['n'] == 640 and native['valid'] == 640
    assert native['horizon'] == 532 and native['successes'] == 92
    command = by_id['command_response_v2_heldout']
    assert command['n'] == 120 and command['conditions'] == 2
    assert by_id['recipe_study_g1_v1']['status'] == 'prepared_not_trained'
    assert by_id['recipe_study_g1_v1']['n'] == 0
    assert data['p3_status']['training_seed_matrix'].startswith('not executed')
    assert 'reset-seed' in data['p3_status']['acceptance_gap']
