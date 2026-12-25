"""Development S2 protocol checks (not a frozen protocol, not a benchmark result)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from openmotion.bench import champion_contract_v2 as c
from openmotion.bench import figure1_runner

PROTOCOL = Path(__file__).resolve().parents[1] / 'openmotion' / 'catalog' / 'figure1_protocol_v2_development.json'


def load():
    return json.loads(PROTOCOL.read_text(encoding='utf-8'))


def test_six_tasks_and_ten_bodies_are_declared():
    p = load()
    assert set(p['tasks']) == set(c.TASKS)
    assert len(p['candidate_matrix']['body_ids']) == 10
    groups = p['candidate_matrix']['morphology_groups']
    assert set(groups['compact_biped']) | set(groups['humanoid']) | set(groups['closed_chain_biped']) == set(
        p['candidate_matrix']['body_ids'])
    assert groups['closed_chain_biped'] == ['agility_cassie']


def test_seed_pools_are_disjoint_and_sized():
    p = load()
    states = p['initial_states']
    dev = set(states['development_seeds'])
    val = set(states['validation_seeds'])
    test = set(states['test_seeds'])
    assert len(val) >= 10 and len(test) >= 50
    assert not (dev & val) and not (dev & test) and not (val & test)


def test_budgets_are_internally_complete():
    p = load()
    b = p['episode_budget']
    assert b['family_validation_min'] == 6 * 2 * 6 * 10
    assert b['body_validation_min'] == 10 * 2 * 6 * 10
    assert b['family_test'] == 3 * 2 * 6 * 50
    assert b['body_test'] == 10 * 6 * 50
    assert b['combined_test_range'] == [4200, 4800]


def test_development_protocol_is_refused_by_the_production_runner():
    p = load()
    with pytest.raises(figure1_runner.ProtocolRefusal):
        figure1_runner.validate_protocol(p)


def test_frozen_copy_would_have_a_stable_digest():
    p = load()
    p['status'] = 'frozen'
    p['frozen_utc'] = '2026-11-26T12:00:00Z'
    p['protocol_sha256'] = c.canonical_protocol_digest(p)
    ok, problems = c.validate_protocol_identity(p)
    assert ok and problems == []
