"""Synthetic preregistration contracts, not claims about missing historical cohorts."""
from openmotion.bench.cohort_contract import audit_cohort_manifest


def test_synthetic_preregistrations_bind_canonical_protocol_and_planned_seed_policy(synthetic_planned_pair):
    for manifest in synthetic_planned_pair:
        report = audit_cohort_manifest(manifest)
        assert report['status'] == 'passed'
        assert manifest['status'] == 'planned'
        assert manifest['seed_policy_id'] == 'stochastic_reset_v1'
        assert manifest['results'] is None


def test_preregistration_with_missing_protocol_identity_cannot_pass(synthetic_planned_pair):
    manifest = synthetic_planned_pair[0]
    manifest['evidence'] = {}
    report = audit_cohort_manifest(manifest)
    assert report['status'] == 'failed'
    assert any('protocol_sha256' in error for error in report['errors'])
