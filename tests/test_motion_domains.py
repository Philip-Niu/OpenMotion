import json

from openmotion.catalog import load_motion_domains


def test_motion_domain_registry_is_versioned_and_unique():
    manifest = load_motion_domains()
    assert manifest["schema"] == "openmotion.motion_domains.v1"
    ids = [row["id"] for row in manifest["domains"]]
    assert ids and len(ids) == len(set(ids))
    assert any(row["status"] == "active" for row in manifest["domains"])


def test_motion_domain_planned_entries_are_not_execution_claims():
    manifest = load_motion_domains()
    assert "promotion_rule" in manifest
    assert "not an execution result" in manifest["purpose"]
