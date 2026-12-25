"""Contract tests for the versioned community protocol registry."""

import json

from openmotion.bench.protocol_registry import (
    protocol_digest,
    protocol_manifest,
    validate_protocol_binding,
)
from openmotion.cli import main
from openmotion.bench.cohort_contract import audit_cohort_manifest


def test_protocol_digest_is_stable_and_manifest_pins_each_record():
    first = protocol_digest("rough")
    second = protocol_digest("rough")
    manifest = protocol_manifest()
    assert first == second and len(first) == 64
    rough = next(row for row in manifest["protocols"] if row["task_id"] == "rough")
    assert rough["protocol_sha256"] == first
    assert len(manifest["registry_sha256"]) == 64


def test_binding_preflight_checks_capabilities_and_numeric_commands():
    passed = validate_protocol_binding(
        "rough",
        capabilities=["floating_base", "terrain_contact"],
        command={"forward_speed": 0.2},
    )
    assert passed["status"] == "passed"

    failed = validate_protocol_binding(
        "rough", capabilities=["floating_base"], command={"forward_speed": "fast"}
    )
    assert failed["status"] == "failed"
    assert any("missing required capabilities" in error for error in failed["errors"])
    assert any("finite number" in error for error in failed["errors"])


def test_hard_course_ladder_is_a_versioned_protocol():
    report = validate_protocol_binding(
        "hard_course_ladder",
        capabilities=["floating_base", "terrain_contact"],
        command={"forward_speed": 0.4},
        horizon_s=30,
    )
    assert report["status"] == "passed"
    assert report["protocol_sha256"] == "a6514e927468570ada9f29741f769d335ce3acda5e6821347796740723547500"


def test_protocols_cli_json_and_binding(capsys):
    assert main(["protocols", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "openmotion.protocol_registry.v1"
    assert payload["protocols"]

    assert main([
        "protocols", "--task", "rough", "--capability", "floating_base",
        "--capability", "terrain_contact", "--command", "forward_speed=0.2",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "passed"


def test_cohort_contract_checks_canonical_digest_for_registered_task():
    digest = "0" * 64
    manifest = {
        "schema_version": 1, "cohort_id": "rough-test", "body_id": "g1",
        "body_profile": "g1-v1", "controller_key": "stand", "controller_revision": "r1",
        "task_id": "rough", "task_version": "v1", "horizon_s": 12,
        "seeds": [1], "status": "planned", "evidence_state": "pending_verification",
        "evidence": {"protocol_sha256": digest, "source_snapshot_sha256": digest,
                     "task_geometry_sha256": digest},
    }
    failed = audit_cohort_manifest(manifest)
    assert failed["status"] == "failed"
    assert any("does not match canonical protocol" in e for e in failed["errors"])
    manifest["evidence"]["protocol_sha256"] = protocol_digest("rough")
    assert audit_cohort_manifest(manifest)["status"] == "passed"
