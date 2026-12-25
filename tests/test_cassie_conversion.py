from __future__ import annotations

import json
import sys

from tools import convert_native_cassie


def test_native_cassie_converter_does_not_copy_common_identity(tmp_path, monkeypatch):
    protocol = {"protocol_id": "figure1-formal-v2-common",
                "protocol_sha256": "a" * 64}
    native = {
        "task_id": "flat_tracking", "reset_seed": 1, "terrain": "flat",
        "survived_s": 20.0, "control_dt_s": 0.03, "physics_dt_s": 0.0005,
        "task_success": False, "failure_gates": ["speed_rmse"],
        "command": {"consumed_verified": True}, "trace": [{"t": 0.0}],
        "push": {"active_control_steps": 0},
        "resource_binding": {"declared": [], "observed_roles": {}, "unobserved_roles": []},
        "initial_qpos_sha256": "b" * 64, "initial_qvel_sha256": "c" * 64,
        "initial_observation_sha256": "d" * 64,
        "terminal_qpos_sha256": "e" * 64, "terminal_qvel_sha256": "f" * 64,
        "simulator_backend": "native_cassie_xhn_osu",
        "forward_H": 8.0, "max_tilt_rad": 0.2, "max_lateral_H": 0.1,
        "mean_forward_speed_mps": 0.4, "command_mps": 0.375,
        "terrain_xml_sha256": "1" * 64,
    }
    src = tmp_path / "native.jsonl"; src.write_text(json.dumps(native) + "\n")
    proto = tmp_path / "protocol.json"; proto.write_text(json.dumps(protocol))
    out = tmp_path / "out"; out.mkdir()
    monkeypatch.setattr(sys, "argv", [
        "convert_native_cassie.py", "--episodes", str(src), "--protocol", str(proto),
        "--out", str(out), "--split", "development"])
    convert_native_cassie.main()
    row = json.loads((out / "episodes.jsonl").read_text().splitlines()[0])
    episode = row["episode"]
    assert episode["protocol_id"] == "cassie-native-v1"
    assert episode["protocol_sha256"] != protocol["protocol_sha256"]
    assert episode["common_protocol_ref"]["protocol_sha256"] == protocol["protocol_sha256"]
    assert episode["protocol_equivalence"]["common_protocol_equivalent"] is False
    assert episode["native_task_success"] is False
    assert episode["contract_task_success"] is None
    assert episode["contract_success_source"] == "not_evaluated_common"
    assert row["common_protocol_equivalent"] is False
