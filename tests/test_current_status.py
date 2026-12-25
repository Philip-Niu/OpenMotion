import importlib.util
import json
from pathlib import Path


def _load_builder():
    path = Path(__file__).parents[1] / "tools" / "build_current_status.py"
    spec = importlib.util.spec_from_file_location("openmotion_build_current_status", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_current_status_records_secondary_body_probe(tmp_path):
    root = tmp_path
    _write(root / "evidence/runtime_status_20261003.json",
           {"state": "completed", "latest_checkpoint": "model_1.pt"})
    _write(root / "evidence/runtime_progressive_flat70_20261003.json",
           {"run_name": "progressive", "pid": 1, "target_iterations": 2,
            "flat_proportion": 0.7, "latest_checkpoint": "model_1.pt",
            "latest_scalar_step": 1})
    _write(root / "evidence/g1_hardcourse_balanced_eval_20261003_final/evaluation_summary.json",
           {"seed": 1000, "requested": 10, "completed": 10, "success": 0,
            "failure": 10, "errors": 0})
    (root / "evidence/g1_hardcourse_balanced_eval_20261003_final/geometry_check.txt").parent.mkdir(
        parents=True, exist_ok=True)
    (root / "evidence/g1_hardcourse_balanced_eval_20261003_final/geometry_check.txt").write_text("ok")
    _write(root / "evidence/t1_hardcourse_probe_20261003/manifest.json",
           {"levels": [1, 2], "seed": 1000, "state": "pending_verification"})
    _write(root / "evidence/t1_hardcourse_probe_20261003/summary.json",
           {"requested": 2, "completed": 2, "success": 1, "errors": 0})

    report = _load_builder().build(root)
    probe = report["secondary_body_probe"]
    assert probe["body"] == "booster_t1"
    assert probe["completed"] == 2
    assert probe["success"] == 1
    assert probe["state"] == "pending_verification"
    assert "stochastic_seed_policy_decision" in report["next_gates"]
