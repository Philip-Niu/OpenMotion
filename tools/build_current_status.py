#!/usr/bin/env python3
"""Build the short machine-readable OpenMotion status index.

The script never infers success from a checkpoint or a training curve.  It only
copies explicit fields from runtime/evaluation evidence and records unresolved
release gates.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def _read(path: Path) -> dict:
    if not path.is_file():
        return {"missing": str(path)}
    return json.loads(path.read_text(encoding="utf-8"))


def build(root: Path) -> dict:
    runtime = _read(root / "evidence" / "runtime_status_20261003.json")
    progressive = _read(root / "evidence" / "runtime_progressive_flat70_20261003.json")
    evaluation = _read(root / "evidence" / "g1_hardcourse_balanced_eval_20261003_final" /
                       "evaluation_summary.json")
    t1_summary = _read(root / "evidence" / "t1_hardcourse_probe_20261003" / "summary.json")
    t1_manifest = _read(root / "evidence" / "t1_hardcourse_probe_20261003" / "manifest.json")
    t1_replay_summary = _read(root / "evidence" / "t1_hardcourse_replay2_20261003" / "summary.json")
    t1_replay_manifest = _read(root / "evidence" / "t1_hardcourse_replay2_20261003" / "manifest.json")
    package_split = {
        "root_tree": (root / "openmotion").is_dir(),
        "source_tree": (root / "source" / "openmotion").is_dir(),
        "single_tree_gate": not ((root / "openmotion").is_dir() and
                                  (root / "source" / "openmotion").is_dir()),
    }
    return {
        "schema": "openmotion.current_status.v1",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "canonical_root": str(root),
        "reference_body": "unitree_g1_mjlab",
        "completed": {
            "balanced_training": runtime.get("state") == "completed",
            "balanced_checkpoint": "evidence/runtime_status_20261003.json",
            "balanced_model": runtime.get("latest_checkpoint"),
            "fixed_seed_evaluation": {
                "cohort": "g1_hardcourse_balanced_eval_20261003_final",
                "seed": evaluation.get("seed"),
                "requested": evaluation.get("requested"),
                "completed": evaluation.get("completed"),
                "success": evaluation.get("success"),
                "failure": evaluation.get("failure"),
                "errors": evaluation.get("errors"),
                "state": evaluation.get("state", "pending_verification"),
            },
            "geometry_audit": (root / "evidence" / "g1_hardcourse_balanced_eval_20261003_final" /
                               "geometry_check.txt").is_file(),
        },
        "secondary_body_probe": {
            "cohort": "t1_hardcourse_probe_20261003",
            "body": "booster_t1",
            "levels": t1_manifest.get("levels", []),
            "seed": t1_manifest.get("seed"),
            "requested": t1_summary.get("requested"),
            "completed": t1_summary.get("completed"),
            "success": t1_summary.get("success"),
            "errors": t1_summary.get("errors"),
            "state": t1_manifest.get("state", "pending_verification"),
            "benchmark_claim": False,
            "replay": {
                "cohort": "t1_hardcourse_replay2_20261003",
                "seeds": t1_replay_manifest.get("seeds", [1001, 1002]),
                "requested": t1_replay_summary.get("requested"),
                "completed": t1_replay_summary.get("completed"),
                "success": t1_replay_summary.get("success"),
                "failure": t1_replay_summary.get("failure"),
                "errors": t1_replay_summary.get("errors"),
                "state": t1_replay_manifest.get("state", "pending_verification"),
                "deterministic_replay": True,
                "seed_policy_id": t1_replay_manifest.get("seed_policy_id"),
                "seed_policy_sha256": t1_replay_manifest.get("seed_policy_sha256"),
                "interpretation": "patched seed-aware runner; two deterministic reset labels; not a stochastic robustness claim",
            },
        },
        "active": {
            "run_name": progressive.get("run_name"),
            "pid": progressive.get("pid"),
            "target_iterations": progressive.get("target_iterations"),
            "flat_proportion": progressive.get("flat_proportion"),
            "latest_checkpoint": progressive.get("latest_checkpoint"),
            "latest_scalar_step": progressive.get("latest_scalar_step"),
            "evidence_state": "training_telemetry",
            "runtime_pointer": "evidence/runtime_progressive_flat70_20261003.json",
        },
        "package_split": package_split,
        "next_gates": [
            "seed_policy_binding_audit",
            "multi_seed_preregistered_cohort",
            "trace_scene_video_hash_audit",
            "stochastic_seed_policy_decision",
            "second_body_matched_cohort",
            "generated_current_matrix",
            "single_installable_tree",
            "public_release_candidate",
        ],
        "benchmark_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path,
                        default=Path("evidence/current_status_20261003.json"))
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else args.root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = build(args.root)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
