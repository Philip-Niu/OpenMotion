"""Strict artifact loading, compatibility gating, and offline comparison output."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from openmotion.bench.compare import (CompareError, compare_experiments,
                                      load_experiment, render_comparison_html,
                                      write_comparison)
from openmotion.cli import main


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _config(*, seeds, duration=1.0, task="walk", max_tilt=0.6, min_forward=0.5,
            stop_on_fall=True, noise=0.0, settle=0.0, dt=0.005,
            model_path="models/robot.xml", parameters=None):
    return {
        "schema_version": 1,
        "name": "synthetic_compare",
        "robots": [{"id": "microduck", "model_path": model_path}],
        "controllers": [{"id": "stand", "parameters": parameters or {}}],
        "simulation": {"dt": dt, "settle_time": settle},
        "evaluation": {"task": task, "duration_s": duration, "seeds": list(seeds),
                       "joint_noise_std": noise, "stop_on_fall": stop_on_fall,
                       "max_tilt_rad": max_tilt,
                       "min_forward_height_ratio": min_forward},
    }


def write_experiment(root: Path, *, scene="a" * 64, compiled="b" * 64,
                     seeds=(0, 1), successes=(True, False), errors=(), error_text=None,
                     metrics_version="locomotion-v1", trace_escape=False,
                     trace_hash_override=None, **config_kwargs) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    config = _config(seeds=seeds, **config_kwargs)
    frozen = json.dumps(config, sort_keys=True, ensure_ascii=False)
    manifest = {
        "schema_version": 1,
        "created_utc": "2026-01-01T00:00:00+00:00",
        "config": config,
        "config_sha256": hashlib.sha256(frozen.encode("utf-8")).hexdigest(),
        "versions": {"python": "synthetic"},
        "source": {"git_head": "deadbeef", "git_dirty": False},
        "metrics_version": metrics_version,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows = []
    for index, seed in enumerate(seeds):
        failed = seed in errors
        trace_name = ("../../escape.npz" if trace_escape
                      else f"trace_{index:04d}.npz")
        if failed:
            row = {"robot": "microduck", "controller": "stand", "seed": seed,
                   "status": "error", "success": False,
                   "error": error_text or "RuntimeError: synthetic failure",
                   "wall_time_s": 0.1}
        else:
            payload = f"trace-{seed}-{scene}".encode("utf-8")
            (root / trace_name).write_bytes(payload) if ".." not in trace_name else None
            row = {
                "robot": "microduck", "controller": "stand", "seed": seed,
                "status": "completed", "success": bool(successes[index]),
                "error": None,
                "metrics": {"forward_m": 0.5 + 0.1 * index,
                            "upright_time": 1.0 - 0.1 * index,
                            "final_xy": [0.1 * index, 0.0]},
                "trace": trace_name,
                "trace_sha256": trace_hash_override or _digest(payload),
                "model_path": "/synthetic/models/robot.xml",
                "scene_sha256": scene,
                "compiled_model_sha256": compiled,
                "control_dt_s": config_kwargs.get("dt", 0.005),
                "physics_dt_s": 0.002,
                "joint_names": ["left_knee", "right_knee"],
                "home": [0.0, 0.0],
                "actuator_contract": {"gain": 1.0},
                "reset_qpos_sha256": f"{seed + 1:064x}",
                "wall_time_s": 0.2,
            }
        rows.append(row)
    (root / "runs.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8")
    complete = [row for row in rows if row["status"] == "completed"]
    successes_count = sum(row["success"] is True for row in rows)
    summary = {
        "schema_version": 1,
        "runs": len(rows),
        "groups": [{
            "robot": "microduck", "controller": "stand",
            "requested": len(rows), "completed": len(complete),
            "errors": len(rows) - len(complete), "successes": successes_count,
            "success_rate_requested": successes_count / len(rows),
            "mean_forward_m_completed": (sum(row["metrics"]["forward_m"] for row in complete)
                                         / len(complete)) if complete else None,
            "mean_upright_s_completed": (sum(row["metrics"]["upright_time"] for row in complete)
                                         / len(complete)) if complete else None,
        }],
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return root


def test_compatible_controller_variants_produce_paired_deltas(tmp_path):
    baseline = write_experiment(tmp_path / "baseline", successes=(True, False),
                                parameters={"balance_sign": 1.0})
    candidate = write_experiment(tmp_path / "candidate", successes=(True, True),
                                 parameters={"balance_sign": -1.0})
    report = compare_experiments([baseline, candidate], baseline=baseline)
    assert report["compatible"] is True
    changed = next(item for item in report["comparisons"]
                   if item["candidate_experiment"] == "candidate")
    assert changed["compatible"] is True
    assert changed["reasons"] == []
    assert changed["success_delta"] == 1
    assert changed["paired"]["outcomes"] == {
        "both_success": 1, "gained": 1, "lost": 0, "both_failure": 0,
        "baseline_error": 0, "candidate_error": 0, "unknown_pairs": 0}
    assert changed["success_delta_scope"] == "requested_runs"
    assert changed["success_delta_requested"] == 1
    assert changed["candidate"]["successes"] == 2
    assert changed["candidate"]["requested"] == 2
    assert changed["candidate"]["completed"] == 2
    assert changed["candidate"]["success_rate_requested"] == 1.0
    assert changed["candidate"]["success_rate_completed"] == 1.0
    self_compare = next(item for item in report["comparisons"]
                        if item["candidate_experiment"] == "baseline")
    assert self_compare["success_delta"] == 0
    assert self_compare["paired"]["outcomes"]["gained"] == 0


def test_both_denominators_preserve_explicit_errors(tmp_path):
    run = write_experiment(tmp_path / "run", successes=(True, False),
                           seeds=(0, 1, 2), errors=(2,))
    loaded = load_experiment(run)
    group = loaded["groups"][0]
    assert group["requested"] == 3
    assert group["completed"] == 2
    assert group["errors"] == 1
    assert group["successes"] == 1
    assert group["success_rate_requested"] == pytest.approx(1 / 3)
    assert group["success_rate_completed"] == pytest.approx(1 / 2)
    error_row = next(row for row in loaded["rows"] if row["seed"] == 2)
    assert error_row["success"] is False
    assert "synthetic failure" in error_row["error"]


def _changed(report, name="candidate"):
    return next(item for item in report["comparisons"]
                if item["candidate_experiment"] == name)


def test_different_actual_model_is_incompatible_without_delta(tmp_path):
    baseline = write_experiment(tmp_path / "baseline")
    candidate = write_experiment(tmp_path / "candidate", scene="c" * 64,
                                 compiled="d" * 64)
    report = compare_experiments([baseline, candidate], baseline=baseline)
    changed = _changed(report)
    assert changed["compatible"] is False
    assert changed["paired"] is None
    assert changed["success_delta"] is None
    assert any("scene/model XML hash" in reason for reason in changed["reasons"])
    assert any("compiled model hash" in reason for reason in changed["reasons"])


def test_matching_paths_without_actual_model_hashes_are_incompatible(tmp_path):
    baseline = write_experiment(tmp_path / "baseline")
    candidate = write_experiment(tmp_path / "candidate")
    for run in (baseline, candidate):
        lines = (run / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        rows = []
        for line in lines:
            row = json.loads(line)
            row.pop("compiled_model_sha256", None)
            row.pop("scene_sha256", None)
            rows.append(json.dumps(row))
        (run / "runs.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

    report = compare_experiments([baseline, candidate], baseline=baseline)
    changed = _changed(report)
    assert changed["compatible"] is False
    assert changed["paired"] is None
    assert any("actual compiled model hash unavailable" in reason
               for reason in changed["reasons"])
    assert any("actual scene identity unavailable" in reason
               for reason in changed["reasons"])


def test_all_error_group_has_unavailable_identity(tmp_path):
    baseline = write_experiment(tmp_path / "baseline", seeds=(0, 1),
                                successes=(False, False), errors=(0, 1))
    candidate = write_experiment(tmp_path / "candidate", seeds=(0, 1),
                                 successes=(False, False), errors=(0, 1))
    report = compare_experiments([baseline, candidate], baseline=baseline)
    changed = _changed(report)
    assert changed["compatible"] is False
    assert any("no completed trials" in reason for reason in changed["reasons"])


def test_error_pairs_are_unknown_not_outcome_transitions(tmp_path):
    baseline = write_experiment(tmp_path / "baseline", seeds=(0, 1, 2),
                                successes=(True, False, True))
    candidate = write_experiment(tmp_path / "candidate", seeds=(0, 1, 2),
                                 successes=(True, False, True), errors=(0,))
    report = compare_experiments([baseline, candidate], baseline=baseline)
    changed = _changed(report)
    assert changed["compatible"] is True
    outcomes = changed["paired"]["outcomes"]
    assert outcomes == {
        "both_success": 1, "gained": 0, "lost": 0, "both_failure": 1,
        "baseline_error": 0, "candidate_error": 1, "unknown_pairs": 1}
    assert changed["paired"]["evaluated_pairs"] == 2
    assert changed["success_delta"] == -1
    assert changed["success_delta_scope"] == "requested_runs"
    assert changed["success_delta_requested"] == -1
    assert "1 unknown/error" in render_comparison_html(report)


def test_different_horizon_seeds_and_success_gates_are_incompatible(tmp_path):
    baseline = write_experiment(tmp_path / "baseline")
    cases = {
        "horizon": dict(duration=2.0),
        "seeds": dict(seeds=(0, 2)),
        "gates": dict(max_tilt=0.8),
        "noise": dict(noise=0.01),
    }
    for label, kwargs in cases.items():
        candidate = write_experiment(tmp_path / label, **kwargs)
        report = compare_experiments([baseline, candidate], baseline=baseline)
        changed = _changed(report, name=label)
        assert changed["compatible"] is False, label
        assert changed["paired"] is None, label
        assert changed["success_delta"] is None, label
        assert changed["reasons"], label


def test_duplicate_trial_key_is_rejected(tmp_path):
    run = write_experiment(tmp_path / "run")
    lines = (run / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    (run / "runs.jsonl").write_text("\n".join(lines + [lines[0]]) + "\n", encoding="utf-8")
    with pytest.raises(CompareError, match="duplicate trial key"):
        load_experiment(run)


def test_missing_trial_row_is_rejected(tmp_path):
    run = write_experiment(tmp_path / "run")
    lines = (run / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    (run / "runs.jsonl").write_text(lines[0] + "\n", encoding="utf-8")
    with pytest.raises(CompareError, match="trial keys do not match"):
        load_experiment(run)


def test_tampered_summary_is_rejected(tmp_path):
    run = write_experiment(tmp_path / "run")
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    summary["runs"] = 99
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(CompareError, match="summary.runs"):
        load_experiment(run)


def test_summary_success_count_tampering_is_rejected(tmp_path):
    run = write_experiment(tmp_path / "run", successes=(True, False))
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    summary["groups"][0]["successes"] = 2
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(CompareError, match="successes"):
        load_experiment(run)


def test_trace_escape_missing_and_hash_mismatch_are_rejected(tmp_path):
    escaped = write_experiment(tmp_path / "escaped", trace_escape=True)
    with pytest.raises(CompareError, match="escapes its input directory"):
        load_experiment(escaped)

    missing = write_experiment(tmp_path / "missing")
    (missing / "trace_0000.npz").unlink()
    with pytest.raises(CompareError, match="does not exist"):
        load_experiment(missing)

    wrong_hash = write_experiment(tmp_path / "wrong", trace_hash_override="0" * 64)
    with pytest.raises(CompareError, match="trace_sha256"):
        load_experiment(wrong_hash)


def test_nonfinite_metric_is_rejected(tmp_path):
    run = write_experiment(tmp_path / "run")
    lines = (run / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    bad = ('{"robot":"microduck","controller":"stand","seed":0,'
           '"status":"completed","success":true,"trace":"trace_0000.npz",'
           '"metrics":{"forward_m":1e999,"upright_time":1.0}}')
    (run / "runs.jsonl").write_text("\n".join([bad] + lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(CompareError, match="non-finite"):
        load_experiment(run)


def test_error_row_claiming_success_is_rejected(tmp_path):
    run = write_experiment(tmp_path / "run", seeds=(0, 1), successes=(True, False),
                           errors=(1,))
    lines = (run / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[1])
    row["success"] = True
    lines[1] = json.dumps(row)
    (run / "runs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(CompareError, match="error row but claims success"):
        load_experiment(run)


def test_html_escapes_imported_failure_text_and_has_no_external_assets(tmp_path):
    baseline = write_experiment(tmp_path / "baseline", seeds=(0, 1),
                                successes=(True, True), errors=(0,),
                                error_text='<script>alert("x")</script>')
    candidate = write_experiment(tmp_path / "candidate", seeds=(0, 1),
                                 successes=(True, True), errors=(0,),
                                 error_text='<img src="https://evil.example/x">')
    report = compare_experiments([baseline, candidate], baseline=baseline)
    html = render_comparison_html(report)
    assert "&lt;script&gt;" in html
    assert '<script>alert' not in html
    assert "&lt;img src=" in html
    assert 'src="https://' not in html and 'href="' not in html
    assert "<link" not in html and "@import" not in html and "fetch(" not in html
    assert "COMPATIBLE" in html or "INCOMPATIBLE" in html


def test_cli_compare_writes_artifacts_and_json_matches(tmp_path, capsys):
    baseline = write_experiment(tmp_path / "baseline", successes=(True, False))
    candidate = write_experiment(tmp_path / "candidate", successes=(True, True),
                                 parameters={"balance_sign": -1.0})
    output = tmp_path / "report"
    assert main(["compare", str(baseline), str(candidate),
                 "--baseline", str(baseline), "--output", str(output), "--json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["baseline"] == "baseline"
    assert (output / "comparison.json").is_file()
    assert (output / "comparison.csv").is_file()
    assert (output / "index.html").is_file()
    saved = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert saved["comparisons"] == printed["comparisons"]
    assert "candidate" in (output / "comparison.csv").read_text(encoding="utf-8")


def test_cli_compare_defaults_to_first_input_and_reports_errors(tmp_path, capsys):
    baseline = write_experiment(tmp_path / "baseline")
    candidate = write_experiment(tmp_path / "candidate", duration=3.0)
    output = tmp_path / "report"
    assert main(["compare", str(baseline), str(candidate),
                 "--output", str(output)]) == 0
    text = capsys.readouterr().out
    assert "incompatible" in text
    assert "horizon" in text
    assert (output / "index.html").is_file()

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{}", encoding="utf-8")
    (broken / "runs.jsonl").write_text("{}\n", encoding="utf-8")
    assert main(["compare", str(broken), "--output", str(tmp_path / "bad")]) == 2
    assert "error:" in capsys.readouterr().err


def test_write_comparison_is_self_contained(tmp_path):
    run = write_experiment(tmp_path / "run")
    report = compare_experiments([run], baseline=run)
    written = write_comparison(report, tmp_path / "out")
    html = Path(written["html"]).read_text(encoding="utf-8")
    table = Path(written["csv"]).read_text(encoding="utf-8")
    assert written["json"].endswith("comparison.json")
    assert "@import" not in html and "fetch(" not in html
    assert "Times New Roman" in html and "SimSun" in html
    assert "requested runs" in html
    assert "success_delta_scope" in table and "paired_unknown" in table
    assert report["compatible"] is True


def _write_matrix_v4(root: Path, *, method: str, successes: tuple[bool, bool]) -> Path:
    root.mkdir(parents=True)
    (root / "traces").mkdir()
    rows = []
    for seed, success in zip((1000, 1001), successes):
        trace = root / "traces" / f"trial_s{seed}.npz"
        payload = f"v4-{method}-{seed}".encode("utf-8")
        trace.write_bytes(payload)
        rows.append({
            "id": f"microduck__{method}__flat__{seed}",
            "robot": "microduck", "method": method, "terrain": "flat", "seed": seed,
            "status": "completed", "success": success,
            "forward_m": 0.2, "survived_s": 1.0, "max_tilt_rad": 0.1,
            "control_dt_s": 0.005, "physics_dt_s": 0.002,
            "model_path": "/synthetic/robot.xml",
            "compiled_model_sha256": "e" * 64,
            "reset_qpos_sha256": f"{seed:064x}",
            "scene": {"terrain": "flat", "friction": 0.8},
            "trace": str(trace.relative_to(root)),
            "trace_sha256": _digest(payload),
        })
    (root / "runs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = {
        "schema": 4, "role": "diagnostic", "robots": ["microduck"],
        "methods": [method], "terrains": ["flat"], "seeds": [1000, 1001],
        "duration_s": 1.0, "command_scale": 0.2, "requests": 2,
        "protocol": {"physics_control_dt": 0.002, "settle_time_s": 0.0,
                     "noise_std_rad": 0.005, "success_max_tilt_rad": 0.8},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_terrain_matrix_v4_rows_use_top_level_metrics(tmp_path):
    baseline = _write_matrix_v4(tmp_path / "matrix_a", method="stand",
                                successes=(True, False))
    candidate = _write_matrix_v4(tmp_path / "matrix_b", method="stand_b",
                                 successes=(True, True))
    report = compare_experiments([baseline, candidate], baseline=baseline)
    changed = _changed(report, name="matrix_b")
    assert changed["compatible"] is True
    assert changed["success_delta"] == 1
    assert changed["paired"]["outcomes"]["gained"] == 1
    assert changed["paired"]["outcomes"]["unknown_pairs"] == 0
    assert changed["candidate"]["terrain"] == "flat"
    assert changed["candidate"]["successes"] == 2
    loaded = load_experiment(baseline)
    assert loaded["schema"] == "terrain-matrix-v4"
    assert loaded["rows"][0]["metrics"] == {}
    assert loaded["rows"][0]["upright_s"] == 1.0


def _write_matrix_v4_varied(root: Path, *, method: str,
                            compiled_by_terrain: dict[str, dict[int, str]],
                            scenes_by_terrain: dict[str, dict[int, dict]],
                            body_profile: str = "playground") -> Path:
    root.mkdir(parents=True)
    (root / "traces").mkdir()
    seeds = (1000, 1001)
    rows = []
    for terrain, compiled_by_seed in compiled_by_terrain.items():
        for seed in seeds:
            trace = root / "traces" / f"{terrain}_s{seed}.npz"
            payload = f"v4-{method}-{terrain}-{seed}".encode("utf-8")
            trace.write_bytes(payload)
            rows.append({
                "id": f"microduck__{method}__{terrain}__{seed}",
                "robot": "microduck", "method": method, "terrain": terrain,
                "seed": seed, "status": "completed", "success": seed == 1000,
                "forward_m": 0.2, "survived_s": 1.0, "max_tilt_rad": 0.1,
                "control_dt_s": 0.005, "physics_dt_s": 0.002,
                "model_path": "/synthetic/robot.xml",
                "compiled_model_sha256": compiled_by_seed[seed],
                "reset_qpos_sha256": f"{seed:064x}",
                "scene": scenes_by_terrain[terrain][seed],
                "trace": str(trace.relative_to(root)),
                "trace_sha256": _digest(payload),
            })
    (root / "runs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = {
        "schema": 4, "role": "diagnostic", "robots": ["microduck"],
        "methods": [method], "terrains": list(compiled_by_terrain),
        "seeds": list(seeds), "duration_s": 1.0, "command_scale": 0.2,
        "body_profile": body_profile, "requests": len(rows),
        "protocol": {"physics_control_dt": 0.002, "settle_time_s": 0.0,
                     "noise_std_rad": 0.005, "success_max_tilt_rad": 0.8,
                     "difficulty": {"rough_max_height": 0.05},
                     "gates": {"fall_tilt_rad": 1.0}},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_multiterrain_identity_is_group_and_seed_scoped(tmp_path):
    compiled = {
        "flat": {1000: "a" * 64, 1001: "a" * 64},
        "rough": {1000: "b" * 64, 1001: "c" * 64},
    }
    scenes = {
        "flat": {1000: {"terrain": "flat"}, 1001: {"terrain": "flat"}},
        "rough": {1000: {"terrain": "rough", "seed": 1000},
                  1001: {"terrain": "rough", "seed": 1001}},
    }
    artifact = _write_matrix_v4_varied(
        tmp_path / "matrix", method="stand",
        compiled_by_terrain=compiled, scenes_by_terrain=scenes)
    loaded = load_experiment(artifact)
    assert len(loaded["groups"]) == 2
    report = compare_experiments([artifact], baseline=artifact)
    assert all(item["compatible"] for item in report["comparisons"])

    candidate_compiled = {key: dict(value) for key, value in compiled.items()}
    candidate_compiled["rough"][1001] = "d" * 64
    candidate_scenes = {
        terrain: {seed: dict(scene) for seed, scene in by_seed.items()}
        for terrain, by_seed in scenes.items()}
    candidate_scenes["rough"][1001] = {"terrain": "rough", "seed": 9999}
    candidate = _write_matrix_v4_varied(
        tmp_path / "candidate", method="stand_b",
        compiled_by_terrain=candidate_compiled,
        scenes_by_terrain=candidate_scenes)
    report = compare_experiments([artifact, candidate], baseline=artifact)
    rough = next(item for item in report["comparisons"]
                 if item["candidate_experiment"] == "candidate"
                 and item["terrain"] == "rough")
    flat = next(item for item in report["comparisons"]
                if item["candidate_experiment"] == "candidate"
                and item["terrain"] == "flat")
    assert flat["compatible"] is True
    assert rough["compatible"] is False
    assert any("compiled model hash differs for seeds [1001]" in reason
               for reason in rough["reasons"])
    assert any("scene/model XML hash/parameters differs for seeds [1001]" in reason
               for reason in rough["reasons"])

    agile = _write_matrix_v4_varied(
        tmp_path / "agile", method="stand_b",
        compiled_by_terrain=compiled, scenes_by_terrain=scenes,
        body_profile="agile")
    report = compare_experiments([artifact, agile], baseline=artifact)
    assert report["compatible"] is False
    assert all(any("body profile differs" in reason for reason in item["reasons"])
               for item in report["comparisons"]
               if item["candidate_experiment"] == "agile")


def test_v4_full_nested_terrain_protocol_is_compared(tmp_path):
    baseline = _write_matrix_v4(tmp_path / "baseline", method="stand",
                                successes=(True, False))
    candidate = _write_matrix_v4(tmp_path / "candidate", method="stand_b",
                                 successes=(True, False))
    manifest = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
    manifest["protocol"]["difficulty"] = {"rough_max_height": 0.08}
    manifest["protocol"]["gates"] = {"fall_tilt_rad": 0.9}
    (candidate / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = compare_experiments([baseline, candidate], baseline=baseline)
    changed = _changed(report, name="candidate")
    assert changed["compatible"] is False
    assert any("terrain success/protocol settings differs" in reason
               for reason in changed["reasons"])


def test_v4_seed_coverage_is_checked_per_controller_group(tmp_path):
    artifact = _write_matrix_v4(tmp_path / "matrix", method="stand",
                                successes=(True, False))
    lines = (artifact / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    partial = json.loads(lines[0])
    partial["method"] = "other"
    partial["id"] = "microduck__other__flat__1000"
    (artifact / "runs.jsonl").write_text(
        "\n".join(lines + [json.dumps(partial)]) + "\n", encoding="utf-8")
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    manifest["methods"].append("other")
    manifest["requests"] = 3
    (artifact / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CompareError, match="incomplete seed set"):
        load_experiment(artifact)

