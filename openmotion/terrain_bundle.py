"""Portable terrain-matrix-v4 evidence bundles and strict resource replay.

Unlike ordinary experiment-v1 bundles this module never treats the evidence
directory as executable source. Native model XML is compiled only from bytes
bound under explicit resource keys. Missing legacy provenance is exported as
inspectable but non-replayable evidence; it is never inferred from current code.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from openmotion.bench.compare import CompareError, load_experiment
from openmotion.bundles import (
    BundleError, _canonical, _contained_path, _evidence_rows,
    _inventory, _load_strict_json, _require_list, _require_mapping,
    _require_number, _require_sha, _require_str, _safe_relpath,
    _sha256_bytes, _sha256_file, _versions, _verify_inventory,
    _walk_relpaths,
)

TERRAIN_BUNDLE_SCHEMA = "openmotion-terrain-bundle"
TERRAIN_BUNDLE_SCHEMA_VERSION = 1
TERRAIN_EXPERIMENT_SCHEMA = "terrain-matrix-v4"
_BUNDLE_KEYS = {
    "schema", "schema_version", "created_utc", "source_experiment",
    "evidence", "requirements", "resources", "inventory", "runtime",
    "limitations",
}
_ROW_KEYS = {
    "model_xml", "resources", "controller_recipe", "scene_sha256",
    "semantic_model_sha256", "reset_qpos_sha256",
    "initial_observation_sha256", "first_action_sha256", "protocol",
    "protocol_sha256",
}
_TRACE_ARRAYS = (
    "time_s", "qpos", "base_pos", "action_offset", "tilt", "clearance_m",
    "velocity_world", "work_J", "external_wrench", "initial_qpos",
)


def _jsonable(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                 default=lambda item: item.tolist()))


def parse_resource_bindings(values) -> dict[str, Path]:
    bindings: dict[str, Path] = {}
    for value in values or []:
        if not isinstance(value, str) or "=" not in value:
            raise BundleError(f"resource binding must be KEY=PATH, got {value!r}")
        key, path_text = value.split("=", 1)
        key, path_text = key.strip(), path_text.strip()
        if not key or not path_text:
            raise BundleError(f"resource binding must be KEY=PATH, got {value!r}")
        if key in bindings:
            raise BundleError(f"duplicate resource binding for key {key!r}")
        bindings[key] = Path(path_text).expanduser().resolve()
    return bindings


def _source_hashes(run: Path) -> dict:
    names = ("manifest.json", "runs.jsonl", "preflight.json", "source_snapshot.zip")
    return {name: (_sha256_file(run / name) if (run / name).is_file() else None)
            for name in names}


def _resource_status(records: list[dict], bindings: dict[str, Path]) -> dict:
    expected = {record["key"]: record for record in records}
    unknown = sorted(set(bindings) - set(expected))
    missing, mismatched, verified = [], [], []
    entries = []
    for key, record in sorted(expected.items()):
        path = bindings.get(key)
        entry = {"key": key, "role": record["role"], "scope": record.get("scope"),
                 "original_path": record.get("original_path"), "path": str(path) if path else None,
                 "expected_sha256": record["sha256"], "actual_sha256": None}
        if path is None:
            entry["status"] = "unbound"
            missing.append(key)
        elif not path.is_file():
            entry["status"] = "missing"
            missing.append(key)
        else:
            actual = _sha256_file(path)
            entry["actual_sha256"] = actual
            if actual != record["sha256"]:
                entry["status"] = "sha256_mismatch"
                mismatched.append(key)
            else:
                entry["status"] = "verified"
                verified.append(key)
        entries.append(entry)
    return {"ok": not unknown and not missing and not mismatched,
            "entries": entries, "missing": missing, "mismatched": mismatched,
            "unknown": unknown, "verified": verified}


def _derive_requirements(rows: list[dict], manifest: dict) -> dict:
    reasons: list[str] = []
    profiles, recipes = set(), set()
    resources: dict[str, dict] = {}
    executed = 0
    for row in rows:
        eligibility = row.get("preflight_status")
        if row.get("status") != "completed" and eligibility not in {"preflight_pass", "diagnostic_unchecked"}:
            continue
        executed += 1
        missing = sorted(key for key in _ROW_KEYS if row.get(key) is None)
        if missing:
            reasons.append(f"{row.get('id')}: missing provenance {missing}")
            continue
        profiles.add(row.get("body_profile"))
        recipe = row.get("controller_recipe")
        if not isinstance(recipe, dict):
            reasons.append(f"{row.get('id')}: controller recipe is not an object")
            continue
        recipes.add(_canonical(recipe))
        model_record = row.get("model_xml")
        if not isinstance(model_record, dict):
            reasons.append(f"{row.get('id')}: deployment XML is not an object")
            continue
        deployment_size = model_record.get("size")
        deployment_path = model_record.get("path")
        deployment_sha = model_record.get("sha256")
        try:
            deployment_path = _safe_relpath(deployment_path, "deployment XML path")
            deployment_sha = _require_sha(deployment_sha, "deployment XML sha256")
            if deployment_size is not None and (
                    type(deployment_size) is not int or deployment_size < 0):
                raise BundleError(
                    "deployment XML size must be a non-negative integer when present")
            model_resources = model_record.get("resources")
            if not isinstance(model_resources, list):
                raise BundleError("deployment XML has no explicit resource list")
        except BundleError as error:
            reasons.append(f"{row.get('id')}: {error}")
            continue
        deployment_key = f"terrain:deployment_xml:{deployment_sha[:16]}"
        previous = resources.get(deployment_key)
        current = {"key": deployment_key, "role": "deployment_xml",
                   "scope": "bundle", "original_path": deployment_path,
                   "sha256": deployment_sha, "size": deployment_size}
        if previous is not None:
            same = (previous["role"] == "deployment_xml"
                    and previous["sha256"] == deployment_sha
                    and previous["size"] == deployment_size)
            if not same:
                raise BundleError(
                    f"deployment XML resource key {deployment_key!r} has conflicting provenance")
        else:
            resources[deployment_key] = current
        for record in row.get("resources") or []:
            try:
                record = _require_mapping(record, f"{row.get('id')}.resources")
                key = _require_str(record.get("key"), "resource key")
                role = _require_str(record.get("role"), "resource role")
                digest = _require_sha(record.get("sha256"), f"resource {key} sha256")
                size = record.get("size")
                if type(size) is not int or size < 0:
                    raise BundleError(f"resource {key} size must be a non-negative integer")
                original = _require_str(record.get("original_path"), f"resource {key} original_path")
            except BundleError as error:
                reasons.append(f"{row.get('id')}: {error}")
                continue
            previous = resources.get(key)
            current = {"key": key, "role": role, "scope": record.get("scope"),
                       "original_path": original, "sha256": digest, "size": size}
            if previous is not None:
                same = (previous["role"] == role and previous["sha256"] == digest
                        and previous["size"] == size)
                if not same:
                    raise BundleError(f"resource key {key!r} has conflicting provenance")
            else:
                resources[key] = current
        for index, record in enumerate(model_resources):
            if not isinstance(record, dict) or not isinstance(record.get("key"), str):
                reasons.append(
                    f"{row.get('id')}: deployment resource {index} has no string key")
            elif record["key"] not in resources:
                reasons.append(
                    f"{row.get('id')}: deployment resource {record['key']} "
                    "is not frozen in row resources")
    if executed == 0:
        reasons.append("no executed rows carry replay provenance")
    if not manifest.get("protocol"):
        reasons.append("frozen protocol is missing")
    replayable = not reasons and bool(resources)
    if not resources and not reasons:
        reasons.append("no external resources are declared")
        replayable = False
    return {"replayable": replayable, "reasons": reasons,
            "body_profiles": sorted(str(item) for item in profiles if item is not None),
            "controller_recipe_sha256": sorted(
                hashlib.sha256(item.encode("utf-8")).hexdigest() for item in recipes),
            "resources": [resources[key] for key in sorted(resources)]}


def export_terrain_bundle(run: str | Path, output: str | Path) -> dict:
    run_path = Path(run).expanduser().resolve()
    try:
        experiment = load_experiment(run_path)
    except CompareError as error:
        raise BundleError(f"terrain experiment validation failed: {error}") from error
    if experiment["schema"] != TERRAIN_EXPERIMENT_SCHEMA:
        raise BundleError(f"unsupported experiment schema {experiment['schema']!r}")
    manifest = experiment["manifest"]
    rows = _evidence_rows(run_path / "runs.jsonl")
    requirements = _derive_requirements(rows, manifest)

    destination = Path(output).expanduser()
    if destination.is_symlink():
        raise BundleError("bundle output must not be a symlink")
    destination_abs = destination.resolve()
    try:
        destination_abs.relative_to(run_path)
    except ValueError:
        pass
    else:
        raise BundleError("bundle output must not be inside the source experiment")
    if destination_abs.exists():
        if not destination_abs.is_dir() or any(destination_abs.iterdir()):
            raise FileExistsError(f"refusing to overwrite non-empty bundle output: {destination}")
    destination_abs.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination_abs.name}.tmp-", dir=destination_abs.parent))
    try:
        evidence_root = staging / "evidence"
        evidence_root.mkdir()
        copied = {}

        def copy(relative: str, role: str) -> None:
            relative = _safe_relpath(relative, f"{role} path")
            if relative in copied:
                return
            source = _contained_path(run_path, relative, role)
            if not source.is_file() or source.is_symlink():
                raise BundleError(f"required {role} file is missing or a symlink: {relative}")
            target = _contained_path(evidence_root, relative, role)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            copied[relative] = {"path": f"evidence/{relative}",
                                "sha256": _sha256_file(target),
                                "size": target.stat().st_size, "role": role}

        for name in ("manifest.json", "runs.jsonl"):
            copy(name, "evidence")
        if (run_path / "preflight.json").is_file():
            copy("preflight.json", "preflight")
        if (run_path / "source_snapshot.zip").is_file():
            copy("source_snapshot.zip", "source_snapshot")
        for row in rows:
            if row.get("trace") is not None:
                copy(_require_str(row["trace"], "trace"), "trace")
        # Deployment XML, compiled .mjb scene models, meshes/textures, ONNX
        # weights and robot XML are external resources or identity metadata.
        # They are deliberately never copied into the portable evidence.

        inventory = _inventory(staging)
        bundle = {
            "schema": TERRAIN_BUNDLE_SCHEMA,
            "schema_version": TERRAIN_BUNDLE_SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_experiment": _source_hashes(run_path),
            "evidence": {
                "directory": "evidence",
                "manifest": "evidence/manifest.json",
                "runs": "evidence/runs.jsonl",
                "preflight": "evidence/preflight.json" if "preflight.json" in copied else None,
                "source_snapshot": "evidence/source_snapshot.zip" if "source_snapshot.zip" in copied else None,
                "files": [copied[key] for key in sorted(copied)],
            },
            "requirements": requirements,
            "resources": requirements["resources"],
            "inventory": inventory,
            "runtime": {"export_versions": _versions(),
                        "original_versions": manifest.get("versions")},
            "limitations": [
                "External XML, mesh, texture, ONNX, YAML and state files are requirements and are not packaged.",
                "Deployment XML is a hashed external resource; compiled scene models are identity metadata only, not packaged bytes.",
                "Missing legacy provenance is reported as non-replayable; current code is never used to infer it.",
                "SHA-256 checks establish byte identity relative to bundle.json, not exporter authenticity.",
                "Native callback source is provenance, not packaged executable source.",
            ],
        }
        (staging / "bundle.json").write_text(
            json.dumps(bundle, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8")
        _load_and_check_terrain(staging)
        if destination_abs.exists():
            destination_abs.rmdir()
        staging.rename(destination_abs)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return bundle


def _validate_shape(bundle: dict, root: Path) -> None:
    if set(bundle) != _BUNDLE_KEYS:
        raise BundleError(f"terrain bundle.json keys differ: {sorted(set(bundle) ^ _BUNDLE_KEYS)}")
    if bundle.get("schema") != TERRAIN_BUNDLE_SCHEMA:
        raise BundleError("unsupported terrain bundle schema")
    if bundle.get("schema_version") != TERRAIN_BUNDLE_SCHEMA_VERSION:
        raise BundleError("unsupported terrain bundle schema_version")
    _require_str(bundle.get("created_utc"), "created_utc")
    _require_mapping(bundle.get("source_experiment"), "source_experiment")
    evidence = _require_mapping(bundle.get("evidence"), "evidence")
    if evidence.get("directory") != "evidence" or evidence.get("manifest") != "evidence/manifest.json" or evidence.get("runs") != "evidence/runs.jsonl":
        raise BundleError("terrain evidence paths are not canonical")
    requirements = _require_mapping(bundle.get("requirements"), "requirements")
    if not isinstance(requirements.get("replayable"), bool):
        raise BundleError("requirements.replayable must be boolean")
    _require_list(requirements.get("reasons"), "requirements.reasons")
    _require_list(requirements.get("resources"), "requirements.resources")
    resources = _require_list(bundle.get("resources"), "resources")
    if _canonical(resources) != _canonical(requirements.get("resources")):
        raise BundleError("top-level resources differ from requirements")
    _require_list(bundle.get("inventory"), "inventory")
    _require_mapping(bundle.get("runtime"), "runtime")
    _require_list(bundle.get("limitations"), "limitations")


def _metadata_relpath(value, where: str) -> str | None:
    if value is None:
        return None
    return _safe_relpath(value, where)


def _verify_row_metadata(row: dict) -> None:
    """Validate metadata that is frozen in rows but not redistributed.

    Paths are provenance strings only. They are never opened here, which is why
    replay can run with the original deployment tree removed.
    """
    if row.get("trace") is not None:
        _metadata_relpath(row["trace"], "row trace")
    model = row.get("model_xml")
    if isinstance(model, dict):
        _metadata_relpath(model.get("path"), "model_xml path")
        if model.get("sha256") is not None:
            _require_sha(model["sha256"], "model_xml sha256")
        if model.get("size") is not None:
            size = model["size"]
            if type(size) is not int or size < 0:
                raise BundleError("model_xml size must be a non-negative integer")
        if model.get("xml_sha256") is not None:
            _require_sha(model["xml_sha256"], "model_xml xml_sha256")
        resources = model.get("resources")
        if resources is not None:
            if not isinstance(resources, list):
                raise BundleError("model_xml resources must be a list")
            for index, record in enumerate(resources):
                record = _require_mapping(record, f"model_xml resources[{index}]")
                _require_str(record.get("key"), f"model_xml resources[{index}].key")
                _require_str(record.get("role"), f"model_xml resources[{index}].role")
                _require_sha(record.get("sha256"),
                             f"model_xml resources[{index}].sha256")
                _require_str(record.get("original_path"),
                             f"model_xml resources[{index}].original_path")
    scene = row.get("scene_model")
    if isinstance(scene, dict):
        _metadata_relpath(scene.get("path"), "scene_model path")
        if scene.get("sha256") is not None:
            _require_sha(scene["sha256"], "scene_model sha256")
        if scene.get("size") is not None:
            size = scene["size"]
            if type(size) is not int or size < 0:
                raise BundleError("scene_model size must be a non-negative integer")


def _verify_evidence(bundle: dict, root: Path, rows: list[dict], manifest: dict) -> None:
    evidence = bundle["evidence"]
    files = _require_list(evidence.get("files"), "evidence.files")
    declared = {}
    for index, record in enumerate(files):
        record = _require_mapping(record, f"evidence.files[{index}]")
        if set(record) != {"path", "sha256", "size", "role"}:
            raise BundleError(f"evidence.files[{index}] has an unexpected field set")
        relative = _safe_relpath(record.get("path"), f"evidence.files[{index}].path")
        if not relative.startswith("evidence/"):
            raise BundleError("evidence file path must start with evidence/")
        if relative in declared:
            raise BundleError(f"duplicate evidence file declaration {relative}")
        target = _contained_path(root, relative, "evidence file")
        if not target.is_file() or target.is_symlink():
            raise BundleError(f"declared evidence file is missing: {relative}")
        if target.stat().st_size != record.get("size") or _sha256_file(target) != _require_sha(record.get("sha256"), "evidence sha256"):
            raise BundleError(f"evidence bytes changed: {relative}")
        declared[relative] = record
    expected_roles = {
        "evidence/manifest.json": "evidence", "evidence/runs.jsonl": "evidence",
    }
    if evidence.get("preflight") is not None:
        expected_roles["evidence/preflight.json"] = "preflight"
    if evidence.get("source_snapshot") is not None:
        expected_roles["evidence/source_snapshot.zip"] = "source_snapshot"
    for row in rows:
        if row.get("trace") is not None:
            relative = "evidence/" + _safe_relpath(row["trace"], "row trace")
            expected_roles[relative] = "trace"
    if set(declared) != set(expected_roles):
        raise BundleError(
            f"evidence file set differs from frozen rows: missing={sorted(set(expected_roles)-set(declared))}, "
            f"unexpected={sorted(set(declared)-set(expected_roles))}")
    for relative, record in declared.items():
        expected = expected_roles[relative]
        if record.get("role") != expected:
            raise BundleError(f"evidence role mismatch for {relative}: expected {expected}")
    actual = set(_walk_relpaths(root))
    expected = set(declared) | {"bundle.json"}
    if actual != expected:
        raise BundleError(f"terrain bundle inventory surface mismatch: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}")
    hashes = bundle["source_experiment"]
    for name in ("manifest.json", "runs.jsonl", "preflight.json", "source_snapshot.zip"):
        target = root / "evidence" / name
        expected_hash = _sha256_file(target) if target.is_file() else None
        if hashes.get(name) != expected_hash:
            raise BundleError(f"source_experiment hash differs for {name}")
    for row in rows:
        _verify_row_metadata(row)
        if row.get("trace") is not None:
            relative = "evidence/" + _safe_relpath(row["trace"], "row trace")
            if relative not in declared:
                raise BundleError(f"row trace is not declared as evidence: {row['trace']}")


def _load_and_check_terrain(bundle_dir: str | Path) -> tuple[dict, dict]:
    root = Path(bundle_dir).expanduser()
    if root.is_symlink():
        raise BundleError("bundle directory must not be a symlink")
    root = root.resolve()
    if not root.is_dir():
        raise BundleError(f"bundle directory does not exist: {bundle_dir}")
    bundle = _require_mapping(_load_strict_json(root / "bundle.json", "bundle.json"), "bundle.json")
    _validate_shape(bundle, root)
    _verify_inventory(root, _require_list(bundle["inventory"], "inventory"))
    evidence_root = root / "evidence"
    try:
        experiment = load_experiment(evidence_root)
    except CompareError as error:
        raise BundleError(f"nested terrain evidence is invalid: {error}") from error
    if experiment["schema"] != TERRAIN_EXPERIMENT_SCHEMA:
        raise BundleError("nested evidence is not terrain-matrix-v4")
    rows = _evidence_rows(evidence_root / "runs.jsonl")
    manifest = experiment["manifest"]
    _verify_evidence(bundle, root, rows, manifest)
    requirements = _derive_requirements(rows, manifest)
    if _canonical(requirements) != _canonical(bundle["requirements"]):
        raise BundleError("bundle requirements are not derivable from frozen evidence")
    return bundle, {"path": str(root), "experiment": experiment, "rows": rows,
                    "evidence_root": evidence_root}


def check_terrain_bundle(bundle_dir: str | Path, *, resources=None) -> dict:
    bundle, summary = _load_and_check_terrain(bundle_dir)
    bindings = parse_resource_bindings(resources)
    requirements = bundle["requirements"]
    if bindings and not requirements["replayable"]:
        raise BundleError("non-replayable legacy terrain bundle rejects resource bindings")
    if requirements["replayable"]:
        status = _resource_status(requirements["resources"], bindings)
    else:
        status = {"ok": True, "entries": [], "missing": [], "mismatched": [],
                  "unknown": [], "verified": [], "note": "not required: legacy evidence is non-replayable"}
    return {
        "bundle": {"path": summary["path"],
                   "schema": bundle["schema"], "schema_version": bundle["schema_version"],
                   "files_checked": len(bundle["inventory"]),
                   "manifest": bundle["evidence"]["manifest"],
                   "runs": bundle["evidence"]["runs"]},
        "integrity": {"ok": True, "errors": []},
        "replayable": requirements["replayable"],
        "non_replayable_reasons": requirements["reasons"],
        "resources": status,
        "ready_for_preflight": bool(requirements["replayable"] and status["ok"]),
        "runtime_dependencies": "unchecked",
        "compiled_model_identity": "unchecked by bundle-check; strict run verifies before first action",
    }


def _verify_source_identity(manifest: dict, root: Path) -> None:
    source = manifest.get("source_sha256")
    if not isinstance(source, dict) or not source:
        raise BundleError("frozen terrain manifest has no source_sha256 identity")
    for relative, expected in sorted(source.items()):
        relative = _safe_relpath(relative, "source_sha256 path")
        path = _contained_path(root, relative, "source file")
        if not path.is_file():
            raise BundleError(f"executed source file is missing: {relative}")
        actual = _sha256_file(path)
        if actual != _require_sha(expected, f"source_sha256[{relative}]"):
            raise BundleError(f"executed source differs from frozen evidence: {relative}")


def _trace_arrays(path: Path) -> dict:
    try:
        with np.load(path, allow_pickle=False) as data:
            return {name: np.asarray(data[name]) for name in _TRACE_ARRAYS}
    except Exception as error:
        raise BundleError(f"cannot inspect trace {path}: {error}") from error


def _verify_trace(expected: Path, actual: Path) -> None:
    left, right = _trace_arrays(expected), _trace_arrays(actual)
    for name in _TRACE_ARRAYS:
        if left[name].shape != right[name].shape:
            raise BundleError(f"replayed trace shape differs for {name}")
        if not np.allclose(left[name], right[name], rtol=0, atol=1e-12, equal_nan=False):
            raise BundleError(f"replayed deterministic trace differs for {name}")


def _bundle_state(bundle_dir) -> dict:
    bundle, summary = _load_and_check_terrain(bundle_dir)
    root = Path(summary["path"])
    return {"bundle": bundle, "summary": summary,
            "descriptor_sha256": _sha256_file(root / "bundle.json")}


def _write_replay_evidence(destination: Path, state: dict, rows: list[dict],
                           status: str, validation: dict) -> None:
    rows = sorted(rows, key=lambda row: row["id"])
    (destination / "runs.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8")
    summary = state["summary"]
    evidence_root = summary["evidence_root"]
    if (evidence_root / "preflight.json").is_file():
        shutil.copyfile(evidence_root / "preflight.json", destination / "preflight.json")
    if (evidence_root / "source_snapshot.zip").is_file():
        shutil.copyfile(evidence_root / "source_snapshot.zip",
                        destination / "source_snapshot.zip")
    manifest = copy.deepcopy(summary["experiment"]["manifest"])
    bundle_root = Path(summary["path"])
    manifest["created_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["role"] = f"strict_replay_of_{bundle_root.name}"
    manifest["replay_of"] = bundle_root.name
    manifest["replay_bundle_sha256"] = state["descriptor_sha256"]
    manifest["replay_resource_sha256"] = {
        record["key"]: record["sha256"]
        for record in state["bundle"]["requirements"]["resources"]
    }
    manifest["replay_status"] = status
    manifest["replay_validation"] = validation
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")
    (destination / "replay_status.json").write_text(
        json.dumps({"status": status, "ok": status == "completed",
                    "validation": validation}, indent=2,
                   ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")


def _revalidate_after_run(bundle_dir, before: dict, bindings: dict[str, Path],
                          requirements: dict) -> tuple[dict, list[str]]:
    """Recheck the source bundle and every bound resource after replay."""
    errors: list[str] = []
    after = None
    try:
        after = _bundle_state(bundle_dir)
    except Exception as error:
        errors.append(f"source bundle recheck failed: {type(error).__name__}: {error}")
    if after is not None:
        if after["descriptor_sha256"] != before["descriptor_sha256"]:
            errors.append("source bundle.json changed during replay")
        if _canonical(after["bundle"]["inventory"]) != _canonical(before["bundle"]["inventory"]):
            errors.append("source bundle inventory changed during replay")
        if _canonical(after["bundle"]["requirements"]) != _canonical(
                before["bundle"]["requirements"]):
            errors.append("source bundle requirements changed during replay")
    resources = {}
    for record in requirements["resources"]:
        key = record["key"]
        path = bindings.get(key)
        actual = None
        if path is not None and path.is_file():
            actual = _sha256_file(path)
        resources[key] = actual
        if actual != record["sha256"]:
            errors.append(f"resource bytes changed during replay: {key}")
    return {"source_bundle_sha256_before": before["descriptor_sha256"],
            "source_bundle_sha256_after": (
                after["descriptor_sha256"] if after is not None else None),
            "source_bundle_unchanged": not any(
                item.startswith("source bundle") for item in errors),
            "resources_unchanged": not any(
                item.startswith("resource bytes") for item in errors),
            "resources": resources}, errors


def run_terrain_bundle(bundle_dir: str | Path, *, resources, output: str | Path,
                       root: str | Path | None = None) -> dict:
    from openmotion.bench.terrain_matrix import trial
    from openmotion.runtime import project_root

    destination = Path(output).expanduser()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing run output: {destination}")
    before = _bundle_state(bundle_dir)
    bundle, summary = before["bundle"], before["summary"]
    requirements = bundle["requirements"]
    if not requirements["replayable"]:
        raise BundleError("terrain bundle is explicitly non-replayable: " +
                          "; ".join(requirements["reasons"]))
    bindings = parse_resource_bindings(resources)
    status = _resource_status(requirements["resources"], bindings)
    if not status["ok"]:
        raise BundleError("terrain resources are not ready: " +
                          f"missing={status['missing']}, mismatched={status['mismatched']}, unknown={status['unknown']}")
    # Hash bytes once more immediately before any controller/model construction.
    for record in requirements["resources"]:
        path = bindings[record["key"]]
        if _sha256_file(path) != record["sha256"]:
            raise BundleError(f"resource changed after check: {record['key']}")

    bundle_root = Path(summary["path"]).resolve()
    destination_abs = destination.resolve()
    if destination_abs == bundle_root:
        raise BundleError("new run output must not be the source bundle itself")
    try:
        destination_abs.relative_to(bundle_root)
    except ValueError:
        pass
    else:
        raise BundleError("new run output must not be inside the source bundle")

    evidence_root = summary["evidence_root"]
    manifest = summary["experiment"]["manifest"]
    rows = summary["rows"]
    _verify_source_identity(manifest, project_root(root))

    destination.mkdir(parents=True, exist_ok=False)
    (destination / "runs").mkdir()
    (destination / "traces").mkdir()
    (destination / "models").mkdir()

    new_rows: list[dict] = []
    executed: list[str] = []
    failure = None
    failed_id = None
    current_id = None
    try:
        for expected in sorted(rows, key=lambda row: row["id"]):
            current_id = expected["id"]
            job = (expected["robot"], expected["method"], expected["terrain"],
                   expected["seed"], float(expected["duration_requested_s"]),
                   str(destination), float(expected["command_froude"]),
                   expected["body_profile"], expected["preflight_status"],
                   float(expected.get("difficulty", 1.0)))
            context = None
            if expected.get("model_xml") is not None:
                model_record = expected["model_xml"]
                deployment_sha = _require_sha(model_record.get("sha256"),
                                              "model_xml sha256")
                deployment_key = f"terrain:deployment_xml:{deployment_sha[:16]}"
                deploy_path = bindings.get(deployment_key)
                if deploy_path is None:
                    raise BundleError(
                        f"missing bound deployment XML resource {deployment_key}")
                deploy_bytes = deploy_path.read_bytes()
                if _sha256_bytes(deploy_bytes) != deployment_sha:
                    raise BundleError(f"deployment XML changed for {expected['id']}")
                model_xml = deploy_bytes.decode("utf-8")
                model_assets = {}
                for record in _require_list(model_record.get("resources"),
                                            "model resources"):
                    key = _require_str(record.get("key"), "model resource key")
                    bound = bindings.get(key)
                    if bound is None:
                        raise BundleError(f"missing bound model resource {key}")
                    if _sha256_file(bound) != _require_sha(record.get("sha256"),
                                                           "model resource sha256"):
                        raise BundleError(f"model resource changed for {key}")
                    logical_name = _require_str(
                        record.get("original_path"), "model resource original_path")
                    model_assets[logical_name] = bound.read_bytes()
                context = {"expected": expected, "resources": bindings,
                           "model_xml": model_xml, "model_assets": model_assets}
            result = trial(job, replay_context=context)
            new_rows.append(result)
            executed.append(expected["id"])
            if expected.get("status") == "completed":
                if result.get("status") != "completed":
                    raise BundleError(
                        f"replay failed for {expected['id']}: {result.get('error')}")
                expected_trace = _contained_path(
                    evidence_root, expected["trace"], "expected trace")
                actual_trace = destination / result["trace"]
                _verify_trace(expected_trace, actual_trace)
            elif context is not None and result.get("status") != expected.get("status"):
                raise BundleError(
                    f"replayed failure status differs for {expected['id']}: "
                    f"{result.get('status')} vs {expected.get('status')}")
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        failed_id = current_id

    validation = {
        "ok": failure is None,
        "failure": failure,
        "failed_trial": failed_id,
        "partial": failure is not None,
        "expected_trials": len(rows),
        "executed_trials": executed,
        "executed": len(executed),
        "completed": sum(row.get("status") == "completed" for row in new_rows),
        "successful": sum(row.get("success") is True for row in new_rows),
        "timing_semantics": (
            "wall_s, mean_control_ms and p95_control_ms are new measurements; "
            "they are never required to equal the source and are never rewritten."),
    }
    revalidation, revalidation_errors = _revalidate_after_run(
        bundle_dir, before, bindings, requirements)
    validation.update(revalidation)
    if failure is None and revalidation_errors:
        failure = "; ".join(revalidation_errors)
        validation["ok"] = False
        validation["partial"] = True
        validation["failure"] = failure
    status_text = "completed" if failure is None else "validation_failed"
    _write_replay_evidence(destination, before, new_rows, status_text, validation)

    if failure is None:
        try:
            load_experiment(destination)
        except Exception as error:
            failure = (f"replay evidence is not terrain-matrix-v4 compatible: "
                       f"{type(error).__name__}: {error}")
            validation["ok"] = False
            validation["partial"] = True
            validation["failure"] = failure
            _write_replay_evidence(destination, before, new_rows,
                                   "validation_failed", validation)

    if failure is not None:
        raise BundleError(
            f"terrain replay validation failed; partial evidence retained at "
            f"{destination}: {failure}")
    return {"output": str(destination), "status": "completed", "ok": True,
            "requests": len(new_rows),
            "completed": validation["completed"],
            "success": validation["successful"],
            "resources": {record["key"]: record["sha256"]
                          for record in requirements["resources"]},
            "replay_validation": validation}
