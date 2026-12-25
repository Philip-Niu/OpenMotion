"""Schema-3 bundles for public body/controller/task contribution experiments.

Schema-2 experiment records are the canonical run evidence. A schema-3 bundle
adds a portable replay description: captured descriptor/plugin bytes, flattened
MJCF and its exact resource inventory. Meshes, textures and policy weights are
external requirements unless they are small XML code files; they are never
silently redistributed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from openmotion import bodies as bodies_module
from openmotion.bench.compare import CompareError, load_experiment
from openmotion.bodies import BodyDescriptor, validate_body_descriptor
from openmotion.bundles import (
    BUNDLE_SCHEMA, BundleError, _canonical, _contained_path, _imports_from_source,
    _inventory, _load_strict_json, _require_list, _require_mapping, _require_sha,
    _require_str, _safe_relpath, _sha256_file, _source_hashes, _verify_inventory,
    _versions, parse_model_bindings,
)
from openmotion.model_assets import assets_from_bindings

CONTRIBUTION_BUNDLE_SCHEMA_VERSION = 3
_EXPERIMENT_SCHEMA = "experiment-v2"
_EVIDENCE_SCHEMA = "openmotion-experiment-evidence-v1"
_MAX_XML_CODE_BYTES = 4 * 1024 * 1024
_TOP_LEVEL_KEYS = {
    "schema", "schema_version", "created_utc", "experiment", "config", "replay",
    "source_experiment", "evidence", "plugins", "bodies", "external_resources",
    "runtime", "inventory", "limitations",
}
_PLUGIN_KEYS = {
    "declared_path", "original_path", "sha256", "bundled_path", "imports",
    "registered_controllers", "registered_tasks", "task_registrations",
    "source_match_at_export",
}
_BODY_KEYS = {
    "id", "descriptor_id", "declared_path", "original_resolved_path",
    "descriptor_sha256", "canonical_sha256", "contract", "contract_sha256",
    "capture", "model_xml_sha256", "model_raw_sha256", "source_scene",
    "source_sha256", "evidence", "resources",
}
_REQUIREMENT_KEYS = {
    "robot", "key", "role", "original_path", "sha256", "size",
    "packaged", "packaged_path",
}
_CONTROLLER_REQUIREMENT_KEYS = {
    "controller", "key", "role", "original_path", "sha256", "size",
}
_LIMITATIONS = [
    "This bundle preserves the original schema-2 evidence bytes but does not authenticate the exporter.",
    "Only the declared single-file plugins are packaged; their imports, sibling modules, native libraries and data are not inferred.",
    "MJCF mesh, texture and other binary assets are external requirements and are not redistributed by default.",
    "Small MJCF XML code resources are packaged when present; otherwise their deterministic derivation identity is recorded.",
    "bundle-check is offline: it never imports or executes a plugin.",
    "Controller and task plugins are ordinary Python code and are not sandboxed during bundle-run.",
]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value) or "item"


def _bad_constant(token: str):
    raise BundleError(f"non-finite JSON constant {token!r}")


def _no_dupes(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BundleError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _strict_bytes_json(data: bytes, what: str) -> Any:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BundleError(f"{what} must be UTF-8") from error
    try:
        return json.loads(text, parse_constant=_bad_constant,
                          object_pairs_hook=_no_dupes)
    except BundleError:
        raise
    except json.JSONDecodeError as error:
        raise BundleError(f"invalid JSON in {what}: {error}") from error


def _copy_exact(source: Path, destination: Path, what: str) -> str:
    if source.is_symlink():
        raise BundleError(f"{what} is a symlink: {source}")
    if not source.is_file():
        raise BundleError(f"{what} is missing: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, destination.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    return _sha256_file(destination)


def _manifest_evidence_path(manifest: Mapping[str, Any], key: str) -> str:
    evidence = _require_mapping(manifest.get("evidence"), "manifest.evidence")
    return _safe_relpath(evidence.get(key), f"manifest.evidence.{key}")


def _verify_contract(entry: Mapping[str, Any], where: str) -> None:
    contract = _require_mapping(entry.get("contract"), f"{where}.contract")
    digest = _require_sha(entry.get("contract_sha256"), f"{where}.contract_sha256")
    if _sha(_canonical(contract).encode("utf-8")) != digest:
        raise BundleError(f"{where}.contract_sha256 does not match its contract")


def _load_run_for_export(run: Path) -> dict:
    if run.is_symlink():
        raise BundleError(f"source run must not be a symlink: {run}")
    if not run.is_dir():
        raise BundleError(f"source run does not exist: {run}")
    try:
        experiment = load_experiment(run)
    except CompareError as error:
        raise BundleError(f"experiment validation failed: {error}") from error
    if experiment["schema"] != _EXPERIMENT_SCHEMA:
        raise BundleError(
            f"contribution bundles require {_EXPERIMENT_SCHEMA} evidence, "
            f"got {experiment['schema']!r}")
    return experiment


def _copy_evidence_files(run: Path, staging: Path, manifest: Mapping[str, Any],
                         rows: list[Mapping[str, Any]]) -> dict:
    evidence_dir = staging / "evidence"
    evidence_dir.mkdir()
    copied: set[str] = set()

    def copy(relative: str, what: str) -> None:
        relative = _safe_relpath(relative, what)
        if relative in copied:
            return
        source = _contained_path(run, relative, what)
        _copy_exact(source, _contained_path(staging, f"evidence/{relative}", what), what)
        copied.add(relative)

    for name in ("manifest.json", "runs.jsonl", "summary.json"):
        copy(name, name)
    summary_csv = (run / "summary.csv").is_file()
    if summary_csv:
        copy("summary.csv", "summary.csv")

    trace_records: list[dict] = []
    for row in rows:
        trace = row.get("trace")
        if trace is None:
            continue
        relative = _safe_relpath(trace, "runs.jsonl trace")
        copy(relative, "trace")
        trace_records.append({
            "robot": row["robot"], "controller": row["controller"], "seed": row["seed"],
            "path": f"evidence/{relative}",
            "sha256": _sha256_file(_contained_path(staging, f"evidence/{relative}", "trace")),
        })

    index_path = _manifest_evidence_path(manifest, "index_path")
    copy(index_path, "evidence index")
    index = _require_mapping(_strict_bytes_json(
        _contained_path(run, index_path, "evidence index").read_bytes(),
        "evidence index"), "evidence index")
    if index.get("schema") != _EVIDENCE_SCHEMA:
        raise BundleError("unsupported nested evidence index schema")
    for robot in sorted(_require_mapping(index.get("bodies"), "evidence bodies")):
        record = _require_mapping(index["bodies"][robot], f"evidence body {robot}")
        descriptor = _require_mapping(record.get("descriptor"), f"evidence body {robot} descriptor")
        model = _require_mapping(record.get("model"), f"evidence body {robot} model")
        copy(_require_str(descriptor.get("evidence_path"), "descriptor evidence path"),
             "descriptor evidence")
        for field in ("xml_evidence_path", "resources_evidence_path", "capture_evidence_path"):
            copy(_require_str(model.get(field), f"model {field}"), "model evidence")
    for entry in _require_list(index.get("plugins"), "evidence plugins"):
        entry = _require_mapping(entry, "evidence plugin")
        copy(_require_str(entry.get("evidence_path"), "plugin evidence path"), "plugin evidence")

    return {
        "directory": "evidence",
        "manifest": "evidence/manifest.json",
        "runs": "evidence/runs.jsonl",
        "summary": "evidence/summary.json",
        "summary_csv": "evidence/summary.csv" if summary_csv else None,
        "traces": trace_records,
    }


def _package_xml_resources(staging: Path, robot_id: str,
                           resources: list[Mapping[str, Any]]) -> dict[str, str]:
    packaged: dict[str, str] = {}
    for resource in resources:
        if resource.get("role") != "xml":
            continue
        source = Path(str(resource["original_path"])).expanduser()
        if (source.is_symlink() or not source.is_file()
                or source.stat().st_size > _MAX_XML_CODE_BYTES):
            continue
        digest = _sha256_file(source)
        if digest != resource["sha256"]:
            raise BundleError(
                f"XML source bytes changed while exporting robot {robot_id}: {source}")
        relative = f"model_sources/xml/{digest}.xml"
        target = _contained_path(staging, relative, "packaged XML")
        if not target.exists():
            _copy_exact(source, target, "XML source")
        packaged[resource["key"]] = relative
    return packaged


def _plugin_records(manifest: Mapping[str, Any], staging: Path,
                    copied_plugins: dict[str, dict]) -> list[dict]:
    records = _require_list(manifest.get("plugins"), "manifest.plugins")
    config_plugins = list(manifest["config"].get("plugins", []))
    if len(records) != len(config_plugins):
        raise BundleError("manifest plugin records do not match config declarations")
    result = []
    for index, record in enumerate(records):
        record = _require_mapping(record, f"manifest.plugins[{index}]")
        declared = _require_str(record.get("declared_path"), "plugin declared_path")
        if declared != config_plugins[index]:
            raise BundleError("manifest plugin order disagrees with config declarations")
        digest = _require_sha(record.get("sha256"), "plugin sha256")
        relative = _safe_relpath(record.get("evidence_path"), "plugin evidence_path")
        if relative not in copied_plugins:
            source = _contained_path(staging, f"evidence/{relative}", "plugin evidence")
            if not source.is_file() or _sha256_file(source) != digest:
                raise BundleError(f"plugin evidence hash mismatch: {relative}")
            copied_plugins[relative] = {
                "sha256": digest,
                "imports": _imports_from_source(source.read_bytes(), relative),
            }
        diagnostics = copied_plugins[relative]
        if diagnostics["sha256"] != digest:
            raise BundleError("duplicate plugin evidence has conflicting hashes")
        result.append({
            "declared_path": declared,
            "original_path": _require_str(record.get("path"), "plugin original path"),
            "sha256": digest,
            "bundled_path": f"evidence/{relative}",
            "imports": list(diagnostics["imports"]),
            "registered_controllers": list(record.get("registered_controllers", [])),
            "registered_tasks": list(record.get("registered_tasks", [])),
            "task_registrations": copy.deepcopy(record.get("task_registrations", [])),
            "source_match_at_export": True,
        })
    return result


def _validate_resource(resource: Mapping[str, Any], where: str) -> None:
    if set(resource) != {"key", "role", "original_path", "sha256", "size"}:
        raise BundleError(f"{where} has an unexpected field set")
    _require_str(resource.get("key"), f"{where}.key")
    if resource.get("role") not in {"xml", "asset"}:
        raise BundleError(f"{where}.role is unsupported")
    _require_str(resource.get("original_path"), f"{where}.original_path")
    _require_sha(resource.get("sha256"), f"{where}.sha256")
    if type(resource.get("size")) is not int or resource["size"] < 0:
        raise BundleError(f"{where}.size must be a non-negative integer")


def _validate_controller_resource(resource: Mapping[str, Any], where: str) -> None:
    if set(resource) != _CONTROLLER_REQUIREMENT_KEYS:
        raise BundleError(f"{where} has an unexpected field set")
    _require_str(resource.get("controller"), f"{where}.controller")
    _require_str(resource.get("key"), f"{where}.key")
    _require_str(resource.get("role"), f"{where}.role")
    _require_str(resource.get("original_path"), f"{where}.original_path")
    _require_sha(resource.get("sha256"), f"{where}.sha256")
    if type(resource.get("size")) is not int or resource["size"] < 0:
        raise BundleError(f"{where}.size must be a non-negative integer")


def _controller_records(experiment: Mapping[str, Any]) -> list[dict]:
    """Collect explicit external files declared by controllers in frozen rows.

    Resource keys are local to a controller. The same local key may name
    different files for two controller variants; bundle bindings disambiguate
    them with ``CONTROLLER:KEY`` when needed.
    """
    by_controller: dict[str, list[dict]] = {}
    for index, row_value in enumerate(experiment["rows"]):
        row = _require_mapping(row_value, f"runs row {index}")
        controller = _require_str(row.get("controller"), f"runs row {index}.controller")
        declared = row.get("controller_resources", [])
        if declared is None:
            declared = []
        if not isinstance(declared, list):
            raise BundleError(f"runs row {index}.controller_resources must be a list")
        items = []
        local_seen: dict[str, str] = {}
        for position, resource_value in enumerate(declared):
            resource = _require_mapping(
                resource_value, f"runs row {index}.controller_resources[{position}]")
            item = {"controller": controller, **copy.deepcopy(dict(resource))}
            _validate_controller_resource(
                item, f"controller {controller} resources[{position}]")
            identity = _canonical(item)
            previous = local_seen.get(item["key"])
            if previous is not None and previous != identity:
                raise BundleError(
                    f"controller {controller!r} declares conflicting resource key {item['key']!r}")
            local_seen[item["key"]] = identity
            items.append(item)
        if controller in by_controller and _canonical(by_controller[controller]) != _canonical(items):
            raise BundleError(
                f"controller {controller!r} resource declarations disagree between runs")
        by_controller[controller] = items
    result = []
    seen: set[str] = set()
    for controller in sorted(by_controller):
        for item in by_controller[controller]:
            identity = _canonical(item)
            if identity in seen:
                continue
            seen.add(identity)
            result.append(copy.deepcopy(item))
    return result


def _body_records(experiment: Mapping[str, Any], staging: Path) -> tuple[list[dict], list[dict]]:
    manifest = experiment["manifest"]
    entries = _require_list(manifest.get("bodies"), "manifest.bodies")
    config_robots = {entry["id"]: entry for entry in manifest["config"]["robots"]}
    evidence_bodies = _require_mapping(
        _require_mapping(manifest.get("evidence"), "manifest.evidence").get("bodies"),
        "manifest.evidence.bodies")
    result = []
    all_resources = []
    for entry_value in entries:
        entry = _require_mapping(entry_value, "manifest body")
        robot_id = _require_str(entry.get("id"), "body.id")
        if robot_id in {item["id"] for item in result}:
            raise BundleError(f"duplicate robot body {robot_id!r}")
        _verify_contract(entry, f"body {robot_id}")
        reference = _require_mapping(evidence_bodies.get(robot_id),
                                     f"evidence body {robot_id}")
        descriptor = _require_mapping(reference.get("descriptor"), "descriptor evidence")
        model = _require_mapping(reference.get("model"), "model evidence")
        capture = _require_mapping(entry.get("capture"), "body capture")
        resources_path = _contained_path(
            staging, f"evidence/{model['resources_evidence_path']}", "resources path")
        resources = _require_list(_strict_bytes_json(
            resources_path.read_bytes(), "resources.json"), "resources.json")
        for index, resource in enumerate(resources):
            _validate_resource(resource, f"body {robot_id} resources[{index}]")
        if _canonical(capture.get("resources")) != _canonical(resources):
            raise BundleError(f"body {robot_id} capture resources disagree with resources.json")
        packaged = _package_xml_resources(staging, robot_id, resources)
        requirements = []
        for resource in resources:
            item = {
                "robot": robot_id,
                "key": resource["key"],
                "role": resource["role"],
                "original_path": resource["original_path"],
                "sha256": resource["sha256"],
                "size": resource["size"],
                "packaged": resource["key"] in packaged,
                "packaged_path": packaged.get(resource["key"]),
            }
            requirements.append(item)
            all_resources.append(item)
        if descriptor.get("sha256") != entry.get("raw_sha256"):
            raise BundleError(f"body {robot_id} descriptor evidence hash disagrees")
        if model.get("xml_sha256") != entry["contract"].get("model_xml_sha256"):
            raise BundleError(f"body {robot_id} model evidence hash disagrees")
        result.append({
            "id": robot_id,
            "descriptor_id": _require_str(entry.get("descriptor_id"), "body.descriptor_id"),
            "declared_path": _require_str(entry.get("declared_path"), "body.declared_path"),
            "original_resolved_path": _require_str(entry.get("resolved_path"),
                                                   "body.resolved_path"),
            "descriptor_sha256": _require_sha(entry.get("raw_sha256"), "body.raw_sha256"),
            "canonical_sha256": _require_sha(entry.get("canonical_sha256"),
                                             "body.canonical_sha256"),
            "contract": copy.deepcopy(entry["contract"]),
            "contract_sha256": entry["contract_sha256"],
            "capture": copy.deepcopy(capture),
            "model_xml_sha256": _require_sha(model.get("xml_sha256"), "model xml hash"),
            "model_raw_sha256": _require_sha(entry["contract"].get("model_raw_sha256"),
                                             "body model raw hash"),
            "source_scene": _require_str(model.get("source_scene"), "model source_scene"),
            "source_sha256": _require_sha(model.get("source_sha256"), "model source hash"),
            "evidence": {
                "descriptor": {
                    "declared_path": descriptor.get("declared_path"),
                    "original_resolved_path": descriptor.get("resolved_path"),
                    "sha256": descriptor.get("sha256"),
                    "evidence_path": f"evidence/{descriptor['evidence_path']}",
                },
                "model": {
                    "xml_path": f"evidence/{model['xml_evidence_path']}",
                    "resources_path": f"evidence/{model['resources_evidence_path']}",
                    "capture_path": f"evidence/{model['capture_evidence_path']}",
                },
            },
            "resources": requirements,
        })
        if config_robots[robot_id].get("body") != result[-1]["declared_path"]:
            raise BundleError(f"body {robot_id} path disagrees with the frozen config")
    if set(config_robots) != {item["id"] for item in result}:
        raise BundleError("bundle bodies do not cover the config robots")
    return result, all_resources


def _external_resources(resources: list[Mapping[str, Any]],
                        controller_resources: list[Mapping[str, Any]] = ()) -> dict:
    result = {
        "model_assets_packaged": False,
        "policy_weights_packaged": False,
        "plugins_packaged": True,
        "resources": [copy.deepcopy(dict(item)) for item in resources],
        "notes": [
            "Bind exact external requirement keys with --resource KEY=PATH.",
            "--model ROBOT_ID=PATH may bind a body's original source scene when its SHA-256 and size match.",
            "Binary meshes, textures and policy weights are not packaged by default.",
            "Packaged XML entries are model code retained for deterministic derivation, not binary assets.",
        ],
    }
    if controller_resources:
        result["controller_resources"] = [
            copy.deepcopy(dict(item)) for item in controller_resources]
        result["notes"].append(
            "Controller resource declarations are verified as exact external-file bindings.")
        result["notes"].append(
            "When two controllers use the same local resource key, bind them as CONTROLLER:KEY=PATH.")
    return result


def export_contribution_bundle(run: str | Path, output: str | Path,
                               *, root: str | Path | None = None) -> dict:
    """Export schema-2 contribution evidence as a schema-3 portable bundle."""
    del root  # retained for the common bundle-export API
    run_path = Path(run).expanduser().resolve()
    experiment = _load_run_for_export(run_path)
    manifest = experiment["manifest"]
    destination = Path(output).expanduser()
    if destination.is_symlink():
        raise BundleError(f"bundle output must not be a symlink: {destination}")
    destination_abs = destination.resolve()
    try:
        destination_abs.relative_to(run_path)
    except ValueError:
        pass
    else:
        raise BundleError("bundle output must not be inside the source experiment")
    if destination_abs.exists():
        if not destination_abs.is_dir():
            raise FileExistsError(f"bundle output is not a directory: {destination}")
        if any(destination_abs.iterdir()):
            raise FileExistsError(f"refusing to overwrite non-empty output: {destination}")
    destination_abs.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination_abs.name}.tmp-",
                                    dir=destination_abs.parent))
    try:
        evidence = _copy_evidence_files(run_path, staging, manifest, experiment["rows"])
        plugins = _plugin_records(manifest, staging, {})
        bodies, resources = _body_records(experiment, staging)
        controller_resources = _controller_records(experiment)
        bundle = {
            "schema": BUNDLE_SCHEMA,
            "schema_version": CONTRIBUTION_BUNDLE_SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "experiment": {
                "id": run_path.name,
                "schema": _EXPERIMENT_SCHEMA,
                "metrics_version": experiment["metrics_version"],
                "created_utc": manifest.get("created_utc"),
                "config_sha256": manifest.get("config_sha256"),
            },
            "config": copy.deepcopy(manifest["config"]),
            "replay": {
                "plugins": "captured evidence bytes",
                "bodies": "captured descriptor + flattened XML + exact resource bindings",
                "descriptor_validation": "original descriptor bytes revalidated offline",
                "external_assets": "explicit resource keys; model source-scene alias supported",
            },
            "source_experiment": _source_hashes(
                run_path, bool(evidence["summary_csv"])),
            "evidence": evidence,
            "plugins": plugins,
            "bodies": bodies,
            "external_resources": _external_resources(resources, controller_resources),
            "runtime": {
                "export_versions": _versions(),
                "original_versions": manifest.get("versions"),
            },
            "inventory": _inventory(staging),
            "limitations": list(_LIMITATIONS),
        }
        (staging / "bundle.json").write_text(
            json.dumps(bundle, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8")
        _load_and_check(staging)
        if destination_abs.exists():
            destination_abs.rmdir()
        staging.rename(destination_abs)
        return read_contribution_bundle(destination_abs)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _validate_shape(bundle: Mapping[str, Any]) -> None:
    if set(bundle) != _TOP_LEVEL_KEYS:
        missing = sorted(_TOP_LEVEL_KEYS - set(bundle))
        extra = sorted(set(bundle) - _TOP_LEVEL_KEYS)
        raise BundleError(f"bundle.json keys are invalid: missing={missing}, extra={extra}")
    if bundle.get("schema") != BUNDLE_SCHEMA:
        raise BundleError(f"unsupported bundle schema {bundle.get('schema')!r}")
    if bundle.get("schema_version") != CONTRIBUTION_BUNDLE_SCHEMA_VERSION:
        raise BundleError(f"unsupported contribution bundle version {bundle.get('schema_version')!r}")
    _require_str(bundle.get("created_utc"), "bundle.created_utc")
    experiment = _require_mapping(bundle.get("experiment"), "bundle.experiment")
    if experiment.get("schema") != _EXPERIMENT_SCHEMA:
        raise BundleError("contribution bundle must wrap experiment-v2 evidence")
    _require_mapping(bundle.get("config"), "bundle.config")
    _require_mapping(bundle.get("replay"), "bundle.replay")
    _require_mapping(bundle.get("source_experiment"), "bundle.source_experiment")
    _require_mapping(bundle.get("evidence"), "bundle.evidence")
    _require_list(bundle.get("plugins"), "bundle.plugins")
    _require_list(bundle.get("bodies"), "bundle.bodies")
    _require_mapping(bundle.get("external_resources"), "bundle.external_resources")
    _require_mapping(bundle.get("runtime"), "bundle.runtime")
    _require_list(bundle.get("inventory"), "bundle.inventory")
    limitations = _require_list(bundle.get("limitations"), "bundle.limitations")
    if any(not isinstance(item, str) for item in limitations):
        raise BundleError("bundle.limitations must be strings")


def _validate_evidence_record(bundle: Mapping[str, Any], bundle_root: Path,
                              experiment: Mapping[str, Any]) -> None:
    evidence = _require_mapping(bundle["evidence"], "bundle.evidence")
    if evidence.get("directory") != "evidence":
        raise BundleError("evidence.directory must be 'evidence'")
    for key, expected in (("manifest", "evidence/manifest.json"),
                          ("runs", "evidence/runs.jsonl"),
                          ("summary", "evidence/summary.json")):
        if evidence.get(key) != expected:
            raise BundleError(f"evidence.{key} must be {expected}")
    if evidence.get("summary_csv") not in (None, "evidence/summary.csv"):
        raise BundleError("evidence.summary_csv is invalid")
    expected_hashes = {
        "manifest_sha256": _sha256_file(bundle_root / "evidence/manifest.json"),
        "runs_sha256": _sha256_file(bundle_root / "evidence/runs.jsonl"),
        "summary_sha256": _sha256_file(bundle_root / "evidence/summary.json"),
        "summary_csv_sha256": (_sha256_file(bundle_root / "evidence/summary.csv")
                               if evidence.get("summary_csv") else None),
    }
    if _canonical(bundle["source_experiment"]) != _canonical(expected_hashes):
        raise BundleError("source_experiment hashes do not match packaged evidence")
    expected_traces = []
    for row in experiment["rows"]:
        trace = row.get("trace")
        if trace is None:
            continue
        relative = _safe_relpath(trace, "evidence trace")
        expected_traces.append({
            "robot": row["robot"], "controller": row["controller"], "seed": row["seed"],
            "path": f"evidence/{relative}",
            "sha256": _sha256_file(_contained_path(
                bundle_root / "evidence", relative, "evidence trace")),
        })
    if _canonical(evidence.get("traces")) != _canonical(expected_traces):
        raise BundleError("evidence trace records are inconsistent")


def _validate_plugins(bundle: Mapping[str, Any], bundle_root: Path,
                      manifest: Mapping[str, Any]) -> None:
    config_plugins = list(bundle["config"].get("plugins", []))
    plugins = _require_list(bundle["plugins"], "bundle.plugins")
    manifest_plugins = _require_list(manifest.get("plugins"), "manifest.plugins")
    if not (len(plugins) == len(config_plugins) == len(manifest_plugins)):
        raise BundleError("bundle, config and evidence plugin counts disagree")
    evidence_index = _require_mapping(_strict_bytes_json(_contained_path(
        bundle_root, f"evidence/{_manifest_evidence_path(manifest, 'index_path')}",
        "evidence index").read_bytes(), "evidence index"), "evidence index")
    evidence_by_hash = {}
    for entry in _require_list(evidence_index.get("plugins"), "evidence plugins"):
        entry = _require_mapping(entry, "evidence plugin")
        evidence_by_hash[entry["sha256"]] = entry
    seen_paths = set()
    for index, plugin in enumerate(plugins):
        plugin = _require_mapping(plugin, f"plugins[{index}]")
        if set(plugin) != _PLUGIN_KEYS:
            raise BundleError(f"plugins[{index}] has an unexpected field set")
        declared = _require_str(plugin.get("declared_path"), "plugin declared_path")
        if declared != config_plugins[index]:
            raise BundleError(f"plugins[{index}] disagrees with the config declaration")
        manifest_record = _require_mapping(manifest_plugins[index], "manifest plugin")
        if manifest_record.get("declared_path") != declared:
            raise BundleError(f"plugins[{index}] path disagrees with evidence manifest")
        digest = _require_sha(plugin.get("sha256"), "plugin sha256")
        if manifest_record.get("sha256") != digest:
            raise BundleError(f"plugins[{index}] hash disagrees with evidence manifest")
        for field in ("registered_controllers", "registered_tasks", "task_registrations"):
            values = plugin.get(field)
            if not isinstance(values, list):
                raise BundleError(f"plugins[{index}].{field} must be a list")
            if values != manifest_record.get(field, []):
                raise BundleError(f"plugins[{index}].{field} disagrees with evidence manifest")
        relative = _safe_relpath(plugin.get("bundled_path"), "plugin bundled_path")
        if not relative.startswith("evidence/"):
            raise BundleError("plugin bundled_path must be under evidence/")
        if relative in seen_paths:
            raise BundleError("duplicate bundled plugin path")
        seen_paths.add(relative)
        path = _contained_path(bundle_root, relative, "bundled plugin")
        if _sha256_file(path) != digest:
            raise BundleError(f"bundled plugin checksum mismatch: {relative}")
        if plugin.get("imports") != _imports_from_source(path.read_bytes(), relative):
            raise BundleError(f"plugin import inventory mismatch: {relative}")
        evidence = evidence_by_hash.get(digest)
        if evidence is None or evidence.get("evidence_path") != relative[len("evidence/"):]:
            raise BundleError("bundled plugin bytes are absent from nested evidence")
        if plugin.get("source_match_at_export") is not True:
            raise BundleError("plugin source verification marker is missing")


def _expected_resources(resources: list[Mapping[str, Any]], robot_id: str,
                        files: Mapping[str, Mapping[str, Any]]) -> list[dict]:
    result = []
    for item in resources:
        item = _require_mapping(item, "body resource")
        packaged = files.get(item["key"])
        result.append({"robot": robot_id, **copy.deepcopy(dict(item)),
                       "packaged": packaged is not None,
                       "packaged_path": packaged["path"] if packaged else None})
    return result


def _validate_bodies(bundle: Mapping[str, Any], bundle_root: Path,
                     manifest: Mapping[str, Any]) -> tuple[dict[str, dict], list[dict]]:
    bodies = _require_list(bundle["bodies"], "bundle.bodies")
    manifest_bodies = _require_list(manifest.get("bodies"), "manifest.bodies")
    if len(bodies) != len(manifest_bodies):
        raise BundleError("bundle bodies do not match evidence bodies")
    by_id = {item.get("id"): item for item in bodies if isinstance(item, dict)}
    if len(by_id) != len(bodies):
        raise BundleError("bundle bodies contain duplicate ids")
    result = {}
    all_resources = []
    for manifest_entry in manifest_bodies:
        manifest_entry = _require_mapping(manifest_entry, "manifest body")
        robot_id = manifest_entry["id"]
        body = _require_mapping(by_id.get(robot_id), f"bundle body {robot_id}")
        if set(body) != _BODY_KEYS:
            raise BundleError(f"bundle body {robot_id} has an unexpected field set")
        if _canonical(body.get("contract")) != _canonical(manifest_entry.get("contract")):
            raise BundleError(f"bundle body {robot_id} contract disagrees with evidence")
        if body.get("contract_sha256") != manifest_entry.get("contract_sha256"):
            raise BundleError(f"bundle body {robot_id} contract hash disagrees")
        for field, source_field in (
                ("descriptor_id", "descriptor_id"), ("declared_path", "declared_path"),
                ("original_resolved_path", "resolved_path"),
                ("descriptor_sha256", "raw_sha256"),
                ("canonical_sha256", "canonical_sha256"),
                ("model_raw_sha256", "contract")):
            expected = (manifest_entry["contract"].get("model_raw_sha256")
                        if source_field == "contract" else manifest_entry.get(source_field))
            if body.get(field) != expected:
                raise BundleError(f"bundle body {robot_id}.{field} disagrees with evidence")
        if body["model_xml_sha256"] != manifest_entry["contract"].get("model_xml_sha256"):
            raise BundleError(f"bundle body {robot_id} model XML hash disagrees")
        if _canonical(body.get("capture")) != _canonical(manifest_entry.get("capture")):
            raise BundleError(f"bundle body {robot_id} capture disagrees with evidence")
        evidence = _require_mapping(body.get("evidence"), f"body {robot_id} evidence")
        descriptor = _require_mapping(evidence.get("descriptor"), "descriptor evidence")
        model = _require_mapping(evidence.get("model"), "model evidence")
        descriptor_path = _contained_path(bundle_root, descriptor.get("evidence_path"),
                                          "descriptor evidence")
        if _sha256_file(descriptor_path) != body["descriptor_sha256"]:
            raise BundleError(f"body {robot_id} descriptor bytes are tampered")
        resources = _require_list(_strict_bytes_json(_contained_path(
            bundle_root, model.get("resources_path"), "resources evidence").read_bytes(),
            "resources.json"), "resources.json")
        for index, resource in enumerate(resources):
            _validate_resource(resource, f"body {robot_id} resources[{index}]")
        capture = _require_mapping(body["capture"], "body capture")
        if _canonical(resources) != _canonical(capture.get("resources")):
            raise BundleError(f"body {robot_id} resource inventory is inconsistent")
        xml_path = _contained_path(bundle_root, model.get("xml_path"), "model XML evidence")
        if _sha256_file(xml_path) != body["model_xml_sha256"]:
            raise BundleError(f"body {robot_id} model XML is tampered")
        if capture.get("xml_sha256") != body["model_xml_sha256"]:
            raise BundleError(f"body {robot_id} capture XML hash disagrees")
        if capture.get("source_sha256") != body["source_sha256"]:
            raise BundleError(f"body {robot_id} source scene hash disagrees")
        declared_resources = _require_list(body.get("resources"), "body resources")
        packaged_files = {}
        for item in declared_resources:
            item = _require_mapping(item, "bundle resource")
            if set(item) != _REQUIREMENT_KEYS:
                raise BundleError(f"body {robot_id} resource has an unexpected field set")
            packaged = item.get("packaged")
            if type(packaged) is not bool:
                raise BundleError("resource.packaged must be boolean")
            if packaged:
                relative = _safe_relpath(item.get("packaged_path"), "resource packaged_path")
                if not relative.startswith("model_sources/xml/"):
                    raise BundleError("packaged XML must be under model_sources/xml/")
                path = _contained_path(bundle_root, relative, "packaged XML")
                if _sha256_file(path) != item["sha256"]:
                    raise BundleError("packaged XML checksum mismatch")
                if path.stat().st_size != item["size"]:
                    raise BundleError("packaged XML size mismatch")
                packaged_files[item["key"]] = {"path": relative}
            elif item.get("packaged_path") is not None:
                raise BundleError("unpackaged resource must have null packaged_path")
        expected = _expected_resources(resources, robot_id, packaged_files)
        if _canonical(declared_resources) != _canonical(expected):
            raise BundleError(f"body {robot_id} external resource requirements are inconsistent")
        all_resources.extend(copy.deepcopy(dict(item)) for item in declared_resources)
        result[robot_id] = {**body, "_bundle_root": str(bundle_root)}
    if set(by_id) != set(result):
        raise BundleError("bundle bodies do not cover the evidence robots")
    return result, all_resources


def _load_and_check(bundle_dir: str | Path) -> tuple[dict, dict, dict, dict]:
    root = Path(bundle_dir).expanduser()
    if root.is_symlink():
        raise BundleError(f"bundle directory must not be a symlink: {root}")
    root = root.resolve()
    if not root.is_dir():
        raise BundleError(f"bundle directory does not exist: {bundle_dir}")
    bundle_path = root / "bundle.json"
    if bundle_path.is_symlink() or not bundle_path.is_file():
        raise BundleError("bundle.json must be a regular file")
    bundle = _require_mapping(_load_strict_json(bundle_path, "bundle.json"), "bundle.json")
    _validate_shape(bundle)
    _verify_inventory(root, _require_list(bundle["inventory"], "bundle.inventory"))
    evidence_root = root / "evidence"
    try:
        experiment = load_experiment(evidence_root)
    except CompareError as error:
        raise BundleError(f"nested evidence is invalid: {error}") from error
    if experiment["schema"] != _EXPERIMENT_SCHEMA:
        raise BundleError("nested evidence is not experiment-v2")
    manifest = experiment["manifest"]
    if _canonical(bundle["config"]) != _canonical(manifest["config"]):
        raise BundleError("bundle config disagrees with nested evidence")
    _validate_evidence_record(bundle, root, experiment)
    _validate_plugins(bundle, root, manifest)
    bodies, resources = _validate_bodies(bundle, root, manifest)
    controller_resources = _controller_records(experiment)
    expected_external = _external_resources(resources, controller_resources)
    if _canonical(bundle["external_resources"]) != _canonical(expected_external):
        raise BundleError("external_resources disagrees with bundled requirements")
    summary = {
        "path": str(root),
        "bundle_schema_version": CONTRIBUTION_BUNDLE_SCHEMA_VERSION,
        "experiment": bundle["experiment"],
        "files_checked": len(bundle["inventory"]),
        "plugins": [item["declared_path"] for item in bundle["plugins"]],
        "models": [item["id"] for item in bundle["bodies"]],
        "resources": len(resources) + len(controller_resources),
        "controller_resources": len(controller_resources),
    }
    return bundle, summary, experiment, bodies


def read_contribution_bundle(bundle_dir: str | Path) -> dict:
    """Read integrity metadata without resolving external bindings."""
    bundle, _, _, _ = _load_and_check(bundle_dir)
    return bundle


def _parse_resource_bindings(values: Iterable[str] | None) -> dict[str, Path]:
    result = {}
    for value in values or []:
        if not isinstance(value, str) or "=" not in value:
            raise BundleError(f"resource binding must be KEY=PATH, got {value!r}")
        key, text = value.split("=", 1)
        key, text = key.strip(), text.strip()
        if not key or not text:
            raise BundleError(f"resource binding must be KEY=PATH, got {value!r}")
        if key in result:
            raise BundleError(f"duplicate resource binding for key {key!r}")
        path = Path(text).expanduser()
        if path.is_symlink():
            raise BundleError(f"resource binding must not be a symlink: {path}")
        result[key] = path.resolve()
    return result


def _binding_status(path: Path | None, expected_sha: str,
                    expected_size: int) -> tuple[str, str | None, str | None]:
    if path is None:
        return "unbound", None, None
    if not path.is_file():
        return "missing", None, f"binding does not exist: {path}"
    actual = _sha256_file(path)
    if expected_size >= 0 and path.stat().st_size != expected_size:
        return "size_mismatch", actual, "bound file size differs from the original"
    if actual != expected_sha:
        return "sha256_mismatch", actual, "bound bytes differ from the original SHA-256"
    return "verified", actual, None


def _resolve_bindings(bundle: Mapping[str, Any], models: Mapping[str, Path],
                      resources: Mapping[str, Path]) -> dict:
    robots = {item["id"]: item for item in bundle["bodies"]}
    unknown_models = sorted(set(models) - set(robots))
    model_entries = []
    for robot_id, body in robots.items():
        path = models.get(robot_id)
        entry = {
            "robot": robot_id,
            "path": str(path) if path is not None else None,
            "expected_scene_sha256": body["source_sha256"],
            "actual_scene_sha256": None,
            "status": "not_bound",
        }
        if path is not None:
            status, actual, reason = _binding_status(
                path, body["source_sha256"], -1)
            entry["actual_scene_sha256"] = actual
            if status != "verified":
                entry["status"] = "missing" if status == "missing" else "scene_hash_mismatch"
                entry["reason"] = reason or "model source-scene binding is unavailable"
            else:
                entry["status"] = "verified"
        else:
            entry["reason"] = ("optional; bind with --model ROBOT_ID=PATH "
                               "when the source scene is external")
        model_entries.append(entry)

    all_resources = [copy.deepcopy(dict(item))
                     for item in bundle["external_resources"]["resources"]]
    controller_resources = [copy.deepcopy(dict(item)) for item in
                            bundle["external_resources"].get("controller_resources", [])]

    # Resource keys are local to their owner. A bare KEY is accepted only when
    # one declaration uses it; otherwise bindings must use CONTROLLER:KEY or
    # ROBOT:KEY so two controller variants cannot collide.
    references: list[tuple[str, str, Mapping[str, Any]]] = []
    for requirement in all_resources:
        references.append(("body", _require_str(
            requirement.get("robot"), "resource.robot"), requirement))
    for requirement in controller_resources:
        references.append(("controller", _require_str(
            requirement.get("controller"), "controller_resource.controller"), requirement))
    identities: dict[tuple[str, str, str], str] = {}
    bare_identities: dict[str, set[str]] = {}
    for kind, owner, requirement in references:
        key = _require_str(requirement.get("key"), "resource.key")
        identity = _canonical({
            field: requirement.get(field) for field in (
                "role", "original_path", "sha256", "size")
        })
        reference = (kind, owner, key)
        previous = identities.get(reference)
        if previous is not None and previous != identity:
            raise BundleError(
                f"conflicting resource declarations for {owner}:{key}")
        identities[reference] = identity
        bare_identities.setdefault(key, set()).add(identity)

    body_identities: dict[str, str] = {}
    for requirement in all_resources:
        key = _require_str(requirement.get("key"), "resource.key")
        identity = _canonical({
            field: requirement.get(field) for field in (
                "role", "original_path", "sha256", "size")
        })
        previous = body_identities.get(key)
        if previous is not None and previous != identity:
            raise BundleError(f"conflicting resource key {key!r}")
        body_identities[key] = identity

    selected: dict[tuple[str, str, str], str] = {}
    used_bindings: set[str] = set()
    for kind, owner, requirement in references:
        key = _require_str(requirement.get("key"), "resource.key")
        qualified = f"{owner}:{key}"
        has_qualified = qualified in resources
        has_bare = key in resources
        if has_qualified and has_bare and Path(resources[qualified]) != Path(resources[key]):
            raise BundleError(
                f"conflicting resource bindings for {owner}:{key}")
        if has_qualified:
            selected[(kind, owner, key)] = qualified
            used_bindings.add(qualified)
            if has_bare:
                used_bindings.add(key)
        elif has_bare:
            if len(bare_identities[key]) != 1:
                raise BundleError(
                    f"ambiguous resource binding key {key!r}; use CONTROLLER:KEY or ROBOT:KEY")
            selected[(kind, owner, key)] = key
            used_bindings.add(key)
    unknown_resources = sorted(set(resources) - used_bindings)

    entries = []
    effective: dict[str, Path] = {}
    body_by_robot = {item["id"]: item for item in bundle["bodies"]}
    model_ok = {entry["robot"]: entry["status"] for entry in model_entries}
    for requirement in all_resources:
        key = requirement["key"]
        robot_id = requirement["robot"]
        binding_key = selected.get(("body", robot_id, key))
        path = resources.get(binding_key) if binding_key is not None else None
        source_via_model = False
        if path is None and robot_id in models:
            body = body_by_robot[robot_id]
            if (requirement["original_path"] == body["source_scene"]
                    and model_ok.get(robot_id) == "verified"):
                path = models[robot_id]
                source_via_model = True
        status, actual, reason = _binding_status(
            path, requirement["sha256"], requirement["size"])
        if path is None and requirement["packaged"]:
            status = "bundled"
            reason = None
            path = Path(bundle["_bundle_root"]) / requirement["packaged_path"]
        if path is not None and status in {"verified", "bundled"}:
            effective[key] = path
        entries.append({
            "key": key,
            "binding_key": binding_key,
            "robot": robot_id,
            "role": requirement["role"],
            "original_path": requirement["original_path"],
            "expected_sha256": requirement["sha256"],
            "expected_size": requirement["size"],
            "actual_sha256": actual,
            "path": str(path) if path is not None else None,
            "packaged": bool(requirement["packaged"]),
            "packaged_path": requirement["packaged_path"],
            "source": "model" if source_via_model else "resource",
            "status": status,
            "reason": reason,
        })

    controller_entries = []
    controller_effective: dict[str, Path] = {}
    for requirement in controller_resources:
        controller = requirement["controller"]
        key = requirement["key"]
        binding_key = selected.get(("controller", controller, key))
        path = resources.get(binding_key) if binding_key is not None else None
        status, actual, reason = _binding_status(
            path, requirement["sha256"], requirement["size"])
        if path is not None and status == "verified":
            controller_effective[f"{controller}:{key}"] = path
        controller_entries.append({
            "key": key,
            "binding_key": binding_key,
            "controller": controller,
            "role": requirement["role"],
            "original_path": requirement["original_path"],
            "expected_sha256": requirement["sha256"],
            "expected_size": requirement["size"],
            "actual_sha256": actual,
            "path": str(path) if path is not None else None,
            "packaged": False,
            "packaged_path": None,
            "source": "resource",
            "status": status,
            "reason": reason,
        })
    entries.extend(controller_entries)
    missing = [item["key"] for item in entries if item["status"] in {"unbound", "missing"}]
    mismatched = [item["key"] for item in entries
                  if item["status"] in {"sha256_mismatch", "size_mismatch", "symlink"}]
    model_missing = [item["robot"] for item in model_entries if item["status"] == "missing"]
    model_mismatch = [item["robot"] for item in model_entries
                      if entry["status"] == "scene_hash_mismatch"]
    ok = not (unknown_models or unknown_resources or missing or mismatched
              or model_missing or model_mismatch)
    controllers = sorted({controller for plugin in bundle["plugins"]
                          for controller in plugin["registered_controllers"]})
    return {
        "ok": ok,
        "entries": entries,
        "controller_entries": controller_entries,
        "effective": effective,
        "controller_effective": controller_effective,
        "models": model_entries,
        "policies": [],
        "controllers": [{"id": item, "supported": True, "reason": None}
                        for item in controllers],
        "missing_bindings": missing + model_missing,
        "mismatched_bindings": mismatched + model_mismatch,
        "unknown_bindings": unknown_resources + unknown_models,
        "missing_policy_bindings": [],
        "mismatched_policy_bindings": [],
        "unknown_policy_bindings": [],
        "unsupported_policy_storage": [],
        "unsupported_controllers": [],
        "note": "bundle-check verifies offline evidence and exact binding bytes; plugin code is not imported.",
    }


def check_contribution_bundle(bundle_dir: str | Path, *, models: Iterable[str] | None = None,
                              resources: Iterable[str] | None = None,
                              policies: Iterable[str] | None = None) -> dict:
    """Validate a schema-3 bundle and bindings without importing plugin code."""
    if policies:
        raise BundleError("contribution bundles do not accept --policy bindings")
    bundle, summary, _, _ = _load_and_check(bundle_dir)
    root = str(Path(bundle_dir).expanduser().resolve())
    hidden_bundle = {**bundle, "_bundle_root": root}
    resolution = _resolve_bindings(
        hidden_bundle, parse_model_bindings(models), _parse_resource_bindings(resources))
    public_resolution = dict(resolution)
    public_resolution["effective"] = {
        key: str(path) for key, path in resolution["effective"].items()}
    public_resolution["controller_effective"] = {
        key: str(path) for key, path in resolution["controller_effective"].items()}
    return {
        "bundle": summary,
        "integrity": {"ok": True, "errors": []},
        "resources": public_resolution,
        "ready_for_preflight": bool(resolution["ok"]),
        "runtime_dependencies": "unchecked",
        "compiled_model_identity": "unchecked by bundle-check",
        "plugins_executed": False,
    }


def _load_capture(bundle_root: Path, body: Mapping[str, Any]) -> dict:
    model = _require_mapping(body["evidence"]["model"], "body model evidence")
    xml_bytes = _contained_path(bundle_root, model["xml_path"], "model XML").read_bytes()
    try:
        xml = xml_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BundleError("flattened model XML must be UTF-8") from error
    if _sha(xml_bytes) != body["model_xml_sha256"]:
        raise BundleError("flattened model XML hash changed")
    resources = _require_list(_strict_bytes_json(_contained_path(
        bundle_root, model["resources_path"], "resources").read_bytes(),
        "resources.json"), "resources.json")
    capture_meta = _require_mapping(_strict_bytes_json(_contained_path(
        bundle_root, model["capture_path"], "capture metadata").read_bytes(),
        "capture.json"), "capture.json")
    return {
        "schema": capture_meta.get("schema"),
        "source_scene": capture_meta.get("source_scene"),
        "source_sha256": capture_meta.get("source_sha256"),
        "xml": xml,
        "xml_sha256": body["model_xml_sha256"],
        "compiled_semantic_sha256": capture_meta.get("compiled_semantic_sha256"),
        "native_verification": copy.deepcopy(capture_meta.get("native_verification")),
        "resources": resources,
    }


def _descriptor_from_evidence(raw: bytes, body: Mapping[str, Any]) -> BodyDescriptor:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BundleError("body descriptor must be UTF-8") from error
    loader = getattr(bodies_module, "_UniqueKeyLoader", yaml.SafeLoader)
    try:
        data = yaml.load(text, Loader=loader)
    except yaml.YAMLError as error:
        raise BundleError(f"cannot parse bundled descriptor: {error}") from error
    data = _require_mapping(data, "bundled descriptor")
    model_decl = _require_mapping(data.get("model"), "descriptor.model")
    model_sha = (model_decl.get("sha256")
                 if "sha256" in model_decl else None)
    if model_sha is not None:
        model_sha = _require_sha(model_sha, "descriptor.model.sha256")
        for field in ("model_raw_sha256", "source_sha256"):
            expected = _require_sha(body.get(field), f"body {field}")
            if model_sha != expected:
                raise BundleError(
                    f"descriptor.model.sha256 does not match body {field}")

    # Validate the original declaration, including its original model path and
    # optional pin. Resolution is disabled here because missing external assets
    # are a binding failure, not a descriptor-semantics failure. Exact source
    # bytes are checked separately against the evidence capture.
    validated = validate_body_descriptor(
        data, base_dir=None, descriptor_sha256=body["descriptor_sha256"],
        resolve_model=False)
    if validated.id != body["descriptor_id"]:
        raise BundleError("bundled descriptor id does not match evidence")
    if validated.semantic_sha256 != body["canonical_sha256"]:
        raise BundleError(
            "bundled descriptor canonical semantics do not match evidence")
    return replace(validated, resolved_model_path=None)


def _bindings_for_run(bundle_root: Path, bodies: Mapping[str, Mapping[str, Any]],
                      resolution: Mapping[str, Any]) -> dict[str, dict]:
    effective = {key: Path(path) for key, path in resolution["effective"].items()}
    body_bindings = {}
    for robot_id, body in bodies.items():
        descriptor_meta = body["evidence"]["descriptor"]
        raw = _contained_path(bundle_root, descriptor_meta["evidence_path"],
                              "descriptor evidence").read_bytes()
        if _sha(raw) != body["descriptor_sha256"]:
            raise BundleError(f"body {robot_id} descriptor changed before replay")
        descriptor = _descriptor_from_evidence(raw, body)
        capture = _load_capture(bundle_root, body)
        try:
            capture["assets"] = assets_from_bindings(capture, effective)
        except Exception as error:  # noqa: BLE001 - report binding failure clearly
            raise BundleError(f"body {robot_id} resource binding failed: {error}") from error
        body_bindings[robot_id] = {
            "descriptor": descriptor,
            "descriptor_bytes": raw,
            "capture": capture,
            "contract": copy.deepcopy(body["contract"]),
        }
    return body_bindings


def _replay_config(bundle: Mapping[str, Any], bundle_root: Path,
                   descriptor_paths: Mapping[str, Path]) -> dict:
    config = copy.deepcopy(bundle["config"])
    config["plugins"] = [
        str(_contained_path(bundle_root, plugin["bundled_path"], "bundled plugin"))
        for plugin in bundle["plugins"]
    ]
    for robot in config["robots"]:
        robot["body"] = str(descriptor_paths[robot["id"]])
    return config


def _source_semantics(value: Any) -> Any:
    if not isinstance(value, Mapping):
        return value
    if value.get("kind") == "builtin":
        return {"kind": "builtin", "source_sha256": value.get("source_sha256")}
    if value.get("kind") == "plugin":
        return {"kind": "plugin", "plugin_sha256": value.get("plugin_sha256")}
    return dict(value)


_OUTCOME_FIELDS = (
    "status", "success", "terminal_reason", "error", "error_stage", "reason",
    "steps", "horizon_steps", "metrics",
)


def _verify_replay_rows(original: Mapping[str, Any],
                        replay: Mapping[str, Any]) -> dict[str, Any]:
    def key(row):
        return (row["robot"], row["controller"], row["task"], row["seed"])
    left = {key(row): row for row in original["rows"]}
    right = {key(row): row for row in replay["rows"]}
    if set(left) != set(right):
        raise BundleError("replayed trial matrix differs from the original evidence")
    outcomes = []
    for trial in sorted(left):
        before, after = left[trial], right[trial]
        for field in ("task_canonical_sha256", "task_parameters_sha256",
                      "metrics_version", "task_spec", "task_parameters",
                      "controller_parameters", "action_semantics", "action_contract"):
            if _canonical(before.get(field)) != _canonical(after.get(field)):
                raise BundleError(f"replayed {field} differs for trial {trial}")
        for field in ("controller_source", "task_source"):
            if _canonical(_source_semantics(before.get(field))) != _canonical(
                    _source_semantics(after.get(field))):
                raise BundleError(f"replayed {field} provenance differs for trial {trial}")
        original_outcome = {field: copy.deepcopy(before.get(field))
                            for field in _OUTCOME_FIELDS}
        replay_outcome = {field: copy.deepcopy(after.get(field))
                          for field in _OUTCOME_FIELDS}
        same = _canonical(original_outcome) == _canonical(replay_outcome)
        outcomes.append({
            "trial": {
                "robot": trial[0], "controller": trial[1], "task": trial[2],
                "seed": trial[3],
            },
            "original": original_outcome,
            "replay": replay_outcome,
            "same": same,
        })
    changes = [item for item in outcomes if not item["same"]]
    return {
        "trial_count": len(outcomes),
        "all_outcomes_equal": not changes,
        "outcome_changes": changes,
        "outcomes": outcomes,
    }


def run_contribution_bundle(bundle_dir: str | Path, *, output: str | Path,
                            models: Iterable[str] | None = None,
                            resources: Iterable[str] | None = None,
                            policies: Iterable[str] | None = None,
                            root: str | Path | None = None) -> dict:
    """Replay a schema-3 bundle only after all checks and bindings pass."""
    del root  # retained for the common bundle-run API
    if policies:
        raise BundleError("contribution bundles do not accept --policy bindings")
    bundle, summary, original, bodies = _load_and_check(
        Path(bundle_dir).expanduser())
    bundle_root = Path(summary["path"])
    hidden_bundle = {**bundle, "_bundle_root": str(bundle_root)}
    resolution = _resolve_bindings(
        hidden_bundle, parse_model_bindings(models), _parse_resource_bindings(resources))
    if not resolution["ok"]:
        raise BundleError(
            "bundle is not ready for replay: "
            f"missing={resolution['missing_bindings']}, "
            f"mismatched={resolution['mismatched_bindings']}, "
            f"unknown={resolution['unknown_bindings']}")
    controller_bindings: dict[str, dict[str, Path]] = {}
    for item in resolution["controller_entries"]:
        if item["status"] != "verified":
            raise BundleError(
                f"controller resource {item['key']!r} is not bound")
        controller_bindings.setdefault(item["controller"], {})[item["key"]] = Path(
            item["path"])
    destination = Path(output).expanduser()
    if destination.is_symlink():
        raise BundleError(f"replay output must not be a symlink: {destination}")
    destination_abs = destination.resolve()
    try:
        destination_abs.relative_to(bundle_root)
    except ValueError:
        pass
    else:
        raise BundleError("replay output must not be inside the bundle")
    if destination_abs.exists():
        if not destination_abs.is_dir() or any(destination_abs.iterdir()):
            raise FileExistsError(f"refusing to overwrite non-empty replay output: {destination}")
    destination_abs.parent.mkdir(parents=True, exist_ok=True)

    body_bindings = _bindings_for_run(bundle_root, bodies, resolution)
    workspace = Path(tempfile.mkdtemp(prefix=f".{destination_abs.name}.in-",
                                      dir=destination_abs.parent))
    try:
        descriptor_paths = {}
        for robot_id, body in bodies.items():
            suffix = Path(body["declared_path"]).suffix or ".yaml"
            path = workspace / "bodies" / f"{_safe_component(robot_id)}{suffix}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body_bindings[robot_id]["descriptor_bytes"])
            descriptor_paths[robot_id] = path
        config = _replay_config(bundle, bundle_root, descriptor_paths)
        from openmotion.experiments_v2 import run_experiment_v2
        summary = run_experiment_v2(
            config, destination_abs, root=workspace, body_bindings=body_bindings,
            controller_bindings=controller_bindings,
            require_controller_bindings=True)
        try:
            replay = load_experiment(destination_abs)
        except CompareError as error:
            raise BundleError(f"replayed evidence is invalid: {error}") from error
        replay_comparison = _verify_replay_rows(original, replay)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    summary["replay_comparison"] = replay_comparison
    return summary
