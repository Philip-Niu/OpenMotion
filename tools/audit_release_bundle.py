#!/usr/bin/env python3
"""Audit the lightweight OpenMotion preview bundle without running a simulator."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


REQUIRED_FILES = (
    "README.md",
    "START_HERE.html",
    "HANDOFF.md",
    "pyproject.toml",
    "openmotion/catalog/program_contract_v1.json",
    "openmotion/catalog/program_inventory_20261003.json",
    "evidence/platform_surface_audit.json",
    "evidence/program_matrix_v1.json",
    "evidence/clean_install_smoke_v04.json",
    "docs/release_gate_20261003.md",
    "PACKAGE_MANIFEST_v04_preview.json",
)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def audit(root: Path) -> dict[str, Any]:
    root = root.resolve()
    errors: list[str] = []
    warnings: list[str] = []
    manifest_path = root / "PACKAGE_MANIFEST_v04_preview.json"
    if not manifest_path.is_file():
        return {"schema": "openmotion.release_audit.v1", "status": "unavailable", "benchmark_claim": False,
                "input_status": {"PACKAGE_MANIFEST_v04_preview.json": "missing"},
                "clean_install_status": "unavailable", "platform_audit_status": "unavailable",
                "errors": ["PACKAGE_MANIFEST_v04_preview.json is missing"], "warnings": []}
    input_status: dict[str, str] = {}
    def read_input(path: Path) -> Any:
        relative = path.relative_to(root).as_posix()
        try:
            value = _read(path)
        except FileNotFoundError:
            input_status[relative] = "missing"
            errors.append(f"required audit input missing: {relative}")
            return {}
        except (OSError, json.JSONDecodeError) as exc:
            input_status[relative] = "unavailable"
            errors.append(f"cannot read audit input {relative}: {type(exc).__name__}")
            return {}
        input_status[relative] = "available"
        return value
    manifest = read_input(manifest_path)
    missing: list[str] = []
    mismatched: list[str] = []
    for row in manifest.get("files", []):
        path = root / row["path"]
        if not path.is_file():
            missing.append(row["path"])
            continue
        if path.stat().st_size != row.get("bytes") or _sha(path) != row.get("sha256"):
            mismatched.append(row["path"])
    if missing:
        errors.append(f"manifest files missing: {len(missing)}")
    if mismatched:
        errors.append(f"manifest hashes or sizes mismatched: {len(mismatched)}")
    listed = manifest.get("files", [])
    if manifest.get("file_count") != len(listed):
        errors.append("manifest file_count disagrees with files list")
    if manifest.get("total_bytes") != sum(int(row.get("bytes", 0)) for row in listed):
        errors.append("manifest total_bytes disagrees with files list")
    for relative in REQUIRED_FILES:
        if not (root / relative).is_file():
            errors.append(f"required release file missing: {relative}")

    platform = read_input(root / "evidence/platform_surface_audit.json")
    matrix = read_input(root / "evidence/program_matrix_v1.json")
    clean = read_input(root / "evidence/clean_install_smoke_v04.json")
    if platform.get("status") != "passed":
        errors.append("platform surface audit is not passed")
    if matrix.get("schema") != "openmotion.program_matrix.v1":
        errors.append("project-wide matrix schema is missing or unexpected")
    if matrix.get("benchmark_claim") is not False:
        errors.append("project-wide matrix must keep benchmark_claim=false")
    if matrix.get("showcase_projection", {}).get("is_project_boundary") is not False:
        errors.append("project-wide matrix must keep the showcase outside the project boundary")
    if clean.get("status") != "passed":
        errors.append("clean-install smoke is not passed")
    starter = root / "START_HERE.html"
    if starter.is_file():
        for relative in ("evidence/program_matrix_v1.json", "evidence/clean_install_smoke_v04.json", "openmotion/catalog/program_contract_v1.json"):
            if relative not in starter.read_text(encoding="utf-8"):
                errors.append(f"START_HERE.html does not link {relative}")
    handoff_manifest = root / "handoff/PACKAGE_MANIFEST_v04_preview.json"
    if handoff_manifest.is_file() and handoff_manifest.read_bytes() != manifest_path.read_bytes():
        errors.append("handoff package manifest differs from root package manifest")
    elif not handoff_manifest.is_file():
        warnings.append("handoff package manifest is absent; preview remains locally complete")
    return {
        "schema": "openmotion.release_audit.v1",
        "status": "unavailable" if any(v != "available" for v in input_status.values()) else ("passed" if not errors else "failed"),
        "input_status": input_status,
        "release_status": manifest.get("release_status"),
        "public_release": manifest.get("public_release"),
        "manifest": {"file_count": manifest.get("file_count"), "total_bytes": manifest.get("total_bytes"),
                      "missing": len(missing), "mismatched": len(mismatched)},
        "platform_audit_status": platform.get("status", input_status.get("evidence/platform_surface_audit.json", "unavailable")),
        "program_matrix_schema": matrix.get("schema"),
        "clean_install_status": clean.get("status", input_status.get("evidence/clean_install_smoke_v04.json", "unavailable")),
        "errors": errors,
        "warnings": warnings,
        "benchmark_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.root)
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
