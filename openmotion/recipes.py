"""Verified reference configuration registry (OpenMotion-Ref).

Implements the machine-readable distilled recipe layer connecting controlled studies
to reproducible reference configurations and broad multi-layer validation, following
the modularization -> controlled study -> recommended configuration -> broad validation
workflow.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RECIPE_SCHEMA = "openmotion.reference_recipe.v1"
REQUIRED_FIELDS = (
    "schema",
    "id",
    "name",
    "generation",
    "control_family",
    "target_body",
    "status",
    "hyperparameters",
    "controlled_study_provenance",
    "verified_metrics",
    "known_limitations",
)


def recipes_dir(root: Path | None = None) -> Path:
    """Return the canonical recipe JSON directory (repo checkout or packaged wheel data)."""
    if root is not None:
        candidate = Path(root) / "configs" / "recipes"
        if candidate.is_dir():
            return candidate
    here = Path(__file__).resolve()
    for parent in (here.parents[1], here.parents[2]):
        candidate = parent / "configs" / "recipes"
        if candidate.is_dir():
            return candidate
    bundled = here.parent / "catalog" / "recipes"
    if bundled.is_dir():
        return bundled
    return here.parents[1] / "configs" / "recipes"


def validate_recipe(record: dict[str, Any]) -> list[str]:
    """Validate a reference recipe dictionary and return any schema errors."""
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["recipe root must be a JSON object"]
    if record.get("schema") != RECIPE_SCHEMA:
        errors.append(f"unexpected schema {record.get('schema')!r}; expected {RECIPE_SCHEMA!r}")
    for field in REQUIRED_FIELDS:
        if field not in record:
            errors.append(f"missing required field {field!r}")
    if "hyperparameters" in record and not isinstance(record["hyperparameters"], dict):
        errors.append("hyperparameters must be a mapping")
    if "verified_metrics" in record and not isinstance(record["verified_metrics"], dict):
        errors.append("verified_metrics must be a mapping")
    if "known_limitations" in record and not isinstance(record["known_limitations"], list):
        errors.append("known_limitations must be a list of explicit scope notes")
    return errors


def list_recipes(root: Path | None = None) -> list[dict[str, Any]]:
    """Load and validate all reference recipes from ``configs/recipes/*.json``."""
    directory = recipes_dir(root)
    if not directory.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != RECIPE_SCHEMA:
            continue
        errs = validate_recipe(data)
        if errs:
            raise ValueError(f"Invalid recipe {path.name}: {'; '.join(errs)}")
        entry = dict(data)
        entry["_source_file"] = path.name
        records.append(entry)
    return records


def get_recipe(recipe_id: str, root: Path | None = None) -> dict[str, Any]:
    """Retrieve one validated reference recipe by its exact ``id``."""
    for entry in list_recipes(root):
        if entry["id"] == recipe_id:
            return entry
    raise KeyError(f"Unknown OpenMotion reference recipe {recipe_id!r}")
