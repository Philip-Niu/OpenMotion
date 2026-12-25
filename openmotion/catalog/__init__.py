"""Source-backed discovery; catalog membership is separate from runtime support."""
from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path


def load_catalog(kind: str, path: str | Path | None = None) -> list[dict]:
    if kind not in {"robots", "algorithms"}:
        raise ValueError("kind must be robots or algorithms")
    source = Path(path) if path is not None else files(__package__).joinpath(f"{kind}.json")
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = data[kind] if isinstance(data, dict) else data
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate ids in {kind} catalog")
    return rows


def find(kind: str, key: str) -> dict:
    for row in load_catalog(kind):
        if row["id"] == key:
            return row
    raise KeyError(f"Unknown {kind} id {key!r}")


def select(kind: str, **filters) -> list[dict]:
    """Filter explicit fields; no inference of implementation from a paper name."""
    return [row for row in load_catalog(kind)
            if all(value is None or row.get(key) == value for key, value in filters.items())]


def load_motion_domains(path: str | Path | None = None) -> dict:
    """Load the versioned general-motion expansion map.

    Domain entries are planning and promotion records.  This function intentionally
    returns the declared status verbatim; it never turns a catalog entry into an
    execution or performance claim.
    """
    source = Path(path) if path is not None else files(__package__).joinpath("motion_domains_v1.json")
    data = json.loads(source.read_text(encoding="utf-8"))
    if data.get("schema") != "openmotion.motion_domains.v1":
        raise ValueError("unexpected motion-domain schema")
    domains = data.get("domains")
    if not isinstance(domains, list) or not domains:
        raise ValueError("motion-domain registry must contain a non-empty domains list")
    ids = [row.get("id") for row in domains]
    if any(not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("motion-domain registry contains missing or duplicate ids")
    return data
