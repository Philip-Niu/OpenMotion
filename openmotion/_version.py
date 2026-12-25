"""Single source of package version identity for the openmotion distribution.

The installed distribution metadata wins. Source checkouts that are not installed
fall back deterministically to the ``[project].version`` in the nearest
``pyproject.toml`` instead of carrying a second hard-coded version.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import tomllib

DISTRIBUTION_NAME = "openmotion"


def pyproject_version(pyproject: Path) -> str | None:
    """Read ``[project].version`` from one pyproject file, or return ``None``."""
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    value = data.get("project", {}).get("version")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def distribution_version() -> str:
    """Return the installed version, falling back to the source pyproject."""
    try:
        return version(DISTRIBUTION_NAME)
    except PackageNotFoundError:
        pass
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "pyproject.toml"
        if candidate.is_file():
            parsed = pyproject_version(candidate)
            if parsed is not None:
                return parsed
    return "0+unknown"
