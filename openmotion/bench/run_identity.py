"""Content identities for resumable Figure-1 experiments.

A queue key is only resumable when it identifies the exact protocol, split,
deployment content and implementation code that produced the trace. Paths are
deliberately excluded from deployment identity: moving a verified asset tree must
not create a different result, while changing its bytes or its declared
configuration must.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA = "openmotion.run_identity.v1"
_PATH_KEYS = {
    "path",
    "original_path",
    "model_path",
    "checkpoint_path",
    "config_path",
    "native_callback_path",
    "deployment_xml_path",
    "local_asset_directory",
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _normalise(item)
            for key, item in value.items()
            if str(key) not in _PATH_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def deployment_content(deployment: Mapping[str, Any]) -> dict:
    """Canonical content of a deployment declaration, without filesystem paths."""
    normal = _normalise(deployment)
    resources = deployment.get("resources")
    if isinstance(resources, Sequence) and not isinstance(resources, (str, bytes)):
        normal["resources"] = sorted(
            (
                {
                    "key": str(item.get("key") or item.get("role") or ""),
                    "role": str(item.get("role") or ""),
                    "sha256": str(item.get("sha256") or "").lower(),
                    "size": int(item["size"]) if item.get("size") is not None else None,
                }
                for item in resources
                if isinstance(item, Mapping)
            ),
            key=lambda item: (item["key"], item["role"], item["sha256"]),
        )
    return normal


def deployment_sha256(deployment: Mapping[str, Any]) -> str:
    return canonical_sha256(deployment_content(deployment))


def _source_root() -> Path:
    # .../Source/openmotion/bench/run_identity.py -> .../Source
    return Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def code_tree_sha256() -> str:
    """Hash implementation files that can change an episode's meaning."""
    root = _source_root()
    paths = sorted(
        (root / "openmotion").rglob("*.py"),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    paths += [
        root / "tools" / "run_validation_queue.py",
        root / "tools" / "run_figure1_batch.py",
    ]
    records = []
    for path in paths:
        if "__pycache__" in path.parts or not path.is_file():
            continue
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": file_sha256(path),
            }
        )
    return canonical_sha256(records)


def queue_identity(
    protocol: Mapping[str, Any],
    split: str,
    deployments_by_body: Mapping[str, Mapping[str, Any]],
    spec: Mapping[str, Any],
) -> dict:
    """Return the immutable identity of one queue namespace."""
    spec_content = dict(spec)
    spec_content.pop("protocol", None)
    spec_content.pop("protocol_snapshot", None)
    body = {
        "schema": SCHEMA,
        "protocol_id": str(protocol.get("protocol_id") or ""),
        "protocol_sha256": str(protocol.get("protocol_sha256") or ""),
        "split": str(split),
        "spec_sha256": canonical_sha256(spec_content),
        "code_sha256": code_tree_sha256(),
        "deployments": {
            str(name): deployment_sha256(dep)
            for name, dep in sorted(deployments_by_body.items())
        },
    }
    body["identity_sha256"] = canonical_sha256(body)
    return body


def episode_key(
    identity: Mapping[str, Any],
    deployment_id: str,
    task_id: str,
    seed: int,
) -> str:
    payload = {
        "run_identity_sha256": identity["identity_sha256"],
        "deployment_id": str(deployment_id),
        "task_id": str(task_id),
        "seed": int(seed),
    }
    suffix = canonical_sha256(payload)[:16]
    return f"{deployment_id}__{task_id}__s{int(seed)}__{suffix}"
