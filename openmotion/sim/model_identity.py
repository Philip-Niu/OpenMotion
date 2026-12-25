"""Versioned identity of public compiled MuJoCo state, independent of file paths.

This is a complement to the raw MJB digest, not an exporter signature. We cover
the model's public numeric/byte fields and recursively cover opt, stat and vis.
The explicit exclusions are the file-path table, its offsets and allocated
buffer size. Native compiled plugins require additional state contracts and
are rejected. An unfamiliar public field raises instead of being omitted.
"""
from __future__ import annotations

import hashlib
import numbers
import struct

import numpy as np

MODEL_IDENTITY_SCHEMA = "openmotion-mujoco-public-model-v1"
PATH_STORAGE_FIELDS = frozenset({
    "paths", "npaths", "nbuffer",
    "mesh_pathadr", "tex_pathadr", "hfield_pathadr", "skin_pathadr",
})


def semantic_model_sha256(model) -> str:
    import mujoco

    if not isinstance(model, mujoco.MjModel):
        raise TypeError("model identity requires a compiled MuJoCo MjModel")
    if model.nplugin:
        raise ValueError("compiled plugins require an explicit plugin-state identity contract")
    digest = hashlib.sha256()

    def emit(path: str, kind: str, payload: bytes) -> None:
        for block in (path.encode("utf8"), kind.encode("ascii"), payload):
            digest.update(struct.pack(">Q", len(block)))
            digest.update(block)

    emit("", "schema", MODEL_IDENTITY_SCHEMA.encode("ascii"))
    emit("", "mujoco_version", str(mujoco.mj_version()).encode("ascii"))

    def visit(value, path: str) -> None:
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError(f"unsupported object array in model identity: {path}")
            array = np.ascontiguousarray(value)
            emit(path, "array_dtype", array.dtype.str.encode("ascii"))
            emit(path, "array_shape", repr(array.shape).encode("ascii"))
            emit(path, "array_data", array.tobytes())
        elif isinstance(value, (bool, np.bool_)):
            emit(path, "bool", bytes([bool(value)]))
        elif isinstance(value, numbers.Integral):
            emit(path, "integer", str(int(value)).encode("ascii"))
        elif isinstance(value, numbers.Real):
            emit(path, "float64", struct.pack(">d", float(value)))
        elif isinstance(value, bytes):
            emit(path, "bytes", value)
        elif isinstance(value, str):
            emit(path, "text", value.encode("utf8"))
        elif path == "" or (
            type(value).__module__ == "mujoco._structs"
            and type(value).__qualname__.startswith(("MjOption", "MjStatistic", "MjVisual"))
        ):
            emit(path, "struct", type(value).__qualname__.encode("ascii"))
            for name in sorted(dir(value)):
                if name.startswith("_") or (path == "" and name in PATH_STORAGE_FIELDS):
                    continue
                child_path = f"{path}.{name}" if path else name
                try:
                    child = getattr(value, name)
                except Exception as error:
                    raise TypeError(f"cannot inspect model identity field {child_path}") from error
                if callable(child):
                    continue
                visit(child, child_path)
        else:
            raise TypeError(f"unsupported model identity field {path}: {type(value).__name__}")

    visit(model, "")
    return digest.hexdigest()
