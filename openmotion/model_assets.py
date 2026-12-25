"""Byte-explicit MJCF dependency capture and relocated compilation helpers.

The helpers mirror the installed MuJoCo 3.13 asset lookup rules: compiler
``meshdir``/``texturedir`` values are global and last-wins, rooted at the main
XML file; assets declared in an included file may fall back to that included
file's directory. Same-file assets do not get that fallback. No broad asset
search is performed unless the caller supplies an explicit fallback callback
for a known historical deployment (for example Playground's local Menagerie
copy).

Replay binds the same bytes under their original logical file strings through
MuJoCo's assets mapping, so the original filesystem tree need not exist.
"""
from __future__ import annotations

import hashlib
import inspect
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from openmotion.sim.model_identity import PATH_STORAGE_FIELDS, semantic_model_sha256

RESOURCE_SCHEMA = "openmotion-model-resources-v1"


class ModelResourceError(ValueError):
    pass


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _key_part(path: str | Path) -> str:
    return hashlib.sha256(str(Path(path).resolve()).encode("utf-8")).hexdigest()[:16]


def resource_key(prefix: str, role: str, path: str | Path) -> str:
    """Stable, human-readable binding key for one required file."""
    return f"{prefix}:{role}:{_key_part(path)}"


def _compiler_dirs(root: ET.Element) -> tuple[str, str]:
    """Return last-declared global compiler directories in document order."""
    meshdir = texturedir = ""
    for compiler in root.iter("compiler"):
        if "meshdir" in compiler.attrib:
            meshdir = compiler.attrib["meshdir"]
        if "texturedir" in compiler.attrib:
            texturedir = compiler.attrib["texturedir"]
    return meshdir, texturedir


def _join_asset_dir(base: Path, directory: str, raw: str) -> Path:
    directory_path = Path(directory)
    if directory_path.is_absolute():
        return (directory_path / raw).resolve()
    return (base / directory_path / raw).resolve()


def _native_candidate(xml_path: Path, raw: str, *, directory: str,
                      source_path: Path, main_path: Path) -> Path:
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate.resolve()
    if directory:
        primary = _join_asset_dir(main_path.parent, directory, raw)
        if primary.is_file():
            return primary
        # Included assets retain their own directory as a second native
        # lookup location. Same-file assets have no such fallback.
        if source_path != main_path:
            fallback = (source_path.parent / candidate).resolve()
            if fallback.is_file():
                return fallback
        return primary
    base = main_path.parent if source_path == main_path else source_path.parent
    return (base / candidate).resolve()


def _is_path_field(name: str) -> bool:
    return name in PATH_STORAGE_FIELDS or name.endswith("pathadr")


def _is_excluded_field(name: str) -> bool:
    return _is_path_field(name)


def semantic_model_mismatches(left, right, *, limit: int = 12,
                              which: str = "semantic_model_sha256") -> list[str]:
    """Return concise field names that differ between two models."""
    if which != "semantic_model_sha256":
        raise ValueError(f"unsupported comparison {which!r}")
    left_hash = semantic_model_sha256(left)
    right_hash = semantic_model_sha256(right)
    if left_hash == right_hash:
        return []
    mismatches: list[str] = []

    def compare(prefix: str, a, b) -> None:
        if len(mismatches) >= limit:
            return
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b, equal_nan=True):
                mismatches.append(prefix)
            return
        module = getattr(type(a), "__module__", "")
        if module.startswith("mujoco") and type(a) is type(b):
            for name in sorted(dir(a)):
                if len(mismatches) >= limit or name.startswith("_") or _is_excluded_field(name):
                    continue
                av, bv = getattr(a, name), getattr(b, name)
                if callable(av) or inspect.isclass(av):
                    continue
                compare(f"{prefix}.{name}", av, bv)
            return
        try:
            equal = bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))
        except Exception:
            equal = a == b
        if not equal:
            mismatches.append(prefix)

    for name in sorted(dir(left)):
        if len(mismatches) >= limit or name.startswith("_") or _is_excluded_field(name):
            continue
        av, bv = getattr(left, name), getattr(right, name)
        if callable(av) or inspect.isclass(av):
            continue
        compare(name, av, bv)
    if len(mismatches) >= limit:
        mismatches.append("...")
    return mismatches


def compile_captured_model(capture: Mapping) -> object:
    """Compile captured XML exclusively from its bound bytes."""
    import mujoco
    return mujoco.MjSpec.from_string(capture["xml"], assets=capture["assets"]).compile()


def capture_xml_model(xml_path: str | Path, *, key_prefix: str,
                      fallback: Callable[[str, Path, str], Path | None] | None = None,
                      verify_native: bool = True) -> dict:
    """Flatten includes and capture every referenced asset byte.

    ``fallback`` is used only for historical deployments whose authored paths
    are absent. It receives ``(raw_file, declaring_xml, element_tag)`` and must
    return an explicit local file or None. Bound replay never uses a fallback.

    With ``verify_native=True`` the captured XML is compiled through MuJoCo's
    VFS and its complete non-path model identity is compared with the original
    filesystem compilation before the capture is returned.
    """
    scene = Path(xml_path).expanduser().resolve()
    if not scene.is_file():
        raise ModelResourceError(f"MJCF scene does not exist: {scene}")
    resources: list[dict] = []
    assets: dict[str, bytes] = {}
    seen_files: dict[str, str] = {}
    source_by_id: dict[int, Path] = {}

    def record(path: Path, role: str) -> str:
        resolved = path.resolve()
        if not resolved.is_file():
            raise ModelResourceError(f"missing MJCF resource {resolved}")
        text = str(resolved)
        digest = sha256_file(resolved)
        previous = seen_files.get(text)
        if previous is not None:
            if previous != digest:
                raise ModelResourceError(f"asset bytes changed while capturing {text}")
            return digest
        seen_files[text] = digest
        resources.append({
            "key": resource_key(key_prefix, role, resolved),
            "role": role,
            "original_path": text,
            "sha256": digest,
            "size": resolved.stat().st_size,
        })
        return digest

    def flatten(path: Path, parents: tuple[Path, ...]) -> ET.Element:
        path = path.resolve()
        if path in parents:
            chain = " -> ".join(str(item) for item in (*parents, path))
            raise ModelResourceError(f"recursive MJCF include: {chain}")
        try:
            tree = ET.parse(path)
        except (OSError, ET.ParseError) as error:
            raise ModelResourceError(f"cannot parse MJCF {path}: {error}") from error
        root = tree.getroot()
        record(path, "xml")
        for element in root.iter():
            source_by_id[id(element)] = path
        for parent in list(root.iter()):
            for element in list(parent):
                if element.tag == "include":
                    raw = element.get("file")
                    if not raw:
                        raise ModelResourceError(f"empty include file in {path}")
                    included = flatten(path.parent / raw, (*parents, path))
                    index = list(parent).index(element)
                    parent.remove(element)
                    for child in list(included):
                        parent.insert(index, child)
                        index += 1
                elif "file" in element.attrib:
                    if not element.get("file"):
                        raise ModelResourceError(f"empty asset file in {path}")
        return root

    # Flatten first so global compiler settings follow document order.
    flattened = flatten(scene, ())
    meshdir, texturedir = _compiler_dirs(flattened)
    for compiler in flattened.iter("compiler"):
        compiler.attrib.pop("meshdir", None)
        compiler.attrib.pop("texturedir", None)

    for element in flattened.iter():
        raw = element.get("file")
        if not raw:
            continue
        source = source_by_id.get(id(element), scene)
        directory = texturedir if element.tag in {"texture", "material"} else meshdir
        resolved = _native_candidate(scene, raw, directory=directory,
                                     source_path=source, main_path=scene)
        if not resolved.is_file() and fallback is not None:
            supplied = fallback(raw, source, element.tag)
            if supplied is not None:
                resolved = Path(supplied).expanduser().resolve()
        if not resolved.is_file():
            where = "same-file asset" if source == scene else f"asset from {source}"
            raise ModelResourceError(
                f"missing MJCF asset {raw!r} ({where}); MuJoCo lookup resolved {resolved}")
        element.set("file", str(resolved))
        record(resolved, "asset")
        assets[str(resolved)] = resolved.read_bytes()

    xml = ET.tostring(flattened, encoding="unicode")
    capture = {
        "schema": RESOURCE_SCHEMA,
        "source_scene": str(scene),
        "source_sha256": seen_files[str(scene)],
        "xml": xml,
        "xml_sha256": sha256_bytes(xml.encode("utf-8")),
        "assets": assets,
        "resources": resources,
    }
    captured_model = compile_captured_model(capture)
    capture["compiled_semantic_sha256"] = semantic_model_sha256(captured_model)
    capture["native_verification"] = {
        "performed": False,
        "reason": "disabled_by_caller" if not verify_native else None,
    }
    if verify_native:
        import mujoco
        try:
            native_model = mujoco.MjModel.from_xml_path(str(scene))
        except Exception as error:
            raise ModelResourceError(
                f"cannot compile original MJCF for identity verification: {error}") from error
        native_hash = semantic_model_sha256(native_model)
        if native_hash != capture["compiled_semantic_sha256"]:
            mismatches = semantic_model_mismatches(native_model, captured_model)
            raise ModelResourceError(
                "captured MJCF compilation differs from native compilation: "
                + ", ".join(mismatches))
        capture["native_semantic_sha256"] = native_hash
        capture["native_verification"] = {
            "performed": True,
            "native_semantic_sha256": native_hash,
            "captured_semantic_sha256": capture["compiled_semantic_sha256"],
        }
    return capture


def assets_from_bindings(capture: dict, bindings: dict[str, Path]) -> dict[str, bytes]:
    """Load every captured logical file from explicitly bound bytes."""
    result = {}
    for record in capture["resources"]:
        key = record["key"]
        path = bindings.get(key)
        if path is None:
            raise ModelResourceError(f"missing resource binding {key}")
        if not path.is_file():
            raise ModelResourceError(f"resource binding does not exist for {key}: {path}")
        digest = sha256_file(path)
        if digest != record["sha256"]:
            raise ModelResourceError(
                f"resource hash mismatch for {key}: expected {record['sha256']}, got {digest}")
        result[record["original_path"]] = path.read_bytes()
    return result
