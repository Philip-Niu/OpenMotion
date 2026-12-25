"""Static body/terrain/policy contract auditing.

The auditor deliberately stops at metadata, graph signatures and XML shape.  It
does not create a simulator, run ONNX inference, or launch a GPU evaluation.
This makes it useful on a release checkout where the large checkpoints or the
training stack are not present.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import json
import math
import xml.etree.ElementTree as ET

SCHEMA = "body-terrain-policy-contract/v1"

# These are only identity aliases and sanity checks.  They are not used to
# manufacture an action scale or any other missing policy parameter.
KNOWN_BODIES: dict[str, dict[str, Any]] = {
    "unitree_g1": {"label": "Unitree G1", "aliases": ("g1", "unitree-g1"), "actions": 29},
    "booster_t1": {"label": "Booster T1", "aliases": ("t1", "booster-t1"), "actions": 23},
}


def canonical_body(value: str) -> str:
    """Resolve the two supported body aliases, preserving unknown IDs."""
    key = str(value).strip().lower().replace(" ", "_")
    for canonical, spec in KNOWN_BODIES.items():
        if key == canonical or key in spec["aliases"]:
            return canonical
    return key


def _check(name: str, status: str, *, detail: str = "", source: str | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {"name": name, "status": status}
    if detail:
        row["detail"] = detail
    if source:
        row["source"] = source
    return row


def _shape_width(shape: Any) -> int | None:
    """Return the final tensor width for a rank-2 shape, or None if dynamic."""
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        return None
    dim = shape[-1]
    return int(dim) if isinstance(dim, int) and dim > 0 else None


def inspect_onnx(path: str | Path) -> dict[str, Any]:
    """Read ONNX input/output signatures through onnxruntime without inference."""
    p = Path(path)
    result: dict[str, Any] = {"path": str(p), "status": "pending", "inputs": [], "outputs": []}
    if not p.is_file():
        result.update(status="blocked", error="onnx_missing")
        return result
    try:
        import onnxruntime as ort
    except Exception as exc:  # pragma: no cover - depends on optional environment
        result.update(status="pending", error="onnxruntime_unavailable",
                      detail=f"{type(exc).__name__}: install onnxruntime to inspect this graph")
        return result
    try:
        # CPU graph loading only.  session.run is intentionally never called.
        session = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        result["inputs"] = [{"name": x.name, "shape": list(x.shape), "type": x.type}
                             for x in session.get_inputs()]
        result["outputs"] = [{"name": x.name, "shape": list(x.shape), "type": x.type}
                              for x in session.get_outputs()]
        result["status"] = "passed"
    except Exception as exc:  # malformed model or unsupported operator
        result.update(status="blocked", error="onnx_graph_unreadable", detail=f"{type(exc).__name__}: {exc}")
    return result


def inspect_scene_xml(path: str | Path) -> dict[str, Any]:
    """Perform a cheap XML/MJCF shape check without compiling or simulating."""
    p = Path(path)
    result: dict[str, Any] = {"path": str(p), "status": "pending"}
    if not p.is_file():
        result.update(status="blocked", error="scene_xml_missing")
        return result
    try:
        root = ET.parse(p).getroot()
    except (ET.ParseError, OSError) as exc:
        result.update(status="blocked", error="scene_xml_unreadable", detail=str(exc))
        return result
    if root.tag != "mujoco":
        result.update(status="blocked", error="scene_root_not_mujoco", detail=f"root={root.tag}")
        return result
    worldbody = root.find("worldbody")
    actuator = root.find("actuator")
    if worldbody is None:
        result.update(status="blocked", error="scene_worldbody_missing")
        return result
    joints = [e for e in worldbody.iter("joint") if e.get("type", "hinge") != "free"]
    actuators = list(actuator) if actuator is not None else []
    result.update(status="passed", schema="mjcf", worldbody=True,
                  joint_count=len(joints), actuator_count=len(actuators),
                  actuator_kinds=sorted({e.tag for e in actuators}))
    if actuator is None or not actuators:
        result.update(status="pending", warning="scene_has_no_actuator_block")
    return result


def _load_metadata(metadata: Mapping[str, Any] | str | Path) -> tuple[dict[str, Any], str]:
    if isinstance(metadata, Mapping):
        return dict(metadata), "<mapping>"
    p = Path(metadata)
    value = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError("metadata root must be a JSON object")
    return dict(value), str(p)


def audit_contract(
    body: str,
    metadata: Mapping[str, Any] | str | Path | None = None,
    *,
    onnx: str | Path | None = None,
    scene_xml: str | Path | None = None,
) -> dict[str, Any]:
    """Audit one body against a recorded metadata contract.

    ``action_scale`` is accepted only when explicitly present in metadata.  No
    estimate is produced when it is absent; the returned field remains null and
    a pending issue is recorded.
    """
    canonical = canonical_body(body)
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    pending: list[str] = []
    source = "<none>"
    if metadata is None:
        data: dict[str, Any] = {}
        blockers.append("metadata_missing")
        checks.append(_check("metadata", "blocked", detail="provide a recorded run or policy manifest"))
    else:
        try:
            data, source = _load_metadata(metadata)
            checks.append(_check("metadata", "passed", source=source))
        except Exception as exc:
            data = {}
            blockers.append("metadata_unreadable")
            checks.append(_check("metadata", "blocked", detail=f"{type(exc).__name__}: {exc}", source=str(metadata)))

    recorded_body = canonical_body(str(data.get("robot", data.get("body", canonical)))) if data else ""
    if recorded_body and recorded_body != canonical:
        blockers.append("body_identity_mismatch")
        checks.append(_check("body_identity", "blocked", detail=f"metadata={recorded_body}, requested={canonical}"))
    elif recorded_body:
        checks.append(_check("body_identity", "passed", detail=recorded_body))

    provenance = data.get("controller_provenance") if isinstance(data.get("controller_provenance"), Mapping) else {}
    declared_policy = data.get("policy") if isinstance(data.get("policy"), Mapping) else {}
    joints = data.get("joint_names") or provenance.get("joint_names") or declared_policy.get("joint_names") \
        or declared_policy.get("policy_joints")
    if isinstance(joints, tuple):
        joints = list(joints)
    if not isinstance(joints, list) or not joints:
        joints = []
        blockers.append("joint_order_missing")
        checks.append(_check("joint_order", "blocked", detail="joint_names is required"))
    elif any(not isinstance(name, str) or not name.strip() for name in joints):
        blockers.append("joint_order_invalid")
        checks.append(_check("joint_order", "blocked", detail="joint_names entries must be non-empty strings"))
    elif len(set(joints)) != len(joints):
        blockers.append("joint_order_duplicate")
        checks.append(_check("joint_order", "blocked", detail="joint_names contains duplicates"))
    else:
        checks.append(_check("joint_order", "passed", detail=f"{len(joints)} declared joints"))
        expected_actions = KNOWN_BODIES.get(canonical, {}).get("actions")
        if expected_actions is not None and len(joints) != expected_actions:
            blockers.append("known_action_count_mismatch")
            checks.append(_check("known_action_count", "blocked",
                                 detail=f"{canonical} expects {expected_actions} declared actions; got {len(joints)}"))

    action_scale = data.get("action_scale")
    if action_scale is None:
        action_scale = provenance.get("action_scale", declared_policy.get("action_scale"))
    policy = {"action_width": len(joints) or None, "action_scale": None,
              "action_scale_status": "pending", "action_scale_source": None}
    if action_scale is None:
        pending.append("action_scale_not_declared")
        checks.append(_check("action_scale", "pending", detail="not inferred; declare it in policy metadata"))
    elif (not isinstance(action_scale, bool) and isinstance(action_scale, (int, float))
          and math.isfinite(float(action_scale))):
        policy.update(action_scale=float(action_scale), action_scale_status="declared",
                      action_scale_source="metadata.controller_provenance.action_scale"
                      if "action_scale" in provenance else (
                          "metadata.policy.action_scale" if "action_scale" in declared_policy
                          else "metadata.action_scale"))
        checks.append(_check("action_scale", "passed", detail="declared value retained", source=policy["action_scale_source"]))
    else:
        blockers.append("action_scale_invalid")
        checks.append(_check("action_scale", "blocked", detail="must be a finite numeric declaration"))

    obs_width = data.get("observation_width") or data.get("observation_size") \
        or declared_policy.get("observation_width") or declared_policy.get("observation_size")
    if isinstance(obs_width, bool) or not isinstance(obs_width, int) or obs_width <= 0:
        pending.append("observation_width_missing")
        checks.append(_check("observation_width", "pending", detail="metadata has no positive integer width"))
    else:
        policy["observation_width"] = obs_width
        checks.append(_check("observation_width", "passed", detail=str(obs_width)))

    control_hz = data.get("control_hz")
    if control_hz is None:
        control_hz = provenance.get("control_hz", declared_policy.get("control_hz"))
    if (isinstance(control_hz, bool) or not isinstance(control_hz, (int, float))
            or not math.isfinite(float(control_hz)) or control_hz <= 0):
        pending.append("control_rate_missing")
        checks.append(_check("control_rate", "pending", detail="control_hz is not declared"))
    else:
        policy["control_hz"] = float(control_hz)
        checks.append(_check("control_rate", "passed", detail=f"{float(control_hz):g} Hz"))

    scene_value = data.get("scene", data.get("terrain_scene"))
    scene = scene_value if isinstance(scene_value, Mapping) else None
    terrain: dict[str, Any] = {"status": "blocked" if scene is None else "pending"}
    if scene is None:
        blockers.append("scene_schema_missing")
        checks.append(_check("scene_schema", "blocked", detail="metadata.scene is required for terrain audit"))
    else:
        required = ("schema", "kind", "native_dimensions")
        missing = [k for k in required if k not in scene]
        dims = scene.get("native_dimensions") if isinstance(scene.get("native_dimensions"), Mapping) else {}
        bad_dims = [k for k in ("nq", "nv", "nu", "nbody", "ngeom")
                    if isinstance(dims.get(k), bool) or not isinstance(dims.get(k), int)
                    or dims.get(k) <= 0]
        if missing or bad_dims:
            terrain["status"] = "blocked"
            blockers.append("scene_schema_invalid")
            checks.append(_check("scene_schema", "blocked", detail=f"missing={missing}, bad_dimensions={bad_dims}"))
        else:
            terrain.update(status="passed", schema=scene.get("schema"), kind=scene.get("kind"),
                           level=scene.get("level_name", data.get("terrain")), dimensions=dict(dims))
            checks.append(_check("scene_schema", "passed", detail=f"{scene.get('kind')} schema {scene.get('schema')}"))
            if joints and dims["nu"] != len(joints):
                blockers.append("scene_action_count_mismatch")
                checks.append(_check("scene_action_count", "blocked", detail=f"scene.nu={dims['nu']} joint_names={len(joints)}"))
            else:
                checks.append(_check("scene_action_count", "passed", detail=str(dims["nu"])))
            if (not isinstance(scene.get("height_m"), (int, float))
                    or not math.isfinite(float(scene.get("height_m", 0)))
                    or scene.get("height_m", 0) <= 0):
                pending.append("terrain_height_missing")
                checks.append(_check("terrain_height", "pending", detail="scene.height_m is not positive"))

    graph: dict[str, Any] | None = None
    if onnx is None:
        pending.append("onnx_not_provided")
        checks.append(_check("onnx_signature", "pending", detail="no ONNX path supplied"))
    else:
        graph = inspect_onnx(onnx)
        checks.append(_check("onnx_signature", graph["status"], detail=graph.get("detail", graph.get("error", "")), source=str(onnx)))
        if graph["status"] == "blocked":
            blockers.append(str(graph.get("error", "onnx_unavailable")))
        elif graph["status"] == "pending":
            pending.append(str(graph.get("error", "onnx_signature_pending")))
        else:
            in_width = _shape_width(graph["inputs"][0]["shape"]) if graph["inputs"] else None
            out_width = _shape_width(graph["outputs"][0]["shape"]) if graph["outputs"] else None
            policy["onnx_input_width"] = in_width
            policy["onnx_output_width"] = out_width
            if obs_width and in_width and in_width != obs_width:
                blockers.append("onnx_observation_width_mismatch")
            if joints and out_width and out_width != len(joints):
                blockers.append("onnx_action_width_mismatch")
            if in_width is None or out_width is None:
                pending.append("onnx_dynamic_shape")

    xml_report = inspect_scene_xml(scene_xml) if scene_xml is not None else None
    if scene_xml is None:
        pending.append("scene_xml_not_provided")
    elif xml_report and xml_report["status"] == "blocked":
        blockers.append(str(xml_report.get("error", "scene_xml_invalid")))

    state = "blocked" if blockers else ("pending_verification" if pending else "passed")
    return {
        "schema": SCHEMA,
        "body": canonical,
        "body_label": KNOWN_BODIES.get(canonical, {}).get("label", canonical),
        "state": state,
        "blocked": sorted(set(blockers)),
        "pending": sorted(set(pending)),
        "policy": policy,
        "action_scale": policy["action_scale"],
        "action_scale_status": policy["action_scale_status"],
        "terrain": terrain,
        "onnx": graph,
        "scene_xml": xml_report,
        "checks": checks,
        "source_metadata": source,
        "static_only": True,
        "gpu_evaluation": "not_run",
    }


# Friendly aliases for callers that use the tool name as the function name.
audit_policy_contract = audit_contract
audit_body_terrain_policy = audit_contract

__all__ = ["SCHEMA", "KNOWN_BODIES", "canonical_body", "inspect_onnx", "inspect_scene_xml",
           "audit_contract", "audit_policy_contract", "audit_body_terrain_policy"]
