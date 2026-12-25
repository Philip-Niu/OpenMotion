"""Declaration-driven ONNX position-policy adapter for :mod:`openmotion.runtime`."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

PROVENANCE_SCHEMA = "openmotion-onnx-policy-provenance-v1"
CONTRACT_SCHEMA = "openmotion-onnx-policy-contract-v1"
STORAGE_SELF_CONTAINED = "self_contained"
STORAGE_EXTERNAL_DATA = "external_data"
STORAGE_UNVERIFIED = "unverified"
STORAGE_STATUSES = (STORAGE_SELF_CONTAINED, STORAGE_EXTERNAL_DATA, STORAGE_UNVERIFIED)

_CONTRACT_KEYS = frozenset({
    "policy_joints", "observation", "control_hz", "output_mode", "action_scale",
    "command_size", "initial_command", "observation_input", "action_output",
    "state_io", "state_shapes",
})


@dataclass(frozen=True)
class ObservationBlock:
    key: str
    size: int
    scale: float | tuple[float, ...] = 1.0
    joint_ordered: bool | None = None


@dataclass(frozen=True)
class OnnxPolicySpec:
    model: str
    policy_joints: tuple[str, ...]
    observation: tuple[ObservationBlock, ...]
    control_hz: float
    output_mode: str = "raw_offset"  # raw_offset | absolute
    action_scale: float = 1.0
    command_size: int = 0
    observation_input: str | None = None
    action_output: str | None = None
    state_io: tuple[tuple[str, str], ...] = ()
    state_shapes: tuple[tuple[str, tuple[int, ...]], ...] = ()
    initial_command: tuple[float, ...] = ()

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, base: Path | None = None) -> "OnnxPolicySpec":
        model = Path(str(raw["model"]))
        if base is not None and not model.is_absolute():
            model = (base / model).resolve()
        blocks = tuple(ObservationBlock(
            key=str(b["key"]), size=int(b["size"]),
            scale=tuple(float(x) for x in b["scale"]) if isinstance(b.get("scale", 1.0), (list, tuple))
            else float(b.get("scale", 1.0)),
            joint_ordered=b.get("joint_ordered"),
        ) for b in raw["observation"])
        state_shapes = raw.get("state_shapes") or {}
        if isinstance(state_shapes, list):
            state_shapes = dict(state_shapes)
        return cls(
            model=str(model), policy_joints=tuple(raw["policy_joints"]), observation=blocks,
            control_hz=float(raw["control_hz"]), output_mode=str(raw.get("output_mode", "raw_offset")),
            action_scale=float(raw.get("action_scale", 1.0)), command_size=int(raw.get("command_size", 0)),
            observation_input=raw.get("observation_input"), action_output=raw.get("action_output"),
            state_io=tuple((x["input"], x["output"]) for x in raw.get("state_io", [])),
            state_shapes=tuple((str(k), tuple(int(d) for d in v)) for k, v in state_shapes.items()),
            initial_command=tuple(float(x) for x in raw.get("initial_command", [])),
        )

    def to_contract(self, *, observation_input: str | None = None,
                    action_output: str | None = None,
                    state_shapes: Mapping[str, Sequence[int]] | None = None) -> dict:
        """Return the JSON-compatible, checkpoint-location-free policy contract."""
        shapes = dict(self.state_shapes) if state_shapes is None else state_shapes
        return {
            "policy_joints": list(self.policy_joints),
            "observation": [{
                "key": block.key,
                "size": int(block.size),
                "scale": ([float(x) for x in block.scale]
                          if isinstance(block.scale, (list, tuple)) else float(block.scale)),
                "joint_ordered": block.joint_ordered,
            } for block in self.observation],
            "control_hz": float(self.control_hz),
            "output_mode": self.output_mode,
            "action_scale": float(self.action_scale),
            "command_size": int(self.command_size),
            "initial_command": [float(x) for x in self.initial_command],
            "observation_input": self.observation_input if observation_input is None else observation_input,
            "action_output": self.action_output if action_output is None else action_output,
            "state_io": [{"input": source, "output": target}
                         for source, target in self.state_io],
            "state_shapes": {str(name): [int(d) for d in dims]
                             for name, dims in sorted(shapes.items())},
        }


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":"))


def contract_sha256(contract: Mapping[str, Any]) -> str:
    """Stable SHA-256 of a normalized policy contract (checkpoint path excluded)."""
    return hashlib.sha256(_canonical(contract).encode("utf-8")).hexdigest()


def _validate_contract_spec(spec: OnnxPolicySpec) -> None:
    if not np.isfinite(spec.control_hz) or spec.control_hz <= 0:
        raise ValueError("control_hz must be finite and positive")
    if not np.isfinite(spec.action_scale):
        raise ValueError("action_scale must be finite")
    if spec.output_mode not in ("raw_offset", "absolute"):
        raise ValueError("output_mode must be raw_offset or absolute")
    if any(not isinstance(name, str) or not name for name in spec.policy_joints):
        raise ValueError("policy_joints must be non-empty strings")
    if len(set(spec.policy_joints)) != len(spec.policy_joints):
        raise ValueError("policy_joints contains duplicate names")
    for block in spec.observation:
        if not isinstance(block.key, str) or not block.key:
            raise ValueError("observation block keys must be non-empty strings")
        if block.size <= 0:
            raise ValueError("observation block sizes must be positive")
        if block.joint_ordered is not None and not isinstance(block.joint_ordered, bool):
            raise ValueError("joint_ordered must be true, false, or null")
        scale = np.asarray(block.scale, dtype=float)
        if scale.ndim and scale.size != block.size:
            raise ValueError(f"Scale for {block.key!r} has width {scale.size}, expected {block.size}")
        if not np.isfinite(scale).all():
            raise ValueError(f"Scale for {block.key!r} must be finite")
    if spec.command_size < 0:
        raise ValueError("command_size must be non-negative")
    if spec.initial_command and len(spec.initial_command) != spec.command_size:
        raise ValueError("initial_command must match command_size")
    if not np.isfinite(np.asarray(spec.initial_command or (0.0,), dtype=float)).all():
        raise ValueError("initial_command must be finite")
    if not isinstance(spec.observation_input, str) or not spec.observation_input:
        raise ValueError("observation_input must name the effective graph input")
    if not isinstance(spec.action_output, str) or not spec.action_output:
        raise ValueError("action_output must name the effective graph output")
    seen_inputs: set[str] = set()
    seen_outputs: set[str] = set()
    for source, target in spec.state_io:
        if not isinstance(source, str) or not source or not isinstance(target, str) or not target:
            raise ValueError("state_io names must be non-empty strings")
        if source in seen_inputs or target in seen_outputs:
            raise ValueError("state_io contains duplicate names")
        seen_inputs.add(source)
        seen_outputs.add(target)
    if spec.observation_input in seen_inputs or spec.action_output in seen_outputs:
        raise ValueError("state_io conflicts with observation/action names")
    for name, dims in spec.state_shapes:
        if name not in seen_inputs:
            raise ValueError(f"state_shapes declares unknown input {name!r}")
        if not dims or any(int(dim) <= 0 for dim in dims):
            raise ValueError(f"state_shapes for {name!r} must be positive")
    declared = {name for name, _ in spec.state_shapes}
    missing = seen_inputs - declared
    if missing:
        raise ValueError(f"recurrent state inputs require state_shapes: {sorted(missing)}")


def normalize_contract(raw: Mapping[str, Any]) -> dict:
    """Validate and normalize a policy contract mapping without any model path."""
    if not isinstance(raw, Mapping):
        raise ValueError("policy_contract must be a mapping")
    if "model" in raw:
        raise ValueError("policy_contract must not contain a checkpoint location")
    if set(raw) != _CONTRACT_KEYS:
        missing = sorted(_CONTRACT_KEYS - set(raw))
        unknown = sorted(set(raw) - _CONTRACT_KEYS)
        raise ValueError(f"policy_contract keys are invalid (missing={missing}, unknown={unknown})")
    spec = OnnxPolicySpec.from_mapping({**dict(raw), "model": "<policy-contract>"})
    _validate_contract_spec(spec)
    contract = spec.to_contract()
    round_trip = OnnxPolicySpec.from_mapping(
        {**contract, "model": "<policy-contract>"}).to_contract()
    if _canonical(round_trip) != _canonical(contract):
        raise ValueError("policy_contract does not round-trip through OnnxPolicySpec")
    return contract


def _iter_proto_messages(message: Any) -> Iterator[Any]:
    from google.protobuf.descriptor import FieldDescriptor
    yield message
    for field, value in message.ListFields():
        if field.type != FieldDescriptor.TYPE_MESSAGE:
            continue
        repeated = getattr(field, "is_repeated", None)
        if repeated is None:
            repeated = field.label == FieldDescriptor.LABEL_REPEATED
        if repeated:
            for item in value:
                yield from _iter_proto_messages(item)
        else:
            yield from _iter_proto_messages(value)


def inspect_model_storage(data: bytes) -> dict:
    """Inspect graph bytes for external tensor data without loading external files."""
    try:
        import onnx
    except Exception:
        return {"status": STORAGE_UNVERIFIED,
                "reason": "the optional 'onnx' package is not importable, so external-data "
                          "storage could not be inspected"}
    try:
        model = onnx.load_model_from_string(data)
    except Exception as error:
        return {"status": STORAGE_UNVERIFIED,
                "reason": "the optional 'onnx' parser rejected the graph bytes "
                          f"({type(error).__name__})"}
    for message in _iter_proto_messages(model):
        if isinstance(message, onnx.TensorProto):
            if (message.data_location == onnx.TensorProto.EXTERNAL
                    or len(message.external_data)):
                return {"status": STORAGE_EXTERNAL_DATA,
                        "reason": "the graph contains TensorProto external_data; all weights "
                                  "must be embedded in the model bytes for bundle replay"}
    return {"status": STORAGE_SELF_CONTAINED,
            "reason": "all TensorProto weights are embedded in the model bytes"}


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None
    except Exception:
        return None


def load_spec(path: str | Path) -> OnnxPolicySpec:
    import yaml
    p = Path(path).resolve()
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    return OnnxPolicySpec.from_mapping(raw, base=p.parent)


class OnnxPolicyController:
    """ONNX policy with explicit observation, joint, timing, and recurrent-state contracts."""
    def __init__(self, spec: OnnxPolicySpec | Mapping[str, Any] | str | Path,
                 *, providers: Sequence[str] = ("CPUExecutionProvider",)):
        from openmotion.runtime import JointCommand
        import onnxruntime as ort
        self._JointCommand = JointCommand
        self.spec = load_spec(spec) if isinstance(spec, (str, Path)) else (
            OnnxPolicySpec.from_mapping(spec) if isinstance(spec, Mapping) else spec)
        if self.spec.control_hz <= 0 or not np.isfinite(self.spec.control_hz):
            raise ValueError("control_hz must be finite and positive")
        if not np.isfinite(self.spec.action_scale) or any(b.size <= 0 for b in self.spec.observation):
            raise ValueError("action_scale must be finite and block sizes must be positive")
        if any(b.joint_ordered is not None and not isinstance(b.joint_ordered, bool)
               for b in self.spec.observation):
            raise ValueError("joint_ordered must be true, false, or null")
        if len(set(self.spec.policy_joints)) != len(self.spec.policy_joints):
            raise ValueError("policy_joints contains duplicate names")
        if self.spec.output_mode not in ("raw_offset", "absolute"):
            raise ValueError("output_mode must be raw_offset or absolute")
        self._model_path = Path(self.spec.model).resolve()
        model_bytes = self._model_path.read_bytes() if self._model_path.is_file() else None
        self._model_size = len(model_bytes) if model_bytes is not None else None
        self._model_digest = (hashlib.sha256(model_bytes).hexdigest()
                              if model_bytes is not None else None)
        self._storage = (inspect_model_storage(model_bytes) if model_bytes is not None
                         else {"status": STORAGE_UNVERIFIED,
                               "reason": "the checkpoint is not a readable regular file, so "
                                         "storage could not be inspected"})
        self.session = ort.InferenceSession(self.spec.model, providers=list(providers))
        if model_bytes is not None and self._model_path.read_bytes() != model_bytes:
            raise ValueError("ONNX model bytes changed while the inference session was loading")
        ins, outs = self.session.get_inputs(), self.session.get_outputs()
        self.obs_input = self.spec.observation_input or ins[0].name
        self.action_output = self.spec.action_output or outs[0].name
        self._input_meta = {x.name: x for x in ins}
        self._output_names = {x.name for x in outs}
        if self.obs_input not in self._input_meta or self.action_output not in self._output_names:
            raise ValueError("Declared ONNX observation/action names are absent from the graph")
        expected = sum(b.size for b in self.spec.observation)
        shape = self._input_meta[self.obs_input].shape
        if len(shape) != 2 or isinstance(shape[1], int) and shape[1] != expected:
            raise ValueError(f"ONNX observation shape {shape} conflicts with declared width {expected}")
        state_inputs, state_outputs = ({i for i, _ in self.spec.state_io}, {o for _, o in self.spec.state_io})
        if not state_inputs <= self._input_meta.keys() or not state_outputs <= self._output_names:
            raise ValueError("state_io names must exist in the ONNX graph")
        undeclared = set(self._input_meta) - {self.obs_input} - state_inputs
        if undeclared:
            raise ValueError(f"Required ONNX inputs are not declared as state_io: {sorted(undeclared)}")
        self._period = 1.0 / self.spec.control_hz
        effective_providers = (list(self.session.get_providers())
                               if hasattr(self.session, "get_providers") else list(providers))
        self._runtime = {
            "onnxruntime": _package_version("onnxruntime"),
            "onnx": _package_version("onnx"),
            "providers_requested": [str(item) for item in providers],
            "providers_effective": [str(item) for item in effective_providers],
        }
        self._refresh_provenance()

    def _effective_state_shapes(self) -> dict[str, tuple[int, ...]]:
        declared = dict(self.spec.state_shapes)
        state = getattr(self, "_state", {})
        shapes: dict[str, tuple[int, ...]] = {}
        for input_name, _ in self.spec.state_io:
            if input_name in state:
                dims = tuple(int(d) for d in state[input_name].shape)
            else:
                dims = declared.get(input_name, tuple(self._input_meta[input_name].shape))
            shapes[input_name] = tuple(int(d) if isinstance(d, int) and d > 0 else 0
                                       for d in dims)
        return shapes

    def _refresh_provenance(self) -> None:
        contract = self.spec.to_contract(
            observation_input=self.obs_input, action_output=self.action_output,
            state_shapes=self._effective_state_shapes())
        self.provenance = {
            "provenance_schema": PROVENANCE_SCHEMA,
            "spec": repr(self.spec),
            "model_path": str(self._model_path),
            "model_sha256": self._model_digest,
            "checkpoint": {
                "path": str(self._model_path),
                "sha256": self._model_digest,
                "size": self._model_size,
            },
            "storage": dict(self._storage),
            "policy_contract_schema": CONTRACT_SCHEMA,
            "policy_contract": contract,
            "policy_contract_sha256": contract_sha256(contract),
            "runtime": dict(self._runtime),
        }

    def reset(self, robot) -> None:
        self.robot = robot
        if len(set(robot.joint_names)) != len(robot.joint_names):
            raise ValueError("Robot joint_names contains duplicate names")
        dt = float(robot.dt)
        ratio = self._period / dt
        if dt <= 0 or dt > self._period or not np.isclose(ratio, round(ratio), rtol=0, atol=1e-9):
            raise ValueError(f"Policy period {self._period:g}s must be an integer multiple of robot.dt {dt:g}s")
        index = {name: i for i, name in enumerate(robot.joint_names)}
        missing = [x for x in self.spec.policy_joints if x not in index]
        if missing:
            raise ValueError(f"Policy joints absent from robot contract: {missing}")
        self._policy_index = np.array([index[x] for x in self.spec.policy_joints], dtype=int)
        self._last_raw = np.zeros(len(self.spec.policy_joints), dtype=np.float32)
        initial = self.spec.initial_command or (0.0,) * self.spec.command_size
        self._command = np.asarray(initial, dtype=np.float32)
        if self._command.shape != (self.spec.command_size,) or not np.isfinite(self._command).all():
            raise ValueError("initial_command must be finite and match command_size")
        self._state: dict[str, np.ndarray] = {}
        declared_shapes = dict(self.spec.state_shapes)
        for input_name, _ in self.spec.state_io:
            meta = self._input_meta[input_name]
            dynamic = any(not isinstance(d, int) or d <= 0 for d in meta.shape)
            if dynamic and input_name not in declared_shapes:
                raise ValueError(f"Dynamic state input {input_name!r} requires state_shapes declaration")
            if input_name in declared_shapes:
                dims = list(declared_shapes[input_name])
            else:
                dims = [int(d) for d in meta.shape]
            if len(dims) != len(meta.shape) or any(d <= 0 for d in dims):
                raise ValueError(f"Invalid declared state shape for {input_name!r}: {dims}")
            for graph_dim, declared in zip(meta.shape, dims):
                if isinstance(graph_dim, int) and graph_dim > 0 and graph_dim != declared:
                    raise ValueError(f"State shape for {input_name!r} conflicts with graph")
            dtype = np.float32 if "float" in meta.type else np.int64
            self._state[input_name] = np.zeros(dims, dtype=dtype)
        self._last_eval_t: float | None = None
        self._held = np.zeros(len(robot.joint_names), dtype=float)
        self._refresh_provenance()

    def set_command(self, command: Sequence[float]) -> None:
        value = np.asarray(command, dtype=np.float32).reshape(-1)
        if value.shape != self._command.shape or not np.isfinite(value).all():
            raise ValueError(f"Expected finite command shape {self._command.shape}, got {value.shape}")
        self._command = value.copy()

    def _block(self, block: ObservationBlock, observation: dict) -> np.ndarray:
        if block.key == "last_action":
            value = self._last_raw
        elif block.key == "command":
            value = self._command
            # Record the exact array copied into the network input, not merely the setter.
            self.last_consumed_command = np.asarray(value, dtype=np.float64).copy()
        else:
            if block.key not in observation:
                raise KeyError(f"ONNX policy requires observation field {block.key!r}")
            value = np.asarray(observation[block.key], dtype=np.float32).reshape(-1)
            joint_ordered = block.joint_ordered
            if joint_ordered is None:
                joint_ordered = block.key in ("joint_pos_rel_home", "joint_pos", "joint_vel")
            if joint_ordered:
                if value.size != len(self.robot.joint_names):
                    raise ValueError(
                        f"Joint-ordered observation block {block.key!r} must contain "
                        f"{len(self.robot.joint_names)} robot joints, got {value.size}")
                value = value[self._policy_index]
        if value.size != block.size:
            raise ValueError(f"Observation block {block.key!r}: expected {block.size}, got {value.size}")
        scale = np.asarray(block.scale, dtype=np.float32)
        if scale.ndim and scale.size != block.size:
            raise ValueError(f"Scale for {block.key!r} has width {scale.size}, expected {block.size}")
        return value * scale

    def assemble_observation(self, observation: dict) -> np.ndarray:
        value = np.concatenate([self._block(b, observation) for b in self.spec.observation]).reshape(1, -1)
        if not np.isfinite(value).all():
            raise ValueError("Assembled ONNX observation contains non-finite values")
        return value

    def act(self, observation: dict):
        t = float(observation.get("t", 0.0))
        due = self._last_eval_t is None or t + 1e-12 >= self._last_eval_t + self._period
        if due:
            feeds = {self.obs_input: self.assemble_observation(observation).astype(np.float32), **self._state}
            names = [self.action_output, *(o for _, o in self.spec.state_io)]
            values = self.session.run(names, feeds)
            raw = np.asarray(values[0], dtype=np.float32).reshape(-1)
            if raw.size != len(self.spec.policy_joints) or not np.isfinite(raw).all():
                raise ValueError(f"Policy returned invalid action shape/value: {raw.shape}")
            self._last_raw = raw.copy()  # recurrence observes raw policy output, before scaling
            for (input_name, _), value in zip(self.spec.state_io, values[1:]):
                self._state[input_name] = np.asarray(value)
            if self.spec.output_mode == "raw_offset":
                policy_offsets = raw.astype(float) * self.spec.action_scale
            else:
                policy_offsets = raw.astype(float) * self.spec.action_scale - self.robot.home[self._policy_index]
            self._held[:] = 0.0
            self._held[self._policy_index] = policy_offsets
            self._last_eval_t = t
        return self._JointCommand(self._held.copy(), self.robot.joint_names)


def register_onnx_controller(key: str = "onnx", *, description: str = "Declared ONNX position policy") -> None:
    """Explicit opt-in registration; importing this module has no registry side effect."""
    from openmotion.runtime import register_controller
    register_controller(key, lambda spec, **kw: OnnxPolicyController(spec, **kw),
                        description=description, implementation="onnxruntime")