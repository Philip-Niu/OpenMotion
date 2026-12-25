"""Registry discovery stays lightweight; optional implementations remain real."""
import subprocess
import sys
import types

import pytest

from openmotion.runtime import list_controllers, make_controller


def test_runtime_discovery_does_not_import_optional_implementations():
    # Use a fresh interpreter so test collection cannot preload optional modules.
    script = """
import sys
from openmotion.runtime import list_controllers
keys = {entry.key for entry in list_controllers()}
assert {'kinematic_qp', 'playground', 'agile'} <= keys
for name in ('scipy', 'safetensors', 'onnxruntime', 'openmotion.control.kinematic_qp',
             'openmotion.policies.playground', 'openmotion.policies.agile'):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("key,module,class_name,args,kwargs", [
    ("kinematic_qp", "openmotion.control.kinematic_qp", "KinematicQPController", (), {"cartesian_weight": 4.}),
    ("playground", "openmotion.policies.playground", "PlaygroundController", ("unitree_go1",), {"command": (.2, 0., 0.)}),
    ("agile", "openmotion.policies.agile", "AgileController", (), {"forward_speed": .2}),
])
def test_factory_loads_declared_implementation_lazily(monkeypatch, key, module, class_name, args, kwargs):
    calls = []
    expected = object()
    def constructor(*received_args, **received_kwargs):
        calls.append((received_args, received_kwargs))
        return expected
    replacement = types.ModuleType(module)
    setattr(replacement, class_name, constructor)
    monkeypatch.setitem(sys.modules, module, replacement)
    parameters = {**kwargs, **({"robot_key": args[0]} if args else {})}
    assert make_controller(key, **parameters) is expected
    assert calls == [(args, kwargs)]


def test_real_qp_factory_needs_no_robot_to_construct():
    pytest.importorskip("scipy")
    from openmotion.control.kinematic_qp import KinematicQPController
    controller = make_controller("kinematic_qp", max_joint_speed=3.)
    assert isinstance(controller, KinematicQPController)
    assert controller.max_joint_speed == 3.


def test_real_agile_factory_declares_its_session_constraint_without_loading_assets():
    from openmotion.policies.agile import AgileController
    controller = make_controller("agile", forward_speed=.2)
    assert isinstance(controller, AgileController)
    assert controller.frequency == 50.
    assert not hasattr(controller, "session")
    entry = next(item for item in list_controllers() if item.key == "agile")
    assert "AgileRobotSession" in entry.description


def test_registry_does_not_invent_catalog_or_training_algorithm_plugins():
    keys = {entry.key for entry in list_controllers()}
    assert not {"ppo", "PPO", "mppi", "cem_mpc", "wbc"} & keys
