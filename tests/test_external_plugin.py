"""External plugin loading is explicit, provenance-bearing, and transactional."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from openmotion.plugins import load_plugin, load_plugins
from openmotion.runtime import list_controllers

ROOT = Path(__file__).resolve().parents[1]
MINIMAL_MODEL = """<mujoco><option timestep="0.002" gravity="0 0 0"/>
    <worldbody><geom type="plane" size="2 2 .1"/>
    <body name="base" pos="0 0 .5"><freejoint/>
      <geom type="sphere" size=".04" mass="1"/>
      <body name="left_foot" pos="0 .05 -.3"><joint name="left_knee" range="-1 1"/>
        <geom type="box" size=".04 .02 .01" mass=".1"/></body>
      <body name="right_foot" pos="0 -.05 -.3"><joint name="right_knee" range="-1 1"/>
        <geom type="box" size=".04 .02 .01" mass=".1"/></body>
    </body></worldbody>
    <actuator><position joint="left_knee" kp="10"/><position joint="right_knee" kp="10"/></actuator>
    </mujoco>"""


@pytest.fixture(autouse=True)
def restore_plugin_state():
    from openmotion import plugins, runtime
    registry = dict(runtime._CONTROLLERS)
    cache = dict(plugins._PLUGIN_CACHE)
    modules = set(sys.modules)
    yield
    runtime._CONTROLLERS.clear()
    runtime._CONTROLLERS.update(registry)
    plugins._PLUGIN_CACHE.clear()
    plugins._PLUGIN_CACHE.update(cache)
    for name in set(sys.modules) - modules:
        if name.startswith("openmotion_external_"):
            sys.modules.pop(name, None)


def _key_map():
    return {entry.key: entry for entry in list_controllers()}


def _simple_plugin(key, suffix=""):
    return (
        "from openmotion.runtime import register_controller\n"
        "class Hold:\n"
        "    pass\n"
        f"register_controller({key!r}, Hold, description='test')\n"
        f"{suffix}"
    )


def _write_model(tmp_path):
    path = tmp_path / "robot.xml"
    path.write_text(MINIMAL_MODEL, encoding="utf8")
    return path


def test_repeated_load_is_stable_and_changed_source_requires_fresh_process(tmp_path):
    key = "repeated_cache_probe"
    source = tmp_path / "plugin.py"
    source.write_text(_simple_plugin(key), encoding="utf8")

    first = load_plugin(source)
    second = load_plugin(source)

    assert second == first
    assert first.registered_controllers == (key,)
    assert second.registered_controllers == (key,)
    assert _key_map()[key] is not None

    source.write_text(source.read_text(encoding="utf8") + "\n# changed source\n", encoding="utf8")
    with pytest.raises(RuntimeError, match="fresh process"):
        load_plugin(source)
    assert first.registered_controllers == (key,)


def test_equal_bytes_at_distinct_paths_have_distinct_module_identity(tmp_path):
    payload = (
        "from pathlib import Path\n"
        "from openmotion.runtime import register_controller\n"
        "class Hold:\n"
        "    pass\n"
        "register_controller('path_identity_' + Path(__file__).stem, Hold, description='test')\n"
    )
    first_path = tmp_path / "alpha.py"
    second_path = tmp_path / "beta.py"
    first_path.write_text(payload, encoding="utf8")
    second_path.write_text(payload, encoding="utf8")

    first = load_plugin(first_path)
    second = load_plugin(second_path)

    assert first.sha256 == second.sha256
    assert first.module != second.module
    assert first.registered_controllers == ("path_identity_alpha",)
    assert second.registered_controllers == ("path_identity_beta",)
    assert {"path_identity_alpha", "path_identity_beta"} <= set(_key_map())


def test_failed_import_rolls_back_registry_module_and_cache(tmp_path):
    key = "rollback_probe"
    before = _key_map()
    source = tmp_path / "rollback.py"
    source.write_text(
        _simple_plugin(key, "raise RuntimeError('failed after registration')\n"),
        encoding="utf8",
    )

    with pytest.raises(RuntimeError, match="failed after registration"):
        load_plugin(source)

    assert _key_map() == before
    assert not any(getattr(module, "__file__", None) == str(source.resolve())
                   for module in sys.modules.values())

    source.write_text(_simple_plugin(key), encoding="utf8")
    retried = load_plugin(source)
    assert retried.registered_controllers == (key,)


def test_duplicate_builtin_key_fails_without_replacing_original(tmp_path):
    original = _key_map()["stand"]
    source = tmp_path / "duplicate_builtin.py"
    source.write_text(_simple_plugin("stand"), encoding="utf8")

    with pytest.raises(ValueError, match="already registered"):
        load_plugin(source)

    assert _key_map()["stand"] is original
    assert not any(getattr(module, "__file__", None) == str(source.resolve())
                   for module in sys.modules.values())

    source.write_text(_simple_plugin("duplicate_builtin_recovered"), encoding="utf8")
    recovered = load_plugin(source)
    assert recovered.registered_controllers == ("duplicate_builtin_recovered",)


def test_load_plugins_preflights_invalid_and_duplicate_paths_before_import(tmp_path):
    key = "preflight_probe"
    good = tmp_path / "good.py"
    good.write_text(_simple_plugin(key), encoding="utf8")

    with pytest.raises(FileNotFoundError):
        load_plugins([good, tmp_path / "missing.py"])
    assert key not in _key_map()

    with pytest.raises(ValueError, match="duplicate plugin declaration"):
        load_plugins([good, good])
    assert key not in _key_map()

    wrong_suffix = tmp_path / "plugin.txt"
    wrong_suffix.write_text(_simple_plugin(key), encoding="utf8")
    with pytest.raises(ValueError, match="Python file"):
        load_plugins([wrong_suffix, good])
    assert key not in _key_map()


def test_existing_nonempty_output_is_refused_before_plugin_execution(tmp_path):
    marker = tmp_path / "plugin_executed"
    plugin = tmp_path / "side_effect.py"
    plugin.write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('executed', encoding='utf8')\n"
        + _simple_plugin("output_refusal_probe"),
        encoding="utf8",
    )
    output = tmp_path / "run"
    output.mkdir()
    (output / "existing.txt").write_text("keep", encoding="utf8")
    config = {"schema_version": 1, "plugins": [str(plugin)],
              "robots": [{"id": "custom"}], "controllers": [{"id": "stand"}]}

    from openmotion.experiments import run_experiment
    with pytest.raises(FileExistsError, match="overwrite"):
        run_experiment(config, output)

    assert not marker.exists()
    assert "output_refusal_probe" not in _key_map()


def test_invalid_plugin_fails_without_creating_run_directory(tmp_path):
    plugin = tmp_path / "invalid.py"
    plugin.write_text("this is not valid python !!!\n", encoding="utf8")
    output = tmp_path / "invalid_run"
    config = {"schema_version": 1, "plugins": [str(plugin)],
              "robots": [{"id": "custom"}], "controllers": [{"id": "stand"}]}

    from openmotion.experiments import run_experiment
    with pytest.raises(SyntaxError):
        run_experiment(config, output)
    assert not output.exists()


def test_cli_run_records_exact_plugin_bytes_and_rejects_bad_runtime_actions(tmp_path):
    model = _write_model(tmp_path)
    plugin = tmp_path / "bad_actions.py"
    plugin.write_text(
        "import numpy as np\n"
        "from openmotion.runtime import JointCommand, register_controller\n"
        "class BadOrder:\n"
        "    def reset(self, robot): self.robot = robot\n"
        "    def act(self, observation):\n"
        "        return JointCommand(np.zeros_like(self.robot.home), self.robot.joint_names[::-1])\n"
        "class BadShape:\n"
        "    def reset(self, robot): self.robot = robot\n"
        "    def act(self, observation):\n"
        "        return JointCommand(np.zeros(3), self.robot.joint_names)\n"
        "class BadNaNDtype:\n"
        "    def reset(self, robot): self.robot = robot\n"
        "    def act(self, observation):\n"
        "        offsets = np.zeros_like(self.robot.home)\n"
        "        offsets[0] = np.nan\n"
        "        return JointCommand(offsets, self.robot.joint_names)\n"
        "register_controller('bad_order', BadOrder, description='test')\n"
        "register_controller('bad_shape', BadShape, description='test')\n"
        "register_controller('bad_nan', BadNaNDtype, description='test')\n",
        encoding="utf8",
    )
    plugin_bytes = plugin.read_bytes()
    config = {
        "schema_version": 1,
        "name": "plugin_hardening_cli",
        "plugins": [str(plugin.resolve())],
        "robots": [{"id": "custom", "model_path": str(model.resolve())}],
        "controllers": [{"id": "bad_order"}, {"id": "bad_shape"}, {"id": "bad_nan"}],
        "simulation": {"dt": 0.005, "settle_time": 0.0},
        "evaluation": {"task": "stand", "duration_s": 0.005, "seeds": [0],
                       "stop_on_fall": True},
    }
    config_path = tmp_path / "experiment.json"
    config_path.write_text(json.dumps(config), encoding="utf8")
    output = tmp_path / "cli_run"
    completed = subprocess.run(
        [sys.executable, "-m", "openmotion", "--root", str(ROOT), "run",
         str(config_path), "--output", str(output)],
        cwd=ROOT, text=True, capture_output=True,
    )
    assert completed.returncode == 1, completed.stdout + completed.stderr

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf8"))
    assert len(manifest["plugins"]) == 1
    record = manifest["plugins"][0]
    assert record["path"] == str(plugin.resolve())
    assert record["sha256"] == hashlib.sha256(plugin_bytes).hexdigest()
    assert record["registered_controllers"] == ["bad_nan", "bad_order", "bad_shape"]

    rows = [json.loads(line) for line in (output / "runs.jsonl").read_text(
        encoding="utf8").splitlines()]
    assert {row["controller"] for row in rows} == {"bad_nan", "bad_order", "bad_shape"}
    assert all(row["status"] == "error" for row in rows)
    errors = {row["controller"]: row["error"] for row in rows}
    assert "order" in errors["bad_order"]
    assert "shape" in errors["bad_shape"]
    assert "finite" in errors["bad_nan"]
