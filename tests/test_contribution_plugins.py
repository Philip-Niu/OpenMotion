"""Plugin loader provenance, atomic rollback, and task identity tests."""
import hashlib
import sys
from pathlib import Path

import pytest

from openmotion import plugins, runtime, tasks
from openmotion.plugins import (
    canonical_task_identity,
    canonical_task_sha256,
    load_plugin,
    load_plugins,
    plugin_source_bytes,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def restore_registries():
    controllers = dict(runtime._CONTROLLERS)
    task_snapshot = tasks.snapshot_tasks()
    cache = dict(plugins._PLUGIN_CACHE)
    modules = set(sys.modules)
    yield
    runtime._CONTROLLERS.clear()
    runtime._CONTROLLERS.update(controllers)
    tasks.restore_tasks(task_snapshot)
    plugins._PLUGIN_CACHE.clear()
    plugins._PLUGIN_CACHE.update(cache)
    for name in set(sys.modules) - modules:
        if name.startswith("openmotion_external_"):
            sys.modules.pop(name, None)


def _controller_plugin(key, suffix=""):
    return (
        "from openmotion.runtime import register_controller\n"
        "class Hold:\n"
        "    def reset(self, robot): self.robot = robot\n"
        "    def act(self, observation):\n"
        "        raise RuntimeError('not called in loader tests')\n"
        f"register_controller({key!r}, Hold, description='loader test')\n"
        f"{suffix}"
    )


def _task_plugin(task_id, suffix=""):
    return (
        "from openmotion.tasks import TaskSpec, register_task\n"
        "class Noop:\n"
        "    def reset(self, robot, observation): pass\n"
        "    def finalize(self, robot, observation, **kwargs):\n"
        "        from openmotion.tasks import TaskEvaluation\n"
        "        return TaskEvaluation(False, {}, 'noop')\n"
        "def factory(**parameters): return Noop()\n"
        f"register_task(TaskSpec({task_id!r}, factory, 'loader test task'))\n"
        f"{suffix}"
    )


def _both_plugin(controller_key, task_id, suffix=""):
    return (
        "from openmotion.runtime import register_controller\n"
        "from openmotion.tasks import TaskSpec, register_task\n"
        "class Hold:\n"
        "    pass\n"
        "class Noop:\n"
        "    def reset(self, robot, observation): pass\n"
        "    def finalize(self, robot, observation, **kwargs):\n"
        "        from openmotion.tasks import TaskEvaluation\n"
        "        return TaskEvaluation(False, {}, 'noop')\n"
        "def factory(**parameters): return Noop()\n"
        f"register_controller({controller_key!r}, Hold, description='loader test')\n"
        f"register_task(TaskSpec({task_id!r}, factory, 'loader test task'))\n"
        f"{suffix}"
    )


def _write(path, text):
    path.write_text(text, encoding="utf8")
    return path

def test_legacy_record_shape_unchanged_and_schema2_opt_in(tmp_path):
    path = _write(tmp_path / "both.py", _both_plugin("both_probe", "both_task_probe"))
    legacy = load_plugins([path])
    assert set(legacy[0]) == {"path", "module", "sha256", "registered_controllers"}
    assert legacy[0]["registered_controllers"] == ["both_probe"]

    contributed = load_plugins([path], record_schema=2)
    record = contributed[0]
    assert record["registered_controllers"] == ["both_probe"]
    assert record["registered_tasks"] == ["both_task_probe"]
    registration = record["task_registrations"][0]
    assert registration["identity"]["task_id"] == "both_task_probe"
    assert "factory_module" not in registration["identity"]
    assert "registration_index" not in registration["identity"]
    assert registration["factory_module"].startswith("openmotion_external_")
    assert isinstance(registration["registration_index"], int)
    task_record = tasks.get_task_record("both_task_probe")
    assert registration["canonical_sha256"] == canonical_task_sha256(task_record)
    assert record["sha256"] == hashlib.sha256(plugin_source_bytes(path)).hexdigest()

def test_failed_import_restores_both_registries_module_and_cache(tmp_path):
    path = _write(tmp_path / "both_fail.py",
                  _both_plugin("rollback_both", "rollback_both_task",
                               "raise RuntimeError('after both registrations')\n"))
    before = dict(runtime._CONTROLLERS)
    before_tasks = tasks.snapshot_tasks()
    before_cache = dict(plugins._PLUGIN_CACHE)
    with pytest.raises(RuntimeError, match="after both registrations"):
        load_plugin(path)
    assert dict(runtime._CONTROLLERS) == before
    assert tasks.snapshot_tasks() == before_tasks
    assert plugins._PLUGIN_CACHE == before_cache
    assert not any(getattr(module, "__file__", None) == str(path.resolve())
                   for module in sys.modules.values())


def test_plugin_list_is_atomic_across_registry_and_task_state(tmp_path):
    good = _write(tmp_path / "good.py", _both_plugin("list_good", "list_good_task"))
    bad = _write(tmp_path / "bad.py", _both_plugin(
        "list_bad", "list_bad_task", "raise RuntimeError('list failure')\n"))
    before_cache = dict(plugins._PLUGIN_CACHE)
    with pytest.raises(RuntimeError, match="list failure"):
        load_plugins([good, bad])
    assert "list_good" not in {entry.key for entry in runtime.list_controllers()}
    assert "list_good_task" not in tasks.task_ids()
    assert "list_bad" not in {entry.key for entry in runtime.list_controllers()}
    assert "list_bad_task" not in tasks.task_ids()
    assert plugins._PLUGIN_CACHE == before_cache
    assert not any(getattr(module, "__file__", None) in {str(good.resolve()), str(bad.resolve())}
                   for module in sys.modules.values())


def test_duplicate_ids_cannot_replace_builtins(tmp_path):
    original = dict(runtime._CONTROLLERS)["stand"]
    controller = _write(tmp_path / "dup_controller.py", _controller_plugin("stand"))
    with pytest.raises(ValueError, match="already registered"):
        load_plugin(controller)
    assert dict(runtime._CONTROLLERS)["stand"] is original

    task_source = (
        "from openmotion.tasks import TaskSpec, register_task\n"
        "def factory(**parameters): return object()\n"
        "register_task(TaskSpec('stand', factory, 'builtin override attempt'))\n")
    task_path = _write(tmp_path / "dup_task.py", task_source)
    with pytest.raises(Exception, match="already registered"):
        load_plugin(task_path)
    assert tasks.get_task_record("stand").factory_module == "openmotion.tasks"


def test_cached_provenance_and_changed_bytes(tmp_path):
    path = _write(tmp_path / "cached.py", _both_plugin("cache_key", "cache_task"))
    first = load_plugin(path)
    second = load_plugin(path)
    assert first is second
    assert first.registered_tasks == ("cache_task",)
    assert first.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()

    path.write_text(path.read_text(encoding="utf8") + "\n# changed\n", encoding="utf8")
    with pytest.raises(RuntimeError, match="fresh process"):
        load_plugin(path)
    assert first.registered_tasks == ("cache_task",)


def test_canonical_task_identity_excludes_module_and_registration_index():
    record = tasks.get_task_record("stand")
    from dataclasses import replace
    left = replace(record, factory_module="module_a", registration_index=1)
    right = replace(record, factory_module="module_b", registration_index=99)
    assert canonical_task_identity(left) == canonical_task_identity(right)
    assert canonical_task_sha256(left) == canonical_task_sha256(right)
