"""OpenMotion: reusable bodies, controllers, tasks and physical experiments.

The public contribution runner is openmotion.experiments.run_experiment.
Controller compatibility is declared through joint, action, observation,
command, resource and clock contracts. Optional integrations retain their
native dependencies and physical execution semantics.

GENERATIONS preserves four legacy module-import groups. The catalog separately
organizes dated methods along complementary technical development routes;
module availability does not imply a qualified robot/controller deployment.
"""

from __future__ import annotations

__version__ = "0.4.11"
__all__ = [
    "__version__",
    "GENERATIONS",
    "list_generations",
    "load_generation",
    "list_recipes",
    "get_recipe",
    "run_experiment",
]

# Generation module registry: string key -> (import path, summary); lazy-loaded so
# lightweight environments without torch or optional simulators can import cleanly.
GENERATIONS = {
    "1-classic": ("openmotion.control.gen1_classic", "Templates & feedback: ZMP / LIPM / preview / capture point"),
    "2-opt": ("openmotion.control.gen2_opt", "Predictive optimization: QP-WBC / convex MPC / centroidal MPC"),
    "3-rl": ("openmotion.control.gen3_rl", "Reward-driven RL: PPO / AMP / teacher-student / sim-to-real"),
    "4-retarget": ("openmotion.control.gen4_retarget", "Motion imitation & data-driven control: retargeting / tracking / world models"),
}


def list_generations() -> list[tuple[str, str]]:
    """Return the four registered control-family import entries as (key, summary)."""
    return [(k, v[1]) for k, v in GENERATIONS.items()]


def load_generation(key: str):
    """Lazily import a control-family module by registry key (e.g., ``'1-classic'``)."""
    import importlib

    if key not in GENERATIONS:
        raise KeyError(f"Unknown control generation {key!r}; expected one of {list(GENERATIONS)}")
    return importlib.import_module(GENERATIONS[key][0])


def __getattr__(name: str):
    """Lazily expose top-level public SDK entry points."""
    if name in ("list_recipes", "get_recipe"):
        from . import recipes
        return getattr(recipes, name)
    if name == "run_experiment":
        from .experiments import run_experiment
        return run_experiment
    raise AttributeError(f"module 'openmotion' has no attribute {name!r}")
