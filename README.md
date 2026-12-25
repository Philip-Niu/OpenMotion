# OpenMotion

**Open Infrastructure for Building and Benchmarking Legged Controllers**  
Fortune AI · [中文](README.zh-CN.md) · [Architecture](docs/ARCHITECTURE.md) · [Quickstart](docs/quickstart.en.md) · [Contributing](CONTRIBUTING.md)

A walking policy can remain upright for an entire trial while drifting off course. OpenMotion binds the body model, command interface, control clock, reset rules, and task criteria into explicit contracts alongside recorded outcomes. Researchers can swap one component, such as adding corridor guidance on yaw rate, while holding the trained policy and initial states fixed.

## Three Modules

| Module | Scope in this repository | Primary entry point |
| --- | --- | --- |
| **OpenMotion-Zoo** | Structured catalog of 34 legged platforms, 55 methods and components, and 226 verified references, separating catalog coverage from local asset availability. | `python -m openmotion list bodies`<br>`python -m openmotion controllers`<br>`python -m openmotion methods --scope execution --id supermimic --json` |
| **OpenMotion-Infra** | Unified body, controller, and task contracts; deterministic MuJoCo rollout execution; portable bundle export, validation, replay, and offline comparison. | `python -m openmotion doctor`<br>`python examples/run_and_replay.py` |
| **OpenMotion-Study** | Zero-dependency recomputation of the 8-biped, 15-configuration, 6-task benchmark (4,500 scored trials) plus verified reference training recipes for velocity control and motion tracking. | `python benchmarks/six_tasks/reproduce.py`<br>`python -m openmotion recipes` |

## Repository Map

| Path | Contents |
| --- | --- |
| `openmotion/` | Core Python library, CLI (`python -m openmotion`), contract validators, simulation wrappers, and catalog JSON schemas. |
| `benchmarks/six_tasks/` | Self-contained 90-cell summary data and Python standard-library script to reproduce Table 6 and Wilson intervals. |
| `configs/recipes/` | Verified reference training recipes (`openmotion_locomotion_ref.json`, `openmotion_supermimic_ref.json`, `multigen_4layer_protocol.json`). |
| `examples/` | Runnable CPU smoke test (`run_and_replay.py`), minimal body/controller/task plugin templates, and protocol definitions. |
| `integrations/` | External controller interface adapter (`baseline_walking_controller/ordered_adapter.py`). |
| `tools/` | Research training, evaluation, asset conversion, and audit scripts ([index](tools/README.md)). |
| `docs/` | Bilingual quickstarts, architecture guide, SDK contracts, and integration tutorials. |
| `tests/` | Core CPU unit and contract test suite (`pytest -m core`). |

## 1. Install and Run a Minimal Experiment

Use Python 3.12 in a clean virtual environment. The bundled example runs a motorized joint across two reset seeds with its own XML model, controller, and task, requiring no GPU or external downloads.

```bash
python -m pip install -e .
python -m openmotion doctor
python examples/run_and_replay.py
```

The script prints the output directory and confirms bit-exact replay agreement against the original rollout. For walking deployments that use external robot models or policy weights, see the [Quickstart Guide](docs/quickstart.en.md).

## 2. Recompute the Six-Task Benchmark

```bash
python benchmarks/six_tasks/reproduce.py
python -m openmotion site --execute --output openmotion.html
```

The first command uses only the Python standard library. The second builds a standalone offline HTML table. Each configuration pools 50 held-out initial states across six tasks. **OL** sends preset velocity commands, while **CG** closes a heading and lateral-offset loop onto yaw rate; both retain joint feedback.

| Robot and controller | OL passes | CG passes | OL upright |
| --- | ---: | ---: | ---: |
| Booster T1 · Playground | 0/300 | 245/300 | 196/300 |
| Apollo · Playground | 147/300 | 225/300 | 288/300 |
| Unitree G1 · AGILE | 212/300 | 216/300 | 233/300 |

These scripts verify and aggregate the published cell summaries. Rerunning all 4,500 underlying simulations additionally requires third-party robot models, checkpoints, and native runtimes obtained separately under their own licenses. See [Protocol and Provenance](benchmarks/six_tasks/README.md).

## 3. Explore the Zoo, Recipes, and Plugins

```bash
python -m openmotion list bodies
python -m openmotion controllers
python -m openmotion recipes
python -m openmotion methods --scope execution --id supermimic --json
```

- Extend OpenMotion with a new [body](docs/integrate_a_body.md), [controller](docs/integrate_a_controller.md), or [task](docs/integrate_a_benchmark.md) using the [contributor plugin example](examples/general/contributor_roundtrip/plugin.py).
- Inspect the verified [locomotion](configs/recipes/openmotion_locomotion_ref.json) and [motion-tracking](configs/recipes/openmotion_supermimic_ref.json) recipes.
- See [Network and Assets](docs/community/network-and-assets.md) for the exact boundary between bundled code and locally provided third-party assets.

## 4. Test, License, and Citation

```bash
python -m pip install pytest
python -m pytest -m core -q
```

Core code is licensed under [Apache-2.0](LICENSE) (see [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Citation metadata is provided in [CITATION.cff](CITATION.cff).
