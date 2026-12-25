<div align="center">

# OpenMotion

**Open Infrastructure for Building and Benchmarking Legged Controllers**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-167A80.svg)](#1-quickstart-cpu-only-zero-downloads)
[![MuJoCo](https://img.shields.io/badge/Physics-MuJoCo%203.3%2B-2F6CA3.svg)](#1-quickstart-cpu-only-zero-downloads)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-4A8B57.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Version-0.4.11-4E5F6B.svg)](pyproject.toml)

**Fortune AI** &nbsp;·&nbsp; [中文文档](README.zh-CN.md) &nbsp;·&nbsp; [Quickstart](docs/quickstart.en.md) &nbsp;·&nbsp; [Architecture](docs/ARCHITECTURE.md) &nbsp;·&nbsp; [Benchmark Data](benchmarks/six_tasks/README.md) &nbsp;·&nbsp; [Tools Index](tools/README.md) &nbsp;·&nbsp; [Contributing](CONTRIBUTING.md)

<br>

<img src="docs/assets/figures/overview_en.png" alt="OpenMotion overview: OpenMotion-Zoo, OpenMotion-Infra, and OpenMotion-Study" width="100%">

</div>

A walking policy can stay upright for an entire trial while still drifting off course. **OpenMotion** binds robot descriptions, controller interfaces, control clocks, reset rules, and task criteria into explicit contracts alongside recorded outcomes. Researchers can change one factor at a time, such as adding heading and cross-track feedback on yaw rate, while holding the trained policy, physics model, and initial states fixed.

---

## Three Connected Modules

| Module | What is included here | Primary entry points |
| --- | --- | --- |
| **OpenMotion-Zoo** | Machine-readable catalog of **34 legged platforms**, **55 control methods and components**, and **226 verified references**, separating catalog coverage from local asset availability. | `python -m openmotion list bodies`<br>`python -m openmotion controllers`<br>`python -m openmotion methods --scope execution --id supermimic --json` |
| **OpenMotion-Infra** | Unified body, controller, and task contracts; deterministic MuJoCo rollouts; portable experiment bundle export, preflight validation, bit-exact replay, and offline comparison. | `python -m openmotion doctor`<br>`python examples/run_and_replay.py` |
| **OpenMotion-Study** | Zero-dependency recomputation of the **8-biped, 15-configuration, 6-task** benchmark (**4,500 held-out trials**) plus verified reference training recipes for velocity control and motion tracking. | `python benchmarks/six_tasks/reproduce.py`<br>`python -m openmotion recipes` |

---

## Highlight: Legged Control & Platform Research Map (`OpenMotion-Zoo`)

<p align="center">
  <img src="docs/assets/figures/research_map_en.webp" alt="OpenMotion-Zoo chronological research map of 55 legged control methods and 34 humanoid and biped platforms (1970–2026)" width="100%">
</p>

Built from **226 verified publications**, the map traces **(a) 55 legged control methods** across five technical lineages (analytical templates & feedback, model-based predictive optimization, reward-driven RL, motion imitation & tracking, and world-model / general-purpose policies) above **(b) 34 legged platforms** stratified by openness tier (open hardware designs, open software & simulation models, and commercial/closed platforms). Every entry in `openmotion/catalog/` records explicit observation, action, and interface contracts alongside its upstream source.

---

## 1. Quickstart (CPU-Only, Zero Downloads)

Use Python 3.12 in a clean virtual environment. The bundled example runs a motorized joint across two reset seeds with its own XML model, controller, and task, requiring no GPU or external downloads.

```bash
python -m pip install -e .
python -m openmotion doctor
python examples/run_and_replay.py
```

`examples/run_and_replay.py` executes the full **`run` → `bundle-export` → `bundle-check` → `bundle-run` → `compare`** loop and verifies bit-exact trace agreement between the original rollout and its replayed bundle. For walking deployments that use external robot models or policy weights, see the [Quickstart Guide](docs/quickstart.en.md).

---

## 2. System Architecture (`OpenMotion-Infra`)

<p align="center">
  <img src="docs/assets/figures/architecture_en.png" alt="OpenMotion-Infra architecture and minimal adapter contract" width="96%">
</p>

OpenMotion separates semantic specification from physics execution through a minimal four-method adapter contract (`reset`, `observe`, `act`, `step^k`), reducing pairwise integration effort from $O(NBM)$ to $O(N + B + M)$ across $N$ controllers, $B$ bodies, and $M$ tasks:

- **Pre-execution contract checks**: verify named joint bijections, coordinate frames, quaternion conventions, typed action targets (position, velocity, torque), and integer control-to-physics clock ratios before stepping physics.
- **Portable experiment bundles**: package configuration, model digests, plugin references, initial seeds, and traces so third parties can validate (`bundle-check`), replay (`bundle-run`), and compare (`compare`) runs offline.
- **Documentation**: [Architecture](docs/ARCHITECTURE.md) · [Plugin Contracts](docs/community/plugin-contracts.md) · [Asynchronous Commands](docs/asynchronous_commands.md) · [Seed Policy](docs/community/seed-policy.md).

---

## 3. Benchmark & Empirical Highlights (`OpenMotion-Study`)

### 3.1 Six-Task Cross-Embodiment Benchmark (4,500 Held-Out Trials)

<p align="center">
  <img src="docs/assets/figures/benchmark_six_tasks_en.png" alt="Six-task held-out completion wheel and OL to CG guidance gain" width="100%">
</p>

Reproduce Table 6 directly from the archived 90-cell summary data using only the Python standard library, or generate a standalone offline HTML table:

```bash
python benchmarks/six_tasks/reproduce.py
python -m openmotion site --execute --output openmotion.html
```

Each configuration pools 50 held-out initial states across six tasks (`flat`, `8° ramp`, `steps`, `rough`, `stop/go`, `push`). **OL** sends preset velocity commands, while **CG** closes a heading and lateral-offset feedback loop onto yaw rate; both modes retain joint feedback.

| Robot and controller | OL passes | CG passes | Gain | OL 20 s upright | Flat CoT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Booster T1 · Playground | 0/300 (0.0%) | **245/300 (81.7%)** | +81.7 pp | 65.3% | 0.66 |
| Apollo · Playground | 147/300 (49.0%) | **225/300 (75.0%)** | +26.0 pp | 96.0% | 0.57 |
| Unitree G1 · AGILE | 212/300 (70.7%) | **216/300 (72.0%)** | +1.3 pp | 77.7% | 0.30 |
| Berkeley · Playground | 26/300 (8.7%) | **190/300 (63.3%)** | +54.7 pp | 86.3% | 1.44 |
| Unitree H1-2 · Unitree RL | 0/300 (0.0%) | **168/300 (56.0%)** | +56.0 pp | 80.7% | 0.18 |

> See [benchmarks/six_tasks/README.md](benchmarks/six_tasks/README.md) for the full 15-configuration protocol, Wilson 95% intervals, and SHA-256 provenance. Rerunning the 4,500 underlying simulations requires external robot models, checkpoints, and native runtimes obtained separately under their own licenses.

### 3.2 Cross-Paradigm Physical Frontier (Four Control Families)

<p align="center">
  <img src="docs/assets/figures/paradigm_tradeoffs_en.png" alt="Compute-energy frontier and graded impulse robustness across four control families" width="100%">
</p>

Under shared physical instrumentation, the four control families—**Templates & Feedback** (BWC), **Model-Based MPC** (OCS2 / QP), **Reward-Driven RL**, and **Imitation & World Models** (TWIST2 / SuperMimic)—occupy distinct regimes of single-thread CPU latency, mechanical cost of transport (CoT), and graded lateral push survival (`0 → 50 N·s`).

### 3.3 Controlled Training Ablations & Reference Recipes

<p align="center">
  <img src="docs/assets/figures/supermimic_study_en.png" alt="SuperMimic five-axis controlled ablation, push survival, Pareto frontier, and second-motion transfer" width="100%">
</p>

Inspect both verified reference recipes shipped in `configs/recipes/`:

```bash
python -m openmotion recipes
```

- **`OpenMotion-Locomotion-Ref`** ([config](configs/recipes/openmotion_locomotion_ref.json)): blind flat-ground Unitree G1 velocity policy trained with `mjlab`, reaching **92.5% (37/40)** survival across flat and mixed terrains with **0.208 m/s** planar speed RMSE.
- **`OpenMotion-SuperMimic-Ref`** ([config](configs/recipes/openmotion_supermimic_ref.json)): controlled five-axis world-model recipe (`H = 32`, `WM = 4`, 4-step history, uniform sampling) cutting joint RMSE by **74.5%** over `H = 8`, transferring without hyperparameter retuning to a second walk (**-71.1%** joint RMSE, **100%** completion), and achieving **5/5** test completion across six motion regimes.

### 3.4 Multi-Embodiment Physics Rollouts

<p align="center">
  <img src="docs/assets/figures/rollout_filmstrip_en.png" alt="Ten-embodiment MuJoCo true-scale lineup, closed-loop terrain rollouts, and 128 s free-base tracking" width="100%">
</p>

Replayable experiment bundles pair quantitative scores with visual diagnosis across true-scale MuJoCo embodiments from **0.36 m** (MicroDuck) to **1.80 m** (Unitree H1), including closed-loop terrain passes, unedited fall inspection, and continuous **128 s** free-base whole-body tracking on Unitree G1.

---

## 4. Repository Map & Extending OpenMotion (`OpenMotion-Zoo`)

| Path | Role |
| --- | --- |
| [`openmotion/`](openmotion/) | Core Python package, unified CLI (`python -m openmotion`), contract validators, simulation wrappers, and Zoo JSON catalogs. |
| [`benchmarks/six_tasks/`](benchmarks/six_tasks/) | Archived 90-cell benchmark summaries and zero-dependency Table 6 reproduction script (`reproduce.py`). |
| [`configs/recipes/`](configs/recipes/) | Verified training recipes (`openmotion_locomotion_ref.json`, `openmotion_supermimic_ref.json`, `multigen_4layer_protocol.json`). |
| [`examples/`](examples/) | Minimal CPU smoke test (`run_and_replay.py`), custom body/controller/task plugin templates, and protocol configs. |
| [`integrations/`](integrations/) | External solver interface adapter (`baseline_walking_controller/ordered_adapter.py`). |
| [`tools/`](tools/README.md) | Training, evaluation, conversion, and offline audit scripts (see [Tools Index](tools/README.md)). |
| [`docs/`](docs/) | Bilingual quickstarts, architecture guide, SDK contracts, and step-by-step integration tutorials. |
| [`tests/`](tests/) | Core CPU unit and contract test suite (`pytest -m core`). |

Browse the Zoo and extend OpenMotion with your own robot, controller, or benchmark task:

```bash
python -m openmotion list bodies
python -m openmotion controllers
python -m openmotion methods --scope execution --id supermimic --json
```

- **Integrate a new component**: [Body](docs/integrate_a_body.md) · [Controller](docs/integrate_a_controller.md) · [Benchmark Task](docs/integrate_a_benchmark.md) · [Minimal Plugin Example](examples/general/contributor_roundtrip/plugin.py).
- **Asset boundary**: [docs/community/network-and-assets.md](docs/community/network-and-assets.md) details what is bundled versus obtained locally from third parties.

---

## 5. Verification, License & Citation

Run the self-contained core test suite on CPU (verified: **618 passed, 0 failed**; skipped items require optional `torch`/`onnx`, external robot assets, or OS symlink privileges):

```bash
python -m pip install pytest
python -m pytest -m core -q
```

### License and Third-Party Scope

- Core OpenMotion code is licensed under [Apache-2.0](LICENSE) (see [NOTICE](NOTICE)).
- No third-party policy weights, vendor robot meshes, or compiled external simulators are redistributed in this repository; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Citation

If you use OpenMotion or its benchmark protocols, please cite via [CITATION.cff](CITATION.cff):

```bibtex
@software{openmotion2026,
  title   = {OpenMotion: Open Infrastructure for Building and Benchmarking Legged Controllers},
  author  = {{Fortune AI Research Group}},
  year    = {2026},
  version = {0.4.11},
  license = {Apache-2.0}
}
```
