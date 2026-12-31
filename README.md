<div align="center">

# OpenMotion

**Open Infrastructure for Building and Benchmarking Legged Controllers**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-167A80.svg)](#4-quickstart-repository-map--verification)
[![MuJoCo](https://img.shields.io/badge/Physics-MuJoCo%203.3%2B-2F6CA3.svg)](#4-quickstart-repository-map--verification)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-4A8B57.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Version-0.4.11-4E5F6B.svg)](pyproject.toml)

Philip Niu &nbsp;·&nbsp; Xiaofeng Han &nbsp;·&nbsp; Sylvie Pan &nbsp;·&nbsp; Yang Wang

**[arXiv:2612.47947](https://arxiv.org/abs/2612.47947)** &nbsp;·&nbsp; [PDF](https://arxiv.org/pdf/2612.47947) &nbsp;·&nbsp; [BibTeX](CITATION.bib)

**Fortune AI** &nbsp;·&nbsp; [中文文档](README.zh-CN.md) &nbsp;·&nbsp; [Project Page](https://fortuneailab.com/blog/openmotion/) &nbsp;·&nbsp; [Quickstart](docs/quickstart.en.md) &nbsp;·&nbsp; [Architecture](docs/ARCHITECTURE.md) &nbsp;·&nbsp; [Benchmark Data](benchmarks/six_tasks/README.md) &nbsp;·&nbsp; [Tools Index](tools/README.md) &nbsp;·&nbsp; [Contributing](CONTRIBUTING.md)

<br>

<img src="docs/assets/figures/overview_en.png" alt="OpenMotion overview: (a) OpenMotion-Zoo, (b) OpenMotion-Infra, and (c) OpenMotion-Study" width="100%">

</div>

A walking policy can stay upright for an entire trial while still drifting off course. **OpenMotion** unites robot descriptions, controller interfaces, control clocks, reset rules, and task criteria into explicit contracts alongside recorded outcomes. Researchers can change one factor at a time, such as adding heading and cross-track feedback on yaw rate, while holding the trained policy, physics model, and initial states fixed.

### Three Connected Modules (Following the Technical Report)

| Order | Module | What is included here | Primary entry points |
| --- | --- | --- | --- |
| **1** | **OpenMotion-Zoo** | Machine-readable catalog of **34 legged platforms**, **55 control methods and components**, and **226 verified references**, separating catalog coverage from local asset availability. | `python -m openmotion list bodies`<br>`python -m openmotion controllers`<br>`python -m openmotion methods --scope execution --id supermimic --json` |
| **2** | **OpenMotion-Infra** | Unified body, controller, and task contracts; deterministic MuJoCo execution; portable bundle export, preflight validation, bit-exact replay, and offline comparison. | `python -m openmotion doctor`<br>`python examples/run_and_replay.py` |
| **3** | **OpenMotion-Study** | Zero-dependency recomputation of the **8-biped, 15-configuration, 6-task** benchmark (**4,500 held-out trials**) plus verified training recipes for locomotion and motion tracking. | `python benchmarks/six_tasks/reproduce.py`<br>`python -m openmotion recipes` |

---

## 1. OpenMotion-Zoo: Control Methods & Legged Platforms (1970–2026)

<p align="center">
  <img src="docs/assets/figures/research_map_en.webp" alt="OpenMotion-Zoo chronological research map of 55 legged control methods and 34 humanoid and biped platforms (1970–2026)" width="100%">
</p>

Built from **226 verified publications**, **OpenMotion-Zoo** traces **(a) 55 legged control methods** across five lineages (analytical templates & feedback, model-based predictive optimization, reward-driven RL, motion imitation & tracking, and world-model / general-purpose control) above **(b) 34 legged platforms** stratified by openness tier (open hardware designs, public software & simulation models, and proprietary/other platforms). Every catalog entry declares its required observation signals, action semantics, and upstream source.

```bash
python -m openmotion list bodies
python -m openmotion controllers
python -m openmotion methods --scope execution --id supermimic --json
```

---

## 2. OpenMotion-Infra: Contract-Verified Execution & Replay

<p align="center">
  <img src="docs/assets/figures/architecture_en.png" alt="OpenMotion-Infra architecture and minimal adapter contract" width="96%">
</p>

**OpenMotion-Infra** decouples semantic specification from physics simulation through a minimal four-method adapter contract (`reset`, `observe`, `act`, `step^k`), reducing pairwise integration effort from $O(NBM)$ to $O(N + B + M)$ across $N$ controllers, $B$ bodies, and $M$ tasks:

- **Pre-execution contract checks**: verify named joint bijections, coordinate frames, quaternion conventions, typed action targets (position, velocity, torque), and integer control-to-physics clock ratios before stepping physics.
- **Portable experiment bundles**: package configuration, model digests, plugin references, initial seeds, and traces so third parties can validate (`bundle-check`), replay (`bundle-run`), and compare (`compare`) runs offline.
- **Scale-matched tasks & criteria**: scale speed, distance, and corridor width from nominal hip height, reporting task completion separately from 20 s upright survival.

Run the self-contained CPU run-and-replay loop (`run` → `bundle-export` → `bundle-check` → `bundle-run` → `compare`) with zero GPU or external downloads:

```bash
python -m pip install -e .
python -m openmotion doctor
python examples/run_and_replay.py
```

- **Extend OpenMotion**: [Integrate a Body](docs/integrate_a_body.md) · [Controller](docs/integrate_a_controller.md) · [Benchmark Task](docs/integrate_a_benchmark.md) · [Minimal Plugin](examples/general/contributor_roundtrip/plugin.py) · [Architecture](docs/ARCHITECTURE.md).

---

## 3. OpenMotion-Study: Benchmarks, Frontiers & Reusable Recipes

### 3.1 Six-Task Cross-Embodiment Benchmark (4,500 Held-Out Trials)

<p align="center">
  <img src="docs/assets/figures/benchmark_six_tasks_en.png" alt="Six-task held-out completion wheel and OL to CG guidance gain" width="100%">
</p>

Recompute Table 6 from the archived 90-cell summary data using only the Python standard library, or generate a standalone offline HTML table:

```bash
python benchmarks/six_tasks/reproduce.py
python -m openmotion site --execute --output openmotion.html
```

Each configuration pools 50 held-out initial states across six tasks (`flat`, `8° ramp`, `steps`, `rough`, `stop/go`, `push`). **OL** sends preset velocity commands, while **CG** closes a heading and lateral-offset feedback loop onto yaw rate; both retain joint feedback.

| Robot and controller | OL passes | CG passes | Gain | OL 20 s upright | Flat CoT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Booster T1 · Playground | 0/300 (0.0%) | **245/300 (81.7%)** | +81.7 pp | 65.3% | 0.66 |
| Apollo · Playground | 147/300 (49.0%) | **225/300 (75.0%)** | +26.0 pp | 96.0% | 0.57 |
| Unitree G1 · AGILE | 212/300 (70.7%) | **216/300 (72.0%)** | +1.3 pp | 77.7% | 0.30 |
| Berkeley · Playground | 26/300 (8.7%) | **190/300 (63.3%)** | +54.7 pp | 86.3% | 1.44 |
| Unitree H1-2 · Unitree RL | 0/300 (0.0%) | **168/300 (56.0%)** | +56.0 pp | 80.7% | 0.18 |

> Full 15-configuration protocol, Wilson 95% intervals, and SHA-256 provenance: [benchmarks/six_tasks/README.md](benchmarks/six_tasks/README.md). Rerunning the 4,500 underlying simulations requires external robot models, checkpoints, and native runtimes obtained separately under their own licenses.

### 3.2 Cross-Paradigm Physical Frontier (Four Control Families)

<p align="center">
  <img src="docs/assets/figures/paradigm_tradeoffs_en.png" alt="Compute-energy frontier and graded impulse robustness across four control families" width="100%">
</p>

Holding the robot fixed under shared physical instrumentation reveals distinct trade-offs across **Templates & Feedback** (BWC), **Model-Based MPC** (OCS2 / QP), **Reward-Driven RL**, and **Imitation & World Models** (TWIST2 / SuperMimic) in single-thread CPU latency, mechanical cost of transport (CoT), and graded lateral push survival (`0 → 50 N·s`).

### 3.3 Controlled Training Ablations & Reference Recipes

<p align="center">
  <img src="docs/assets/figures/supermimic_study_en.png" alt="SuperMimic five-axis controlled ablation, push survival, Pareto frontier, and second-motion transfer" width="100%">
</p>

Inspect both verified reference recipes shipped in `configs/recipes/`:

```bash
python -m openmotion recipes
```

- **`OpenMotion-Locomotion-Ref`** ([config](configs/recipes/openmotion_locomotion_ref.json)): blind flat-ground Unitree G1 velocity policy trained with `mjlab`, reaching **92.5% (37/40)** survival across flat and mixed terrains with **0.208 m/s** planar speed RMSE.
- **`OpenMotion-SuperMimic-Ref`** ([config](configs/recipes/openmotion_supermimic_ref.json)): five-axis controlled world-model recipe (`H = 32`, `WM = 4`, 4-step history, uniform sampling) cutting joint RMSE by **74.5%** over `H = 8`, transferring without hyperparameter retuning to a second walk (**-71.1%** joint RMSE, **100%** completion), and achieving **5/5** test completion across six motion regimes.

### 3.4 Multi-Motion Reuse & Qualitative Physics Rollouts

<p align="center">
  <img src="docs/assets/figures/rollout_filmstrip_en.png" alt="Ten-embodiment MuJoCo true-scale lineup, closed-loop terrain rollouts, and 128 s free-base tracking" width="100%">
</p>

Replayable experiment bundles pair quantitative scores with visual diagnosis across true-scale MuJoCo embodiments from **0.36 m** (MicroDuck) to **1.80 m** (Unitree H1), including closed-loop terrain passes, unedited fall inspection, continuous **128 s** free-base whole-body tracking on Unitree G1, and shared-task comparisons across three native Unitree quadrupeds (`Go2`, `Go1`, `A1`).

---

## 4. Quickstart, Repository Map & Verification

| Path | Role |
| --- | --- |
| [`openmotion/`](openmotion/) | Core Python package, unified CLI (`python -m openmotion`), contract validators, simulation wrappers, and Zoo JSON catalogs. |
| [`benchmarks/six_tasks/`](benchmarks/six_tasks/) | Archived 90-cell benchmark summaries and zero-dependency Table 6 reproduction script (`reproduce.py`). |
| [`configs/recipes/`](configs/recipes/) | Verified training recipes (`openmotion_locomotion_ref.json`, `openmotion_supermimic_ref.json`, `multigen_4layer_protocol.json`). |
| [`examples/`](examples/) | Minimal CPU smoke test (`run_and_replay.py`), custom body/controller/task plugin templates, and protocol configs. |
| [`integrations/`](integrations/) | External solver interface adapter (`baseline_walking_controller/ordered_adapter.py`). |
| [`tools/`](tools/README.md) | Training, evaluation, conversion, and offline audit scripts (see [Tools Index](tools/README.md)). |
| [`docs/`](docs/) | Bilingual quickstarts, architecture guide, SDK contracts, and integration tutorials ([Asset Boundary](docs/community/network-and-assets.md)). |
| [`tests/`](tests/) | Core CPU unit and contract test suite (`pytest -m core`). |

Run the self-contained core test suite on CPU (verified: **618 passed, 0 failed**; skipped items require optional `torch`/`onnx`, external robot assets, or OS symlink privileges):

```bash
python -m pip install pytest
python -m pytest -m core -q
```

### License & Citation

Core OpenMotion code is licensed under [Apache-2.0](LICENSE) (see [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). No third-party policy weights, vendor robot meshes, or compiled external simulators are redistributed here.

If you use OpenMotion or its benchmarks, please cite the [paper](https://arxiv.org/abs/2612.47947). Download the [BibTeX entry](CITATION.bib) or see [CITATION.cff](CITATION.cff).

```bibtex
@misc{niu2026openmotionopeninfrastructurebuilding,
  title         = {{OpenMotion}: Open Infrastructure for Building and Benchmarking Legged Controllers},
  author        = {Philip Niu and Xiaofeng Han and Sylvie Pan and Yang Wang},
  year          = {2026},
  eprint        = {2612.47947},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.47947}
}
```

<details>
<summary>Cite software version 0.4.11</summary>

```bibtex
@software{openmotion2026,
  title   = {OpenMotion: Open Infrastructure for Building and Benchmarking Legged Controllers},
  author  = {{Fortune AI Research Group}},
  year    = {2026},
  version = {0.4.11},
  license = {Apache-2.0},
  url     = {https://github.com/Philip-Niu/OpenMotion}
}
```

</details>
