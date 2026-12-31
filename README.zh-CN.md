<div align="center">

# OpenMotion

**面向足式控制器构建与评测的开放基础设施**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-167A80.svg)](#4-快速上手仓库目录与测试校验)
[![MuJoCo](https://img.shields.io/badge/Physics-MuJoCo%203.3%2B-2F6CA3.svg)](#4-快速上手仓库目录与测试校验)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-4A8B57.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Version-0.4.11-4E5F6B.svg)](pyproject.toml)

Philip Niu &nbsp;·&nbsp; Xiaofeng Han &nbsp;·&nbsp; Sylvie Pan &nbsp;·&nbsp; Yang Wang

**[arXiv:2612.47947](https://arxiv.org/abs/2612.47947)** &nbsp;·&nbsp; [PDF](https://arxiv.org/pdf/2612.47947) &nbsp;·&nbsp; [BibTeX](CITATION.bib)

**Fortune AI** &nbsp;·&nbsp; [English](README.md) &nbsp;·&nbsp; [项目主页](https://fortuneailab.com/zh/blog/openmotion/) &nbsp;·&nbsp; [快速上手](docs/quickstart.zh.md) &nbsp;·&nbsp; [系统架构](docs/ARCHITECTURE.md) &nbsp;·&nbsp; [基准数据](benchmarks/six_tasks/README.md) &nbsp;·&nbsp; [工具索引](tools/README.md) &nbsp;·&nbsp; [贡献指南](CONTRIBUTING.md)

<br>

<img src="docs/assets/figures/overview_zh.png" alt="OpenMotion 总览：(a) OpenMotion-Zoo、(b) OpenMotion-Infra 与 (c) OpenMotion-Study" width="100%">

</div>

行走策略即使全程保持直立，也可能偏离预定路线。**OpenMotion** 将机器人本体描述、控制器接口、控制时钟、复位规则与任务判据写成显式契约，并与仿真结果一同记录。研究者可以固定策略权重、物理模型与初始状态，每次只替换单一因素（例如在偏航角速度上增加走廊引导），从而精准定位性能差异的物理根因。

### 三大核心模块（与技术报告叙述顺序一致）

| 顺序 | 模块 | 本仓库提供的内容 | 核心入口命令 |
| --- | --- | --- | --- |
| **1** | **OpenMotion-Zoo** | **34 种足式平台**、**55 项控制方法与组件**及 **226 篇核验文献**的结构化目录，将目录覆盖与本地资产可用性分开校验。 | `python -m openmotion list bodies`<br>`python -m openmotion controllers`<br>`python -m openmotion methods --scope execution --id supermimic --json` |
| **2** | **OpenMotion-Infra** | 统一的本体、控制器与任务契约，确定性 MuJoCo 仿真执行层，以及可移植实验包的导出、前置校验、比特级回放与离线对比。 | `python -m openmotion doctor`<br>`python examples/run_and_replay.py` |
| **3** | **OpenMotion-Study** | 零外部依赖复算 **8 款双足机器人、15 组配置、6 项任务（共 4,500 次留出试验）**的基准表，并提供经验证的速度控制与动作跟踪参考训练配方。 | `python benchmarks/six_tasks/reproduce.py`<br>`python -m openmotion recipes` |

---

## 1. OpenMotion-Zoo：足式控制算法与机器人本体全景（1970–2026）

<p align="center">
  <img src="docs/assets/figures/research_map_zh.webp" alt="OpenMotion-Zoo 1970–2026 年 55 项足式控制方法与 34 款人形及双足机器人平台全景技术图谱" width="100%">
</p>

基于 **226 篇核验文献**，**OpenMotion-Zoo** 在上半部分按五条技术脉络（模板与经典反馈、模型预测优化、学习式运动控制、运动先验与跟踪、规模化与共享控制）梳理了 **55 项代表性控制方法**，在下半部分按开放层级（开放硬件本体设计、公开软件与模型、商业闭源与其他）呈现 **34 款人形与足式平台**。`openmotion/catalog/` 为每一项均记录了可机读的观测、动作与接口契约及原始出处。

```bash
python -m openmotion list bodies
python -m openmotion controllers
python -m openmotion methods --scope execution --id supermimic --json
```

---

## 2. OpenMotion-Infra：契约驱动的闭环执行与复现

<p align="center">
  <img src="docs/assets/figures/architecture_zh.png" alt="OpenMotion-Infra 系统架构与极简适配器契约" width="96%">
</p>

**OpenMotion-Infra** 通过极简四方法适配器契约（`reset`、`observe`、`act`、`step^k`）解耦控制语义与物理仿真，将跨 $N$ 个控制器、$B$ 个本体与 $M$ 项任务的适配复杂度由 $O(NBM)$ 降至 $O(N + B + M)$：

- **执行前契约校验**：在步进物理之前核验具名关节双射、坐标系与四元数约定、强类型动作语义（位置、速度、力矩）及控制与物理步长的整数分频比。
- **可移植实验包**：将配置、模型摘要、插件声明、初始种子与状态轨迹打包归档，支持第三方离线校验（`bundle-check`）、确定性回放（`bundle-run`）与差异对比（`compare`）。
- **按本体缩放的任务与判据**：按标称髋高统一缩放目标速度、行进距离与通道宽度，并将任务通过率与 20 s 站立存活率分开统计。

无需 GPU 或额外下载，在 Python 3.12 环境中直接跑通 **`run` → `bundle-export` → `bundle-check` → `bundle-run` → `compare`** 纯 CPU 最小闭环：

```bash
python -m pip install -e .
python -m openmotion doctor
python examples/run_and_replay.py
```

- **扩展开发教程**：[接入本体](docs/integrate_a_body.md) · [接入控制器](docs/integrate_a_controller.md) · [接入基准任务](docs/integrate_a_benchmark.md) · [最小插件示例](examples/general/contributor_roundtrip/plugin.py) · [系统架构](docs/ARCHITECTURE.md)。

---

## 3. OpenMotion-Study：基准评测、物理前沿与可复用配方

### 3.1 六任务跨本体基准（4,500 次留出测试）

<p align="center">
  <img src="docs/assets/figures/benchmark_six_tasks_zh.png" alt="六任务留出测试环形总览与 OL 到 CG 引导增益" width="100%">
</p>

仅依赖 Python 标准库即可从归档的 90 组汇总数据一键复算表 6，或生成可离线浏览的本地 HTML 结果表：

```bash
python benchmarks/six_tasks/reproduce.py
python -m openmotion site --execute --output openmotion.html
```

每组配置在 6 项任务（平地跟踪、`8°` 坡道、台阶通行、粗糙地形、启停响应、抗扰恢复）上各评测 50 个留出初态。**OL** 发送预设速度指令，**CG** 根据航向与横向偏移闭环修正偏航角速度，两种模式均保留关节反馈。

| 本体与控制器 | OL 通过率 | CG 通过率 | 引导增益 | OL 20 s 直立 | 平地 CoT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Booster T1 · Playground | 0/300 (0.0%) | **245/300 (81.7%)** | +81.7 pp | 65.3% | 0.66 |
| Apollo · Playground | 147/300 (49.0%) | **225/300 (75.0%)** | +26.0 pp | 96.0% | 0.57 |
| Unitree G1 · AGILE | 212/300 (70.7%) | **216/300 (72.0%)** | +1.3 pp | 77.7% | 0.30 |
| Berkeley · Playground | 26/300 (8.7%) | **190/300 (63.3%)** | +54.7 pp | 86.3% | 1.44 |
| Unitree H1-2 · Unitree RL | 0/300 (0.0%) | **168/300 (56.0%)** | +56.0 pp | 80.7% | 0.18 |

> 完整 15 组配置、Wilson 95% 区间与 SHA-256 溯源详见 [benchmarks/six_tasks/README.md](benchmarks/six_tasks/README.md)。重跑全部 4,500 次底层仿真需按各自许可另行获取第三方机器人模型、策略权重及原生运行环境。

### 3.2 四类控制范式的物理前沿

<p align="center">
  <img src="docs/assets/figures/paradigm_tradeoffs_zh.png" alt="四类控制范式的计算延迟、机械能耗前沿与阶梯推力鲁棒性" width="100%">
</p>

固定本体并在统一物理测量口径下评测，**模板与经典反馈**（BWC）、**模型预测控制**（OCS2 / QP）、**奖励驱动强化学习**与**模仿及世界模型**（TWIST2 / SuperMimic）在单线程 CPU 延迟、机械运输代价（CoT）与阶梯侧向推力存活率（`0 → 50 N·s`）上呈现出清晰的物理分工。

### 3.3 受控训练消融与参考配置

<p align="center">
  <img src="docs/assets/figures/supermimic_study_zh.png" alt="SuperMimic 五轴受控消融、侧向推力存活率、帕累托前沿与第二动作零调参迁移" width="100%">
</p>

查看 `configs/recipes/` 中附带的两套经验证参考配方：

```bash
python -m openmotion recipes
```

- **`OpenMotion-Locomotion-Ref`**（[配置文件](configs/recipes/openmotion_locomotion_ref.json)）：基于 `mjlab` 训练的 Unitree G1 盲态速度控制策略，在平地与混合地形上取得 **92.5%（37/40）** 存活率，平面速度误差 **0.208 m/s**。
- **`OpenMotion-SuperMimic-Ref`**（[配置文件](configs/recipes/openmotion_supermimic_ref.json)）：五轴受控消融确立的世界模型参考配置（`H = 32`、`WM = 4`、4 步历史、均匀采样），较 `H = 8` 将关节误差降低 **74.5%**，零超参调整迁移至第二段行走时误差降低 **71.1%**（完成率 **100%**），并在 6 类动作上全部达成 **5/5** 测试通过。

### 3.4 跨动作复用与多本体物理推演

<p align="center">
  <img src="docs/assets/figures/rollout_filmstrip_zh.png" alt="十本体 MuJoCo 真实身高比例展示、闭环地形推演与 128 秒自由基座全身跟踪" width="100%">
</p>

可回放实验包将定量指标与直观物理画面一一对应：覆盖 **0.36 m**（MicroDuck）至 **1.80 m**（Unitree H1）的真实尺度本体队列、闭环地形通行与未剪辑跌倒定位、Unitree G1 上连续 **128 s** 自由基座全身动作跟踪，以及三款原生 Unitree 四足机器人（`Go2`、`Go1`、`A1`）的共享任务对比。

---

## 4. 快速上手、仓库目录与测试校验

| 目录 | 说明 |
| --- | --- |
| [`openmotion/`](openmotion/) | 核心 Python 库、统一命令行（`python -m openmotion`）、契约校验器、仿真封装与 Zoo 目录 JSON。 |
| [`benchmarks/six_tasks/`](benchmarks/six_tasks/) | 归档的 90 组汇总数据与仅依赖 Python 标准库的表 6 复算脚本（`reproduce.py`）。 |
| [`configs/recipes/`](configs/recipes/) | 经验证的参考训练配方（`openmotion_locomotion_ref.json`、`openmotion_supermimic_ref.json`、`multigen_4layer_protocol.json`）。 |
| [`examples/`](examples/) | 最小 CPU 运行与回放示例（`run_and_replay.py`）、自定义本体/控制器/任务插件模板及评测协议。 |
| [`integrations/`](integrations/) | 外部控制器适配层示例（`baseline_walking_controller/ordered_adapter.py`）。 |
| [`tools/`](tools/README.md) | 训练、评测、资产转换与离线审计脚本（详见[工具索引](tools/README.md)）。 |
| [`docs/`](docs/) | 中英快速上手、架构说明、插件契约与接入教程（[外部资源边界](docs/community/network-and-assets.md)）。 |
| [`tests/`](tests/) | 核心 CPU 单元与契约测试集（`pytest -m core`）。 |

在 CPU 上运行自包含核心测试集（实测：**618 passed, 0 failed**；跳过项为可选 `torch`/`onnx`、外部机器人资产或系统符号链接权限）：

```bash
python -m pip install pytest
python -m pytest -m core -q
```

### 开源许可与引用

OpenMotion 核心代码采用 [Apache-2.0](LICENSE) 许可（见 [NOTICE](NOTICE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)），不随包分发第三方策略权重、商业机器人网格模型或外部编译仿真器。

使用 OpenMotion 框架或基准数据时，请引用[论文](https://arxiv.org/abs/2612.47947)。可下载 [BibTeX](CITATION.bib) 或查看 [CITATION.cff](CITATION.cff)。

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
<summary>引用软件版本 0.4.11</summary>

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
