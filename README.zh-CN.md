# OpenMotion

**面向足式控制器构建与评测的开放基础设施**  
Fortune AI · [English](README.md) · [系统架构](docs/ARCHITECTURE.md) · [快速上手](docs/quickstart.zh.md) · [贡献指南](CONTRIBUTING.md)

行走策略即使全程保持直立，也可能偏离预定路线。OpenMotion 将机器人本体模型、指令接口、控制时钟、复位规则与任务判据写成显式契约，并与仿真结果一同记录。研究者可以固定策略权重与初始状态，仅替换单一环节（例如在偏航角速度上增加走廊引导）来定位性能差异来源。

## 三大核心模块

| 模块 | 本仓库提供的内容 | 核心入口命令 |
| --- | --- | --- |
| **OpenMotion-Zoo** | 34 种足式平台、55 项控制方法与组件及 226 篇核验文献的结构化目录，将目录覆盖与本地资产可用性分开校验。 | `python -m openmotion list bodies`<br>`python -m openmotion controllers`<br>`python -m openmotion methods --scope execution --id supermimic --json` |
| **OpenMotion-Infra** | 统一的本体、控制器与任务契约，确定性 MuJoCo 执行层，以及可移植实验包的导出、校验、回放与离线对比工具。 | `python -m openmotion doctor`<br>`python examples/run_and_replay.py` |
| **OpenMotion-Study** | 零外部依赖复算 8 款双足机器人、15 组配置、6 项任务（共 4,500 次试验）的基准表，并提供经验证的速度控制与动作跟踪参考训练配方。 | `python benchmarks/six_tasks/reproduce.py`<br>`python -m openmotion recipes` |

## 仓库目录速查

| 目录 | 说明 |
| --- | --- |
| `openmotion/` | 核心 Python 库、统一命令行（`python -m openmotion`）、契约校验器、仿真封装与目录 JSON 数据。 |
| `benchmarks/six_tasks/` | 90 组汇总数据与仅依赖 Python 标准库的表 6 复算脚本（含 Wilson 95% 置信区间）。 |
| `configs/recipes/` | 经验证的参考训练配置（`openmotion_locomotion_ref.json`、`openmotion_supermimic_ref.json`、`multigen_4layer_protocol.json`）。 |
| `examples/` | 最小 CPU 运行与回放示例（`run_and_replay.py`）、自定义本体/控制器/任务插件模板及评测协议。 |
| `integrations/` | 外部控制器适配层示例（`baseline_walking_controller/ordered_adapter.py`）。 |
| `tools/` | 训练、评测、资产转换与审计工具脚本（详见[工具索引](tools/README.md)）。 |
| `docs/` | 中英快速上手、架构说明、插件契约与接入教程。 |
| `tests/` | 核心 CPU 单元与契约测试集（`pytest -m core`）。 |

## 1. 安装并运行最小仿真闭环

建议在全新虚拟环境中使用 Python 3.12。内置示例在两个初态种子下控制一个带电机的关节，自带 XML 模型、控制器与任务，无需 GPU 或额外下载文件。

```bash
python -m pip install -e .
python -m openmotion doctor
python examples/run_and_replay.py
```

脚本会打印运行输出目录，并逐字段校验回放轨迹与原始仿真是否完全一致。若要接入外部行走机器人模型与策略权重，请参阅[中文快速上手指南](docs/quickstart.zh.md)。

## 2. 复算六任务基准表

```bash
python benchmarks/six_tasks/reproduce.py
python -m openmotion site --execute --output openmotion.html
```

第一条命令仅依赖 Python 标准库，第二条命令生成可离线浏览的本地 HTML 表格。每组配置在 6 项任务上各评估 50 个留出初态。**OL** 使用预设速度指令，**CG** 根据航向与横向偏移闭环修正偏航角速度，两种模式均保留关节反馈。

| 本体与控制器 | OL 通过 | CG 通过 | OL 直立 |
| --- | ---: | ---: | ---: |
| Booster T1 · Playground | 0/300 | 245/300 | 196/300 |
| Apollo · Playground | 147/300 | 225/300 | 288/300 |
| Unitree G1 · AGILE | 212/300 | 216/300 | 233/300 |

上述脚本用于核验并汇总已归档的单元结果。重新执行全部 4,500 次底层仿真还需按各自许可另行获取第三方机器人模型、策略权重及原生运行环境，详见[协议与数据来源](benchmarks/six_tasks/README.md)。

## 3. 浏览目录、配方与扩展插件

```bash
python -m openmotion list bodies
python -m openmotion controllers
python -m openmotion recipes
python -m openmotion methods --scope execution --id supermimic --json
```

- 按[本体](docs/integrate_a_body.md)、[控制器](docs/integrate_a_controller.md)或[任务](docs/integrate_a_benchmark.md)教程扩展新模块，并参考[插件示例](examples/general/contributor_roundtrip/plugin.py)。
- 查阅经验证的[速度控制配置](configs/recipes/openmotion_locomotion_ref.json)与[动作跟踪配置](configs/recipes/openmotion_supermimic_ref.json)。
- [外部资源说明](docs/community/network-and-assets.md)明确区分了仓库内置代码与需本地提供的第三方资源。

## 4. 测试、许可与引用

```bash
python -m pip install pytest
python -m pytest -m core -q
```

核心代码采用 [Apache-2.0](LICENSE) 许可（见 [NOTICE](NOTICE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)），引用元数据见 [CITATION.cff](CITATION.cff)。
