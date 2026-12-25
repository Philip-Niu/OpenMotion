# 从安装到可重建的实验

以下示例使用 **Python 3.12+**，在 仓库根目录 源码目录执行。核心包提供运行器、组件接口、记录和评分工具；机器人模型与训练权重由各自的部署单独声明。

## 1. 安装并找到入口

先创建并激活环境（POSIX shell）：

```bash
python3.12 -m venv .venv
. .venv/bin/activate
```

Windows PowerShell 使用 `py -3.12 -m venv .venv` 与 `.\.venv\Scripts\Activate.ps1`。然后通过已配置的软件源安装源码及核心依赖：

```bash
python -m pip install -e .
python -m openmotion doctor
python -m openmotion controllers
python -m openmotion list bodies --check-files
```

离线环境若已具备运行依赖和构建后端，可改用 `python -m pip install --no-index --no-deps --no-build-isolation -e .`。也可以安装明确提供的发布 wheel；本快照不假定已有公开 PyPI 发布。[验收依赖版本](../examples/general/requirements-qualified.txt)记录既有 Linux 环境，不表示每个原生部署都接受任意兼容范围内的 MuJoCo 版本。

`doctor` 分别报告必需和可选依赖。目录条目用于发现，`--check-files` 则检查预期本地文件。查看已有的限定范围实测结果：

```bash
python -m openmotion methods --scope execution --id supermimic --json
python -m openmotion methods --scope execution --id agile_g1 --json
```

这些查询不会启动仿真，也不证明当前机器已经具备运行条件。

## 2. 加载并运行随源码提供的小型部署

[四文件 roundtrip 示例](../examples/general/contributor_roundtrip/README.md)包含真实 XML、本体描述、控制器插件和可执行任务，无需下载机器人或训练权重。它测量零重力下电机驱动关节的响应，用于学习组件流程，不是行走效果证据。

从 仓库根目录 复制到新的工作目录：

```bash
python -c "import shutil; shutil.copytree('examples/general/contributor_roundtrip', 'my_trial')"
cd my_trial
python -m openmotion --root . plugin-check plugin.py --json
python -c "from openmotion.bodies import load_body_descriptor; b=load_body_descriptor('body.yaml'); print(b.id, b.resolved_model_path)"
python -m openmotion --root . run experiment.yaml --output run
```

配置已声明本体、插件、任务、两个 reset seed 和时长。`run/runs.jsonl` 保存逐次任务结果及相对 trace 路径，沿这些路径读取实际数组。失败和未完成试验应与成功试验一起保留；重复执行时使用新的输出目录名。

## 3. 导出、绑定资源并重建

继续在 `my_trial` 中执行：

```bash
python -m openmotion bundle-export run --output bundle
python -m openmotion bundle-check bundle --json
python -m openmotion bundle-run bundle --output replay
python -m openmotion compare run replay --output comparison --json
```

`bundle-check` 不执行插件，只检查清单和资源身份；`bundle-run` 执行已声明的插件与实验；`compare` 比较既有运行记录，不再启动控制器。

小示例可携带自身 XML 和插件。较大的实验包可能声明外部资源；先读取 `bundle-check` 报告的准确缺失键，再用已有的匹配文件绑定：

```bash
python -m openmotion bundle-check bundle --model ROBOT_ID=/path/to/scene.xml --policy ROBOT_ID=/path/to/policy.onnx --json
python -m openmotion bundle-run bundle --model ROBOT_ID=/path/to/scene.xml --policy ROBOT_ID=/path/to/policy.onnx --output replay_with_local_assets
```

`ROBOT_ID` 必须是包内声明的标识，不是任意别名。地形实验包还支持 `--resource KEY=/path/to/file`，键名同样取自其声明；只绑定该包实际需要的项。文件同名不足以证明匹配，应同时保留模型依赖、权重哈希及适用声明。缺失输入不会被静默下载或替换，见[资源处理说明](community/network-and-assets.md)。


## 下一步

[本体](integrate_a_body.md) · [控制器](integrate_a_controller.md) · [任务](integrate_a_benchmark.md) · [基准数据](../benchmarks/six_tasks/README.md)
