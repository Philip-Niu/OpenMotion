# Recent methods and infrastructure / 近期方法与基础设施

Purposeful coverage of influential locomotion/control mechanisms, recent cross-body trackers and reusable infrastructure; no popularity ranking or claim of completeness.

按有影响的运动／控制机制、近期跨本体跟踪与可复用基础设施择要覆盖；不按网页热度排名，也不声称穷尽。

Remote official-source review only. code_checked means README/repository metadata inspected, not executed or integrated. Unknown license/weights fields are intentional. Paper/project URLs are distinguished by paper_status and notes.

仅远程检查官方来源。code_checked表示检查README／仓库元数据，不代表执行或集成。未知许可／权重字段是明确保留的不确定性。论文／项目链接通过状态与备注区分。

Before runtime acceptance: pin code and data revisions, robot model and actuator semantics; record observations/actions, scaling, cadence, reset and native initialization; verify one replayable rollout and full task criteria. Model-based training world models are not automatically online planners.

运行验收前：固定代码与数据版本、本体模型及执行器语义；记录观测／动作、缩放、频率、复位与原生初始化；验证可重放轨迹及完整任务判据。训练用世界模型不自动等于在线规划器。

## SuperMimic

method; imitation_motion_prior; code_checked

Robot state and motion reference; simulator transitions for training → Motion-tracking actions and learned dynamics

输入：机器人状态、动作参考；训练期仿真转移 → 输出：跟踪动作与学习动力学

Priority candidate. Official code released; use sibling HybridRobotics/mjlab_research. GenCoord and MaxCoord G1 tasks.

优先候选；官方代码已发布；依赖同级mjlab_research；存在G1广义坐标与最大坐标任务。

Code license / 代码许可: Apache-2.0; weights / 权重: README playback uses W&B run; public pretrained download not verified

[Primary source / 主来源](https://github.com/HybridRobotics/supermimic) [Primary source / 主来源](https://arxiv.org/abs/2610.28480)

## MorphMimic

method; imitation_motion_prior; code_checked

Proprioception, motion or human tracking, morphology descriptor → Shared motion-tracking policy actions

输入：本体感知、动作或人体追踪、形态描述 → 输出：共享策略动作

Independent SuperMimic reimplementation lineage; do not identify it as official SuperMimic.

基于独立SuperMimic复现；不是SuperMimic官方实现。

Code license / 代码许可: Apache-2.0; vendored models retain own licenses; weights / 权重: v0.1 pretrained policy linked

[Primary source / 主来源](https://github.com/lzyang2000/morphmimic) [Primary source / 主来源](https://lzyang2000.github.io/morphmimic/static/morphmimic.pdf)

## MimicAll

method; imitation_motion_prior; research

Body structure/morphology/dynamics descriptor and tracking reference → Cross-humanoid tracking policy

输入：本体结构／形态／动力学描述与跟踪参考 → 输出：跨人形跟踪策略

Paper verified; official repository and released weights not verified.

论文已核验；尚未核验官方代码及权重。

Code license / 代码许可: not_verified; weights / 权重: not_verified

[Primary source / 主来源](https://arxiv.org/abs/2610.33508)

## GEAR-SONIC

method; imitation_motion_prior; code_checked

Proprioception and motion/VR commands → Whole-body policy actions

输入：本体感知与动作／VR指令 → 输出：全身策略动作

Code and weights have separate licenses.

代码与模型权重许可证不同。

Code license / 代码许可: Apache-2.0; weights / 权重: https://huggingface.co/nvidia/GEAR-SONIC

[Primary source / 主来源](https://github.com/NVlabs/GR00T-WholeBodyControl) [Primary source / 主来源](https://arxiv.org/abs/2511.07820)

## TWIST2

Runtime update: pinned assets and CPU qualification now include one native 15 s physical walking replay, with a deterministic 50 Hz reference and 100 Hz policy schedule.

运行更新：固定资产与 CPU 验证现已包含一次原生 15 s 物理行走回放，采用确定性的 50 Hz 参考与 100 Hz 策略时序。

research_system; imitation_motion_prior; code_checked

Human tracking or offline motion and robot observations → Whole-body control and recorded robot data

输入：人体追踪或离线动作与机器人观测 → 输出：全身控制及机器人采集数据



仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: MIT; weights / 权重: not_verified

[Primary source / 主来源](https://github.com/amazon-far/TWIST2) [Primary source / 主来源](https://arxiv.org/abs/2511.02832)

## PHC

method; imitation_motion_prior; code_checked

Reference/state or velocity command according to method → Policy actions

输入：SMPL/参考动作、当前人形状态 → 输出：通用动作跟踪与恢复



仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: not_verified; weights / 权重: not_verified

[Primary source / 主来源](https://github.com/ZhengyiLuo/PHC) [Primary source / 主来源](https://arxiv.org/abs/2305.06456)

## ASAP

method; reward_rl; code_checked

Reference/state or velocity command according to method → Policy actions

输入：仿真策略、真机轨迹误差 → 输出：delta-action 模型及对齐后策略



仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: MIT; weights / 权重: not_verified

[Primary source / 主来源](https://github.com/LeCAR-Lab/ASAP) [Primary source / 主来源](https://arxiv.org/abs/2502.01143)

## Extreme Parkour

method; reward_rl; code_checked

Reference/state or velocity command according to method → Policy actions

输入：深度/地形感知、本体状态、目标 → 输出：复杂障碍运动动作



仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: not_verified; weights / 权重: not_verified

[Primary source / 主来源](https://github.com/chengxuxin/extreme-parkour) [Primary source / 主来源](https://arxiv.org/abs/2309.14341)

## Walk These Ways

method; reward_rl; code_checked

Reference/state or velocity command according to method → Policy actions

输入：速度与可解释步态参数 → 输出：条件化四足动作



仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: not_verified; weights / 权重: not_verified

[Primary source / 主来源](https://github.com/Improbable-AI/walk-these-ways) [Primary source / 主来源](https://arxiv.org/abs/2212.03238)

## RMA

method; reward_rl; research

Reference/state or velocity command according to method → Policy actions

输入：本体观测历史、命令；训练期特权环境参数 → 输出：在线适应潜变量与动作

Existing primary citation reused; repository inspected when linked. RMA official RSS proceedings checked.

仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: not_verified; weights / 权重: not_verified

[Primary source / 主来源](https://arxiv.org/abs/2107.04034) [Primary source / 主来源](https://www.roboticsproceedings.org/rss17/p011.html)

## MaskedMimic

method; imitation_motion_prior; code_checked

Partial motion goals and proprioception → Physics-based character actions

输入：部分动作目标与本体感知 → 输出：物理角色动作

Current ProtoMotions is framework host, not a guarantee all historical MaskedMimic assets match current API.

当前框架并不保证历史MaskedMimic资产兼容。

Code license / 代码许可: Apache-2.0 current framework; historical version must be pinned; weights / 权重: not_verified

[Primary source / 主来源](https://github.com/NVlabs/ProtoMotions) [Primary source / 主来源](https://research.nvidia.com/labs/par/projects/maskedmimic/)

## BeyondMimic

method; imitation_motion_prior; code_checked

Motion reference and robot state; task cost for diffusion stage → Tracking actions or guided synthesis

输入：动作参考与机器人状态；扩散阶段任务代价 → 输出：跟踪动作或引导合成

Official tracking repo is retired; README redirects maintained tracking to mjlab. Tracker repository is not entire guided-diffusion system.

官方旧跟踪仓库已退役，转至mjlab；跟踪代码不等于完整扩散系统。

Code license / 代码许可: MIT historical tracker; weights / 权重: not_verified

[Primary source / 主来源](https://github.com/HybridRobotics/whole_body_tracking) [Primary source / 主来源](https://beyondmimic.github.io/)

## FALCON

method; reward_rl; code_checked

Locomotion command, end-effector goals and robot state → Lower/upper-body agent actions

输入：运动指令、末端目标与机器人状态 → 输出：上下肢双智能体动作

README includes release TODO boxes; file presence alone does not establish complete runnable release.

README仍有发布TODO；文件存在不能证明完整可运行。

Code license / 代码许可: MIT; weights / 权重: not_verified

[Primary source / 主来源](https://github.com/LeCAR-Lab/FALCON) [Primary source / 主来源](https://arxiv.org/abs/2505.06776)

## HOVER

method; imitation_motion_prior; code_checked

Masked body targets and proprioception → Neural whole-body actions

输入：掩码本体目标与本体感知 → 输出：神经全身动作

Paper linked from official repo; paper identifier not independently resolved in this bounded pass.

README明确无提供的教师策略；论文标识需补核。

Code license / 代码许可: Apache-2.0; weights / 权重: README explicitly says no provided teacher policy

[Primary source / 主来源](https://github.com/NVlabs/HOVER) [Primary source / 主来源](https://github.com/NVlabs/HOVER#generalist-vs-specialist-policy)

## Metatron

method; imitation_motion_prior; code_checked

Motion, steering, path or sparse body goals and robot state → Whole-body actions

输入：动作、转向、路径或稀疏本体目标与状态 → 输出：全身动作

Official Oct28 2026 release; PDF fetch exceeded web limit; catalog uses official project/repo/model card.

官方2026年10月28日发布；PDF超网页工具大小限制，依据官方项目、仓库与模型卡登记。

Code license / 代码许可: Apache-2.0 framework; weights / 权重: https://huggingface.co/nvidia/Metatron-v1

[Primary source / 主来源](https://github.com/NVlabs/ProtoMotions) [Primary source / 主来源](https://research.nvidia.com/labs/par/projects/metatron/)

## legged_gym

framework; None; code_checked

Environment, algorithm and data configuration → Training/evaluation workflows and checkpoints

输入：环境、算法与数据配置 → 输出：训练／评测流程与权重

legged_gym recommends migration to Isaac Lab; LocoMuJoCo current README v1.2 includes SuperMimic; all framework compatibility is version-specific.

仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: not_verified; weights / 权重: not_applicable_framework; individual checkpoints require separate review

[Primary source / 主来源](https://github.com/leggedrobotics/legged_gym) [Primary source / 主来源](https://arxiv.org/abs/2109.11978)

## Isaac Lab

framework; None; code_checked

Environment, algorithm and data configuration → Training/evaluation workflows and checkpoints

输入：环境、算法与数据配置 → 输出：训练／评测流程与权重



仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: BSD-3 core; Apache-2.0 mimic; dependency-specific licenses; weights / 权重: not_applicable_framework; individual checkpoints require separate review

[Primary source / 主来源](https://github.com/isaac-sim/IsaacLab)

## mjlab

framework; None; code_checked

Environment, algorithm and data configuration → Training/evaluation workflows and checkpoints

输入：环境、算法与数据配置 → 输出：训练／评测流程与权重



仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: Apache-2.0; inherited code notices; weights / 权重: not_applicable_framework; individual checkpoints require separate review

[Primary source / 主来源](https://github.com/mujocolab/mjlab) [Primary source / 主来源](https://arxiv.org/abs/2601.22074)

## mjlab_research

framework; None; code_checked

Environment, algorithm and data configuration → Training/evaluation workflows and checkpoints

输入：环境、算法与数据配置 → 输出：训练／评测流程与权重



仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: not_verified; weights / 权重: not_applicable_framework; individual checkpoints require separate review

[Primary source / 主来源](https://github.com/HybridRobotics/mjlab_research)

## LocoMuJoCo

benchmark_framework; None; code_checked

Environment, algorithm and data configuration → Training/evaluation workflows and checkpoints

输入：环境、算法与数据配置 → 输出：训练／评测流程与权重

legged_gym recommends migration to Isaac Lab; LocoMuJoCo current README v1.2 includes SuperMimic; all framework compatibility is version-specific.

仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: MIT; dataset/model terms separate; weights / 权重: not_applicable_framework; individual checkpoints require separate review

[Primary source / 主来源](https://github.com/robfiras/loco-mujoco) [Primary source / 主来源](https://arxiv.org/abs/2311.02496)

## ProtoMotions3

framework; None; code_checked

Environment, algorithm and data configuration → Training/evaluation workflows and checkpoints

输入：环境、算法与数据配置 → 输出：训练／评测流程与权重



仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: Apache-2.0 code; model licenses separate; weights / 权重: not_applicable_framework; individual checkpoints require separate review

[Primary source / 主来源](https://github.com/NVlabs/ProtoMotions)

## MimicKit

framework; None; code_checked

Environment, algorithm and data configuration → Training/evaluation workflows and checkpoints

输入：环境、算法与数据配置 → 输出：训练／评测流程与权重



仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: Apache-2.0; weights / 权重: not_applicable_framework; individual checkpoints require separate review

[Primary source / 主来源](https://github.com/xbpeng/MimicKit)

## GMR

reference_provider; imitation_motion_prior; code_checked

Human motion and target robot model → Retargeted robot references

输入：人体动作与目标机器人模型 → 输出：重定向机器人参考



仅登记研究与接入候选；不声称本地实现。

Code license / 代码许可: MIT; robot assets retain own terms; weights / 权重: not_applicable_geometric_reference_provider

[Primary source / 主来源](https://github.com/YanjieZe/GMR) [Primary source / 主来源](https://arxiv.org/abs/2510.02252)

## BONES-SEED

dataset; None; code_checked

Human motion collection → Training reference motion dataset

输入：人体动作集合 → 输出：训练动作参考数据

Official SONIC docs report dataset release; data license must be checked separately from code and model license.

数据许可须独立于代码和权重核验。

Code license / 代码许可: not_verified_dataset_license; weights / 权重: not_applicable_dataset

[Primary source / 主来源](https://github.com/NVlabs/GR00T-WholeBodyControl)



Update / 补核：HOVER paper verified / 论文已核验: https://arxiv.org/abs/2410.21229 ; PHC: https://arxiv.org/abs/2305.06456 . SuperMimic current paper / 当前论文 v3 2026-11-19.


## Primary paper corrections / 主论文补核

- MaskedMimic: [paper / 论文](https://arxiv.org/abs/2409.14393)
- BeyondMimic: [paper / 论文](https://arxiv.org/abs/2508.08241)
- Metatron: [paper / 论文](https://arxiv.org/abs/2610.38027)

SuperMimic: Python >=3.13,<3.14; editable mjlab source is ../mjlab_research, not an arbitrary installed mjlab. Freeze both SHAs and uv.lock.

SuperMimic：Python >=3.13,<3.14；mjlab依赖以可编辑方式指向../mjlab_research，不是任意已安装mjlab；须固定两个SHA及uv.lock。
