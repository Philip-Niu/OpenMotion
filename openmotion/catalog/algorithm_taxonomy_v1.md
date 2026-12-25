# Locomotion algorithm taxonomy / 运动算法分类

## Templates and structured feedback / 模板与结构化反馈

Organize locomotion around reduced-order templates, periodic mechanisms or analytically designed feedback laws.

以降阶模板、周期机构或解析设计的反馈律组织运动控制。

State, command, phase, contact and template parameters. Stability measures, footholds, references or feedback actions. Model/reference generation and controller adapter.

状态、指令、相位、接触与模板参数。稳定性指标、落脚点、参考轨迹或反馈动作。模型／参考生成与控制器适配层。

## Explicit models and optimization / 显式模型与优化

Use explicit dynamics or kinematics to solve constrained trajectory, receding-horizon or task-space control problems.

利用显式动力学或运动学求解约束轨迹、滚动时域或任务空间控制问题。

Model, estimated state, objectives, constraints and contacts. Trajectories, forces, joint references or torques. Planner/controller adapter; optimizer component below it.

模型、状态估计、目标、约束与接触。轨迹、接触力、关节参考或力矩。规划器／控制器适配层；其下为优化器组件。

## Reward-driven policy learning / 奖励驱动策略学习

Learn policies from interaction using task rewards; adaptation and randomization are supporting mechanisms.

通过交互与任务奖励学习策略；适应与随机化属于支持机制。

Training rollouts and rewards; deployment observations and commands. Training produces parameters; deployed policies produce actions. Training entry point and checkpoint/controller adapter.

训练期轨迹与奖励；部署期观测与指令。训练产生参数；部署策略产生动作。训练入口与权重／控制器适配层。

## Demonstration and motion priors / 示范与运动先验

Specify behavior with reference motion, demonstrations or learned motion distributions; may use reinforcement learning internally.

以参考动作、示范或学习的运动分布规定行为；内部可使用强化学习。

Motion data, retargeting model, task goal and robot state. Robot motion references, skill representations or policy actions. Data/reference provider, training entry point and policy adapter.

动作数据、重定向模型、任务目标与机器人状态。机器人动作参考、技能表示或策略动作。数据／参考提供层、训练入口与策略适配层。

Locomotion infrastructure survey taxonomy; references are not implementations.

运动基础设施综述分类；参考条目不代表实现。

Perception, generative references, universal/multi-motion control, cross-body transfer and privileged adaptation are independent capability axes, not primary families. Missing tags mean unreviewed or not explicitly evidenced, not absent.

感知、生成参考、通用／多动作控制、跨本体迁移与特权适应属于独立能力轴，不是主类别。标签缺失表示未审查或缺少明确证据，不表示不存在。

PPO updates policy parameters; MPC organizes online planning; WBC translates task objectives into dynamically or kinematically feasible commands. They are composable roles, not equivalent competing controllers.

PPO更新策略参数；MPC组织在线规划；WBC将任务目标转化为动力学或运动学可行命令。它们是可组合角色，不是等价竞争控制器。

No claim of exhaustive field coverage or new runtime verification; capability links and support metadata have their own earlier dates. ONNX is a serialization/runtime boundary, not evidence of PPO or imitation provenance.

不声称穷尽领域或完成新的运行核验；能力关联与支持元数据保留其原有较早日期。ONNX是序列化／运行边界，不能证明PPO或模仿学习来源。

| ID | Primary | Role | Local evidence |
|---|---|---|---|
|zmp|template_feedback|stability_criterion|reference_only; catalog_only|
|lipm|template_feedback|model_or_planner|reference_only; catalog_only|
|zmp_preview|template_feedback|execution_controller|bounded_local_link; component_tested_walker_not_integrated|
|capture_point|template_feedback|model_or_planner|bounded_local_link; catalog_only|
|dcm|template_feedback|model_or_planner|bounded_local_link; catalog_only|
|slip|template_feedback|model_or_planner|reference_only; catalog_only|
|raibert_hopping|template_feedback|execution_controller|bounded_local_link; catalog_only|
|cpg_ijspeert|template_feedback|execution_controller|bounded_local_link; catalog_only|
|virtual_model_control|template_feedback|execution_controller|reference_only; catalog_only|
|centroidal_momentum|template_feedback|dynamics_representation|reference_only; catalog_only|
|operational_space|model_optimization|execution_controller|reference_only; catalog_only|
|whole_body_qp|model_optimization|optimization_component|reference_only; catalog_only|
|tsid|model_optimization|execution_controller|reference_only; catalog_only|
|contact_implicit_trajectory_optimization|model_optimization|optimization_component|reference_only; catalog_only|
|direct_collocation_contact|model_optimization|optimization_component|reference_only; catalog_only|
|crocoddyl_fddp|model_optimization|optimization_component|reference_only; catalog_only|
|ocs2_sqp|model_optimization|optimization_component|reference_only; catalog_only|
|convex_mpc_mini_cheetah|model_optimization|execution_controller|reference_only; catalog_only|
|perceptive_nmpc_anymal|model_optimization|research_system|reference_only; catalog_only|
|wbc_impulse_mpc|model_optimization|research_system|reference_only; catalog_only|
|whole_body_mppi|model_optimization|execution_controller|reference_only; catalog_only|
|mujoco_ilqr_mpc|model_optimization|execution_controller|reference_only; catalog_only|
|legged_gym_ppo|reward_rl|training_method|reference_only; catalog_only|
|rma|reward_rl|training_method|reference_only; catalog_only|
|dreamwaq|reward_rl|training_method|reference_only; catalog_only|
|walk_these_ways|reward_rl|training_method|reference_only; catalog_only|
|extreme_parkour|reward_rl|research_system|reference_only; catalog_only|
|anymal_parkour|reward_rl|research_system|reference_only; catalog_only|
|humanoid_gym|reward_rl|research_system|reference_only; catalog_only|
|asap|reward_rl|training_method|reference_only; catalog_only|
|lipschitz_humanoid|reward_rl|training_method|reference_only; catalog_only|
|deepmimic|imitation_motion_prior|training_method|reference_only; catalog_only|
|amp|imitation_motion_prior|training_method|reference_only; catalog_only|
|ase|imitation_motion_prior|training_method|reference_only; catalog_only|
|phc|imitation_motion_prior|research_system|reference_only; catalog_only|
|pulse|imitation_motion_prior|training_method|reference_only; catalog_only|
|h2o|imitation_motion_prior|research_system|reference_only; catalog_only|
|omnih2o|imitation_motion_prior|research_system|reference_only; catalog_only|
|gmr|imitation_motion_prior|reference_provider|reference_only; catalog_only|
|protomotions|imitation_motion_prior|research_system|reference_only; catalog_only|
|almi|imitation_motion_prior|research_system|reference_only; catalog_only|
|tvlqr|template_feedback|execution_controller|reference_only; catalog_only|
|mpc_net|model_optimization|policy_distillation|reference_only; catalog_only|
|residual_rl|reward_rl|training_method|reference_only; catalog_only|
|domain_randomization|reward_rl|training_mechanism|reference_only; catalog_only|
|passive_dynamic_walking|template_feedback|locomotion_method|reference_only; catalog_only|
|hybrid_zero_dynamics|template_feedback|locomotion_method|reference_only; catalog_only|
|clf_qp_biped|model_optimization|execution_controller|reference_only; catalog_only|
|ddp|model_optimization|numerical_optimizer|reference_only; catalog_only|
|ilqr|model_optimization|numerical_optimizer|reference_only; catalog_only|
|slq|model_optimization|numerical_optimizer|reference_only; catalog_only|
|cem_mpc|model_optimization|numerical_optimizer|bounded_local_link; component_tested|
|mppi|model_optimization|numerical_optimizer|bounded_local_link; component_tested|
|ppo|reward_rl|training_optimizer|reference_only; catalog_only|
|sac_legged|reward_rl|training_optimizer|reference_only; catalog_only|

Primary sources / 主来源

- [ppo](https://arxiv.org/abs/1707.06347)
- [rl_locomotion](https://github.com/leggedrobotics/legged_gym)
- [rma](https://www.roboticsproceedings.org/rss17/p011.html)
- [deepmimic](https://xbpeng.github.io/projects/DeepMimic/index.html)
- [amp](https://xbpeng.github.io/projects/AMP/index.html)
- [ocs2](https://github.com/leggedrobotics/ocs2)
- [crocoddyl](https://github.com/loco-3d/crocoddyl)
- [mujoco_mpc](https://github.com/google-deepmind/mujoco_mpc)
- [perceptive_mpc](https://arxiv.org/abs/2208.08373)