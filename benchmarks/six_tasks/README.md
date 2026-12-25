# Table 6 · Six tasks on eight bipeds

[English](../../README.md) · [中文](../../README.zh-CN.md) · [Task definitions](../../openmotion/catalog/common_task_contract_v3.json) · [Selection and hashes](protocol.json)

```bash
python benchmarks/six_tasks/reproduce.py
python benchmarks/six_tasks/reproduce.py --csv table6.csv
```

Each row of [cells.csv](cells.csv) describes one deployment and task. The script checks file integrity, task coverage and counts before summing the six cells for each deployment. It uses a two-sided Wilson interval with z = 1.96 on the pooled pass fraction. The interval describes the recorded trials. It does not estimate variation across retrained policies or new robot models.

- **Design** · 8 robot models, 9 robot and policy pairs, 15 configurations, 6 tasks, 50 held-out initial states per cell. Selection seeds 81001–81020. Evaluation seeds 91001–91050. Each timed trial lasts up to 20 seconds.
- **Command modes** · OL issues a preset command. CG adds heading and cross-track feedback on yaw rate. Six pairs offer both modes. Hardware, checkpoints and task requirements vary across rows.
- **Measurements** · `passed` counts trials satisfying the locomotion protocol. `upright` counts full-horizon trials. The flat-ground CoT column uses `mean_cot` from flat tracking. Other mean fields are supplied at their archived precision. H is nominal trunk height. CoT is based on positive mechanical work.
- **Revision history** · The initial summary contained 4,200 trials. Correcting the AGILE command update replaced 50 open-loop stop/go trials and added 300 guided trials. Only the corrected stop/go results contribute to the final 4,500 trials. The hashes in `protocol.json` identify the selection record, original summary and command correction.
- **Scope** · This is aggregate reproduction. Episode trajectories, original training checkpoints and external robot assets are not included. Cell means cannot reconstruct an individual trajectory or a paired confidence interval.

## 中文说明

每行是一组部署配置在一项任务上的汇总，共 90 行。脚本校验数据文件、任务覆盖与计数，再汇总每种配置的六项任务。总体完成率的 Wilson 95% 区间取 z = 1.96，统计对象是所记录的试验。直立表示运行满 20 秒，任务通过还要求满足行进、走廊和相应的跟踪条件。平地机械运输成本取平地任务的均值。

原始汇总为 4,200 次。修正 AGILE 指令更新后，替换 50 次开环启停结果并增加 300 次走廊引导结果，最终计入 4,500 次。开发种子为 81001–81020，留出测试种子为 91001–91050。汇总文件适合复算论文表格，重跑仿真还需要外部模型、权重和原生环境。
