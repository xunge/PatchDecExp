# PatchDec V2

[核心结论](CONCLUSIONS.md) · [同预算复核](EVALUATION.md) · [推理和训练命令](REPRODUCE.md)

独立研究目录。当前结果见 [实验报告](OVERNIGHT_REPORT.md)、[动态进度](progress.md)、[汇总 CSV](EXPERIMENT_SUMMARY.csv)、[最佳候选](BEST_MODEL.md)。估计的实验时间上限从 started 记录的时间计，按任务边界执行。所有时间均为 UTC。

- [V1 审计](V1_AUDIT.md) 和 [数据划分](DATASET_REPORT.md)
- [方法与口径](METHODS.md)、[消融对照](ABLATION_REPORT.md)、[误差样例](ERROR_ANALYSIS.md)
- [运行与恢复](REPRODUCE.md)
- [实验事件](experiments.jsonl)、[队列](experiment_queue.yaml)、[开发集排行榜](leaderboard.json)

第一版实验保留在 runs/fit* 和 runs/B*，存在跨视图 DATA 编号跳号风险，不参与最终选择。修复后的过拟合和基线使用 clean_ 前缀，之后的消融及扩展试验配置带 revision=2。models 均为本地研究用权重。使用前检查指标和失败例，勿将结果视为可信原始源码。

查看当前运行状态

```bash
cd /home/jiang/projects/patchdec/PatchDecCodex-V2
tmux list-windows -t patchdec-v2
tail -n 15 logs/manage2.log
tail -n 5 experiments.jsonl
nvidia-smi
```

恢复前确认管理器已退出。每个运行的配置、训练、生成、离线评分和预测均存放在同名 runs 子目录。仅在独立完整开发集评估并冻结选型后运行测试。
