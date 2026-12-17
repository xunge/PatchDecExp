# 当前候选

截至 2026-12-17 21:06:13 UTC，matched_domainCompact 已按完整开发集冻结。依据 dev_cases，路径为 `runs/matched_domainCompact/model`。 该模型只恢复修改行，无法独立生成两侧完整 C。 完整源码候选为 `runs/focus_domainFull/model`。

仅依据开发集排名。分数为混合 token F1 × 0.30、行 F1 × 0.28、正例编辑 EM × 0.12、正确无变化率 × 0.12、正例报告变化率 × 0.10、格式有效率 × 0.08 之和。短程 screen 仅作初筛。模型完整配置和训练日志均在同名目录。

[同预算评估](EVALUATION.md) · [推理命令](REPRODUCE.md) · [独立补丁分析](CONCLUSIONS.md)
