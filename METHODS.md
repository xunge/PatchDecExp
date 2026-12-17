[sft.py](sft.py) 使用单卡独立训练，全参 FP32 主参数配 BF16 autocast，LoRA 基座 BF16，Attention、MLP 七种投影。SDPA、fused AdamW、动态右 padding、按实际长度分桶。整批加权分母、一次 shift、梯度范数裁剪 1。每个配置按整步累计非 padding 输入与目标 token，监督 token 包含 EOS。两卡并行搜索配置，不用 DDP。初始三种配置在 mini 上各训练 96 步，随后从基座重新开始。每个独立实验只保存其结束权重，不保存优化器。中断的训练可从该实验开头重跑，已完成阶段自动跳过，生成能复用 .partial。

B1 单函数分开预测后确定性计算差异，B2 完整 diff，B3 仅修改行或 NO_CHANGE，B4 先输出前版本，再通过原行偏移、删除行数与新增文本的 JSON 序列恢复后版本，B5 复用原始短提示。B2 与 B5 的行格式相同。没有使用辅助损失，weight 系列按增删行提高 token 权重，跨行 token 依照覆盖字符比例分摊。LoRA、全参和基座学习率不同。长训练和两阶段初始化均单独标识。训练池和来源见 DATASET_REPORT.md，各实验实际样本、LR、步数和吞吐见 EXPERIMENT_SUMMARY.csv。峰值显存是 Torch 张量分配量，GPU 平均负载取训练进程窗口的 nvidia-smi 采样，可能包含加载、同卡解码验证以及保存。首次基线中的 B5 生成和快速解码一致性检查有同卡重叠，不直接比较它们的端到端速度。

[generate.py](generate.py) 和 [score.py](score.py) 独立运行。生成不接收参考答案，前后匿名符号仍假设已正确归一化。先以原 HF 贪心生成做基准。快速解码使用 [fast.py](fast.py) 预分配 KV 和 CUDA Graph，在 B2 的 screen 72 条预测（含结束状态）均与原结果相同；每个配置的生成实现见 timing.json，未承诺跨模型逐 token 一致。静态失败可回退动态生成。

指标以方向和重复数计，按全集统计交集计算 micro P/R/F1，macro 取真实修改例的逐例 F1 算术平均。表中 token 和行 F1 含对照误报；positive 子集另列于 metrics.json。主 EM 比较正例的有序增删行列表，位置另计。方向正确率分母为忽略方向后匹配的行数，位置为双侧行下标及方向序列全部相同的正例比例。额外行比例为多报行除预测行数。解析失败保留在分母，严格模式无预测编辑，partial 单独统计可提取片段。对照无效计为未识别，不作为正确无变化。假阴性含无效。源码相似度按字符及词元 Levenshtein，未变化上下文以共享行序列计算。CodeBLEU 和树结构用 codebleu 0.7.0 与 tree-sitter C 计算逐侧均值，语法子树匹配为 AST 代理，仅在 rich 评估中提供。匿名评估按实体种类及首次出现顺序做单射改名，保留参数位置、func0、字段偏移及字面量，完整 diff 共享同一张表。B3 只对可见编辑匿名化，不推断完整源码。未计算或无定义为留空，不能作零处理。


初版 6 个短程基线和 3 个过拟合探针保留供审计，CSV 中 revision=1。修正版 revision=2 将 DATA 按可见输入重编号，并重新构建冲突清单。只用修正版排名。mixture 将约四分之一真实补丁组替换成两侧的单函数反编译样本。stage2 使用 B1 权重初始化，阶段一额外 token 不计入阶段二预算。

实测旧 null30 只达到 20.38%，因可用跨级对照不足，不纳入候选排名。quota0、quota10、quota20、quota30 改为先分词、排除过长及重复输入，再按两类长度分位数形成每批 10 条的固定配额。仅在 quota 系列内部比较无变化比例。真实比例在 CSV 的 observed_null 字段。不同预算、batch 和数据版本之间不作单因素归因。

领域初始化对照采用本机 llm4decompile-1.3b-v1.5 与 DeepSeek-Coder-1.3B，已检查两者 BOS/EOS、词表大小与 screen 提示 token 数。domainCompact 与 scale_longCompactHigh 的输入预算、监督量、初始化以外超参数一致。domainFull 的对照 scale_stageLong 还经过单函数预训练，多一阶段，需区别解读。无法独立核实外部预训练数据是否含评测代码。capacity 系列是 6.7B Rank 16 短训，不能与 1.3B 长训直接作容量归因。bridge 和 continueCompact 比较从全 diff 和短 diff 两种路径继续相同短 diff 任务。

focus 和 matched 组从相同领域模型继续，每组新增 3200 万 token，唯一主动改变的参数是有两个优化视图时跨级抽样概率（0.92 和 0.55），真实分布取 train.json。共同设为反向 25%、高优化偏好 70%、无变化配额 20%。独立开发复核优先保留两种输出形式，并附原始 DeepSeek 路线及高优化分数较好的候选。所有尝试由开发数据驱动，冻结后才使用测试结果。
