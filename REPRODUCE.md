## 复现与恢复

工作目录 `/home/jiang/projects/patchdec/PatchDecCodex-V2`。初次复现请用空的输出目录保留原始实验。不要同时启动两个管理器。V1 只读，系统 Python 3.12，使用现成 PatchDec 环境。独立安装的打分依赖仅存放在 .deps。

```bash
ln -s ~/.virtualenvs/PatchDec .venv
mkdir -p data runs logs reports
uv pip install --target .deps --python .venv/bin/python codebleu==0.7.0 tree-sitter-c==0.21.4 tree-sitter==0.22.3 rapidfuzz==4.0.0
source env.sh
python audit.py
CUDA_VISIBLE_DEVICES=0 python probe.py
TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=10 python -u build.py
python extra_data.py
python quality.py
sha256sum data/*.jsonl > data/manifest.sha256
python -m unittest -v test_v2
python score.py runs/V1 legacy24
python config.py
date +%s > started
tmux new-session -d -s patchdec-v2 -n schedule 'source env.sh; FAST=1 python -u manage.py >>logs/manage2.log 2>&1'
tmux new-window -t patchdec-v2 -n telemetry 'bash monitor.sh'
```

初版用 fit.sh、fit_eval.sh 做过拟合，再由 tmux 的 base0 与 base1 各启动三个基线。随后发现 DATA 编号可能引入不可见视图信息。初版数据及格式代码已移到 reports/rev1，不带 clean_ 的初始 B1/B2/B3/B5 与 fit 结果保留，不能入围。修正版管理器从 clean_fit 开始，再运行 clean_ 开头的六个基线。配置见 config.py 和 runs/*/config.json，基线均执行 `CUDA_VISIBLE_DEVICES=卡号 python worker.py 实验名 screen`。实验调度从 reports 下冻结的决定和各目录已完成的 train、pred、metrics 文件恢复，不用重训其他配置。进程失效时先检查 `tmux list-windows -t patchdec-v2`，再执行下列命令。预算从 started 开始，延长时显式调整 BUDGET_SECONDS。失败实验及 OOM 恢复过程留在 experiments.jsonl。若 BUDGET_SECONDS 未指定，默认 28800 秒。只在阶段间检查剩余时间，末段允许已开始的任务自然完成。

```bash
source env.sh
tmux new-window -t patchdec-v2 -n resume 'source env.sh; FAST=1 python -u manage.py >>logs/manage2.log 2>&1'
python report.py
# 对已有预测重算，无需重新生成
python score.py runs/clean_B2full screen
# 缺少推理时的单独执行示例
CUDA_VISIBLE_DEVICES=0 FAST=1 python generate.py runs/clean_B2full screen
```

总览文件由 report.py 更新。以各个 *.metrics.json 为准，不从测试结果选择超参数。

最终模型的单对推理示例，需输入已归一化的两份汇编，同一别名应指向同一符号。对 B3 只写修改行，其他输出形式同时写两侧源码。按模型目录读取配置和权重。

```bash
source env.sh
model=$(python -c 'import json;print(json.load(open("best_model.json"))["primary"]["name"])')
CUDA_VISIBLE_DEVICES=0 python infer.py "runs/$model" ../PatchDecCodex/example/before.asm ../PatchDecCodex/example/after.asm --out example_prediction
CUDA_VISIBLE_DEVICES=0 python infer.py runs/focus_domainFull ../PatchDecCodex/example/before.asm ../PatchDecCodex/example/after.asm --out example_full
python compare.py "$model"
```

离线对比以同一 V2 分词器计算 V1 存档预测和 V2 的词元 F1。V1 旧统计对复合赋值与位移等操作符的切分不同。如要查阅最初的原始值，参见 ../PatchDecCodex/eval/expanded/analysis.json。复现实验按当前 manage.py 一次运行即可。实际运行中在阶段交界加入了配额、领域初始化和采样对照，已完成试验通过调度器恢复直接复用。

补充同上限对照。原 V1 适配器位于 ../PatchDecCodex/runs/expanded，仅作只读引用。V1matched/config.json 已记录 V1 基座和模板。原始档案和重新推理分列，两者也可能受批量解码的数值差异影响。以下命令按分组顺序执行，不要求与本次相同的并发方式。

```bash
source env.sh
export FAST=1
mkdir -p runs/V1matched
test -e runs/V1matched/model || ln -s "$PWD/../PatchDecCodex/runs/expanded" runs/V1matched/model
python generate.py runs/V1matched legacy24 test_cases original_test matrix
python generate.py runs/focus_domainFull original_test matrix
for d in runs/V1matched runs/focus_domainFull; do
  python score.py "$d" legacy24 test_cases original_test --rich
  python score.py "$d" matrix
done
python compare.py matched_domainCompact --baseline V1matched
python compare.py focus_domainFull --baseline V1matched
python report.py
```

统计检验与最终文档在三个模型都完成同预算复核后生成。

```bash
source env.sh
OPENBLAS_NUM_THREADS=2 python paired_analysis.py
python tables.py
python report.py
python -m unittest -v test_v2
sha256sum -c data/manifest.sha256
```

初版的小样本及筛选结果供审计。reports/rev1/ 下保留初版格式、配置、数据和阶段性清单；最终选型只读 revision=2。复现以当前数据版本和运行配置为准。long、scale、领域初始化和继续训练加载的上游路径见 init 字段。执行所有旧阶段不是重现已冻结模型推理的前置条件。
