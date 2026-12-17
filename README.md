# PatchDec 双版本 C 函数恢复实验

本目录下的路径都相对于 `/home/jiang/projects/patchdec/PatchDecCodex`。直接使用 [扩展训练的 LoRA](runs/expanded/) 时还需本机 DeepSeek Coder 1.3B Base 权重，默认路径为 `/home/jiang/share/model/deepseek-coder-1.3b-base`。基座、两批输入及上游 v14 脚本未修改。

## 使用

环境为 Python 3.12.3、Torch 2.7.1+cu128、Transformers 4.51.3、PEFT 0.13.2、Accelerate 1.16.0。复用已验证的 `~/.virtualenvs/PatchDec`，本目录的 `.venv` 是软链接。完整包清单在 [environment.txt](environment.txt)。另需 GNU addr2line 才能提取训练弱标签。没有修改全局包。以下是新机器的安装参考，本次没有重装。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python transformers==4.51.3 peft==0.13.2 accelerate==1.16.0 tokenizers==0.21.4
```

输入已按 v14 对象文件格式归一化的两份汇编文本，两个文件里的同名匿名符号需要代表相同实体。模型不接收优化等级、参考 C、调试符号或其他视图。命令示例如下。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python evaluate.py --adapter runs/expanded --asm before.asm after.asm --out prediction
```

输出 `before.c`、`after.c` 和 `shared.diff`，并保留原始生成日志。共享源码每行首字符为空格、减号或加号，分别代表共享、删除或新增。无变化时只生成共享行。它不含统一 diff 的文件头或 hunk 坐标。输出是规范化 C，未验证能独立编译。格式不合法或截断时命令报错。使用新输出目录可避免混入旧结果。

## 数据与训练

1. 用上游 `../patchdec_dataset_v14.py` 的严格字段和符号策略导出两个冻结快照。v45、v55 各有独立的 frozen_projects.json、report.json 和隔离记录。v14 重跑需指定新输出目录，复用已有冻结计划时加 `--resume`。project55 导出的验证和测试均为空。
2. [prepare.py](prepare.py) 要求每侧原始函数最多 30 行，原始和规范化增删各自合计最多 4 行，每侧规范化汇编最多 1700 字符，且四个优化级别齐全。先依据 v14 审计映射统一 func/global 身份。其他标识符沿用 v14，标签仍不一致的整组丢弃。随后 [common.py](common.py) 按可见输入首次出现顺序重新编号，源码独有符号最后编号。这样不同输入的标签可能存在等价重命名。跨组相同输入或一输入多标签均整组隔离，拒绝项目跨集合重叠。隔离名单见 [data/quarantine.json](data/quarantine.json)，未将不可辨识补丁当作无变化。
3. 四视图紧凑存储在 [data](data/) 中，origin 保留上游文件、行号与 sample_id。训练集共 1568 个补丁，project45 提供 949 个，project55 提供 619 个。验证集 7 个均来自 libevent。测试集 24 个，libwebp 占 22 个。不要把不同优化组合作为独立补丁计算置信度。
4. 仅训练时用原始目标文件 SHA256、.text 段、指令条数和助记符检查后，通过 addr2line 对齐原始源码行。映射到 350354 个指令位置，其中 53217 个落在增删行。未映射位置忽略，空对照的已映射位置设为负例。优化、内联、宏和行表会造成误差。未使用 LLVM IR 作为额外输入。验证日志的定位损失为零表示未标注。
5. [train.py](train.py) 每组每轮采样同级正向、跨级正向、对应逆向、同源码跨级对照。四组序列联合训练，隐状态只读到提示末尾。生成采用响应位置交叉熵，增删行权重 4。辅助头包含同补丁跨级余弦距离、方向排序间隔、无变化分类和排序、指令定位二元损失。定位使用指令末 token 和提示末状态的投影点积。可传 `--weights 0 0 0 0` 关闭辅助损失，采样不变。辅助头保存在 heads.pt，仅用于训练。推理直接合并 LoRA 并贪心解码。
6. 扩展实验从基座独立启动，BF16、SDPA、融合 AdamW、双卡 DDP、LoRA r=16、alpha=32，覆盖注意力与 MLP 七种投影。每卡每步 2 组，全局 16 序列，1 轮共 392 步。长度上限 4096，超出会报错。按验证集加权生成损失保存最佳适配器，无优化器断点。首次单卡小样本运行早于 DDP 和 autocast 改动，随后用最终训练脚本做了双卡复测。
7. [evaluate.py](evaluate.py) 支持完整 4×4 正向矩阵、O3→O0 逆向和两个 O0→O3 同源码对照。默认正向只跑 O0→O0 与 O0→O3。相同提示只生成一次，指标仍按用例统计。[analyze.py](analyze.py) 用相邻共享行唯一定位修改块，检查能否将预测补丁应用到参考前版本。编辑精确匹配只比带符号的增删行序列，双侧严格匹配比较还原后的完整文本。带符号 token F1 统计增删分别计数的词元多重集，忽略位置，不能代表语义正确性。非法输出按失败处理，无变化误报需同时报告有效数。跨视图与逆向一致性比较重新编号的非空编辑。没有运行生成的 C。

## 复现扩展实验

从空输出目录执行以下步骤。已有训练结果时只需执行评估，使用新的输出目录。完整的实际命令按启动顺序附在文末。

```bash
mkdir -p logs; python3 ../patchdec_dataset_v14.py --root ../runs/clang18_full_llvm_project45 --out v45 --max-source-lines 30 --max-changed-lines 4 --no-progress >logs/v45.log 2>&1
python3 ../patchdec_dataset_v14.py --root ../runs/clang18_full_llvm_project55 --out v55 --max-source-lines 30 --max-changed-lines 4 --no-progress >logs/v55.log 2>&1
python3 prepare.py v45 v55 --out data --dwarf >logs/data.log 2>&1
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/torchrun --standalone --nproc-per-node=2 train.py --data data --out runs/expanded --epochs 1 >logs/expanded.log 2>&1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u evaluate.py --data data --adapter runs/expanded --out eval/expanded --matrix --batch 48 --max-new 384 >logs/evaluate.log 2>&1
.venv/bin/python analyze.py eval/expanded
.venv/bin/python -m unittest -v test_patchdec
```

## 本轮结果与边界

[训练日志](logs/expanded.log) 显示 392 步正常完成，验证集加权生成损失 0.2888。单卡峰值张量分配约 51 GB。七项 [自动化测试](logs/final-tests.log) 通过。适配器 SHA256 为 `0c7c0f9421123459f71ea27c7161d7743b3c24a9eaa509d804d94e9c570141d4`。

| 类型 | 例数 | 可解析 | 编辑序列精确匹配 | 带符号 token F1 |
|---|---:|---:|---:|---:|
| 同级 | 96 | 81 | 1 | 31.71% |
| 跨级 | 288 | 260 | 0 | 38.93% |
| 逆向 | 24 | 23 | 0 | 38.80% |
| 无变化 | 48 | 47 | 10 | 不适用 |

正向 384 例中只有 1 例预测编辑能应用在参考前版本上并得到参考后版本，两侧全文同时精确匹配为 0。没有一个补丁满足 16 个组合非空编辑全一致。无变化对照中 37 个误报，10 个正确输出无修改，1 个无效。追加的 [gate.py](gate.py) 用训练时的分类头独立计算变化分数，以预设 0.5 阈值选择是否保留预测编辑，未减少误报，正向仍保留 281 个非空编辑。没有在测试数据上选择阈值。保留原始输出供审查。

| 修改前 / 修改后 F1 | O0 | O1 | O2 | O3 |
|---|---:|---:|---:|---:|
| O0 | .405 | .444 | .456 | .485 |
| O1 | .492 | .343 | .350 | .361 |
| O2 | .474 | .289 | .264 | .283 |
| O3 | .479 | .297 | .273 | .273 |

456 个用例仅对应 193 个独特输入。详见 [指标](eval/expanded/metrics.json)、[应用与一致性](eval/expanded/analysis.json)、[原始输出](eval/expanded/predictions.jsonl) 和 [判别头](eval/expanded/gate.json)。[基座对照](eval/base/metrics.json) 在 120 个用例中均未按定制格式输出，不能据此推断相对其他反编译方法的效果。单独的 [双文件推理样例](example/prediction/shared.diff) 将原本的判断条件修改误写成重复函数调用，说明格式通过不足以说明正确。项目分布偏斜、无真正去符号验证、无跨编译器实验、未做分模块消融或动态等价验证。现有证据不支持方法已实现优化不变性。下一轮优先比较直接编辑监督和共享源码监督，增加优化引起的困难负例并以独立验证项目校准判别头。

## 本轮终端命令原始记录

以下记录包含环境探测、启动、调试和状态查询，按启动顺序排列。部分命令并发执行，进程号只对本次运行有效，请勿整段重放。文件创建和修改通过编辑器补丁完成。初期 pilot 在加入输入侧重编号前生成，已由 sample 取代。基座对照使用添加相同提示缓存前的评估脚本。外部程序 addr2line 的逐目标文件调用见 prepare.py 的 dwarf 函数。

<details>
<summary>展开实际执行的全部 Shell 命令</summary>

```bash
# 1
pwd; ls -la; ls -lh /home/jiang/share/model/deepseek-coder-1.3b-base/; nvidia-smi; df -h .; which python3 uv pip; python3 -m pip list | grep -E 'torch|transform|peft|accelerate'; ls ../runs/clang18_full_llvm_project{45,55} | head -55; grep -nE '^class |^def ' ../patchdec_dataset_v14.py | head -100

# 2
ls -d ../.*venv* ~/miniconda3/envs/* ~/.conda/envs/*; ls ../runs/clang18_full_llvm_project45/batch-02; head -1 ../runs/clang18_full_llvm_project45/batch-02/normalized/train.jsonl | python3 -c 'import json,sys; print([(k,len(str(v))) for k,v in json.load(sys.stdin).items()])'; sed -n '1666,1710p;2078,2115p' ../patchdec_dataset_v14.py; cat /home/jiang/share/model/deepseek-coder-1.3b-base/config.json; uv cache dir

# 3
find /home/jiang -maxdepth 6 -name pyvenv.cfg 2>/dev/null | head -30; ls ~/.cache/uv/wheels-v*/index*/*/torch 2>/dev/null; head -1 ../runs/clang18_full_llvm_project45/batch-02/normalized/train.jsonl | python3 -c 'import json,sys; d=json.load(sys.stdin); print(str(d["assembly_records"])[:600],d["metadata"].keys(),str(d["llvm_context_before"])[:350])'; sed -n '1497,1530p' ../patchdec_dataset_v14.py; ls ../runs/clang18_full_llvm_project55/batch-*/normalized/train.jsonl | wc -l

# 4
uv pip list --python ~/.virtualenvs/PatchDec/bin/python | grep -Ei 'torch|transform|peft|accelerate|tokenizers|safetensors'; head -1 ../runs/clang18_full_llvm_project45/batch-02/normalized/train.jsonl | python3 -c 'import json,sys; d=json.load(sys.stdin); r=d["assembly_records"]["before"];print(r.keys(),str(r)[800:1350],str(d["metadata"]["object_before"])[:450])'; head -1 ../dataset_patchdec_v14_full/train.jsonl | python3 -c 'import json,sys; d=json.load(sys.stdin);print(d["symbol_alignment_audit"],d["provenance"])'

# 5
mkdir -p logs; python3 ../patchdec_dataset_v14.py --root ../runs/clang18_full_llvm_project45 --out v45 --max-source-lines 30 --max-changed-lines 4 --no-progress >logs/v45.log 2>&1

# 6
ln -s ~/.virtualenvs/PatchDec .venv; uv pip freeze --python .venv/bin/python > environment.txt; .venv/bin/python -c 'import torch,peft,transformers; print(torch.cuda.get_device_name(),torch.cuda.is_bf16_supported())'; tail -c 500 logs/v45.log; which addr2line; head -1 ../runs/clang18_full_llvm_project45/batch-02/normalized/train.jsonl | python3 -c 'import json,sys,os; d=json.load(sys.stdin);r=d["assembly_records"]["before"];print(str(r["model"])[:200],os.path.exists(d["metadata"]["object_before"]),d["llvm_ir_raw_before"])'

# 7
ls -lh v45; tail -c 400 logs/v45.log; sed -n '1740,1779p' ../patchdec_dataset_v14.py; ls ../runs/clang18_full_llvm_project55/batch-01/normalized/

# 8
ls -lh v45; tail -c 300 logs/v45.log; head -1 ../runs/clang18_full_llvm_project45/batch-02/normalized/train.jsonl | python3 -c 'import json,sys,subprocess; d=json.load(sys.stdin);print(d["line_before"],d["file_before"]);subprocess.run(["addr2line","-e",d["metadata"]["object_before"],"0x520","0x524"])'; head -1 ../dataset_patchdec_v14_full/train.jsonl | python3 -c 'import json,sys; print(json.load(sys.stdin)["assembly_normalized_before"][:650])'

# 9
tail -c 500 logs/v45.log; ls -lh v45; sed -n '1531,1557p' ../patchdec_dataset_v14.py; head -1 ../dataset_patchdec_v14_full/train.jsonl | python3 -c 'import json,sys;print(json.load(sys.stdin)["assembly_normalized_before"][-400:])'; .venv/bin/python -c 'from transformers import AutoTokenizer; t=AutoTokenizer.from_pretrained("/home/jiang/share/model/deepseek-coder-1.3b-base");print(t.bos_token_id,t.eos_token_id)'

# 10
ls -lh v45; tail -c 400 logs/v45.log; ps -o pid,etime,pcpu,rss,comm -C python3 | head; sed -n '1810,1834p' ../patchdec_dataset_v14.py

# 11
python3 ../patchdec_dataset_v14.py --root ../runs/clang18_full_llvm_project55 --out v55 --max-source-lines 30 --max-changed-lines 4 --no-progress >logs/v55.log 2>&1

# 12
ls -lh v45; tail -c 400 logs/v45.log; grep -n 'identical_assembly\|identical_normalized' ../patchdec_dataset_v14.py; head -c 200 v55/frozen_projects.json

# 13
ls -lh v45 v55; tail -c 500 logs/v45.log; tail -c 300 logs/v55.log; pgrep -af '^python3 ../patchdec'

# 14
cat /proc/83549/io; ls -lh ../runs/clang18_full_llvm_project45/batch-02/normalized/train.jsonl; sed -n '1835,1858p' ../patchdec_dataset_v14.py; ls -lh v45

# 15
ls -lh v45 v55; tail -c 350 logs/v45.log; tail -c 350 logs/v55.log; cat /proc/83549/io 2>/dev/null || true

# 16
date -u; ls -la v45; ls -la v55; sed -n '1910,1950p' ../patchdec_dataset_v14.py; head -1 ../dataset_patchdec_v14_full/train.jsonl | python3 -c 'import sys,json;print(json.load(sys.stdin)["filter_metrics"])'

# 17
python3 prepare.py ../dataset_patchdec_v14_full --out pilot --limit 32 --dwarf >logs/pilot.log 2>&1

# 18
tail -c 500 logs/pilot.log; ls -lh v45; cat /proc/85158/io | head; cat .venv/pyvenv.cfg | head; head -5 environment.txt

# 19
cat logs/pilot.log; ls -lh pilot; ls -lh v45; tail -c 300 logs/v55.log; grep -E '^(torch|transformers|accelerate|peft|tokenizers)==' environment.txt

# 20
cat logs/pilot.log; ls -lh v45 v55; cat /proc/83549/io | head

# 21
python3 prepare.py ../dataset_patchdec_v14_full --out sample --limit 32 --dwarf >logs/sample.log 2>&1

# 22
cat logs/pilot.log; ls -lh v45; tail -c 300 logs/v45.log; head -c 200 pilot/train.jsonl

# 23
cat logs/sample.log; ls -lh v45 v55; tail -c 240 logs/v55.log; CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u train.py --data sample --out runs/sample --epochs 2 >logs/train-sample.log 2>&1

# 24
python3 prepare.py v45 v55 --out data --dwarf >logs/data.log 2>&1

# 25
tail -20 logs/train-sample.log; cat logs/data.log; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv; date -u

# 26
tail -20 logs/train-sample.log; cat logs/data.log; ls -lh data; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv

# 27
tail -10 logs/train-sample.log; ls -lh data; cat logs/data.log; wc -l v{45,55}/*.jsonl

# 28
tail -10 logs/train-sample.log; cat logs/data.log; ls -lh data; date -u; nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw --format=csv

# 29
tail -8 logs/train-sample.log; cat logs/data.log; ls -lh data; head -c 200 sample/stats.json; cat /proc/$(pgrep -f '^python3 prepare.py'|head -1)/io | head

# 30
tail -5 logs/train-sample.log; ls -lh runs/sample; cat logs/data.log; nvidia-smi topo -m | head

# 31
cat logs/data.log; ls -lh data; cat /proc/$(pgrep -f '^python3 prepare.py' | head -1)/io | head; date -u

# 32
cat logs/data.log; ls -lh data; grep -E '^torch|^peft|^transformers' environment.txt; ls .venv/bin/torchrun; cat /proc/$(pgrep -f '^python3 prepare.py'| head -1)/io | head

# 33
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/torchrun --standalone --nproc-per-node=2 train.py --data sample --out runs/check --epochs 1 >logs/check.log 2>&1

# 34
tail -c 1200 logs/check.log; cat logs/data.log; ls -lh data; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv

# 35
tail -c 1200 logs/check.log; cat logs/data.log; ls -lh data; cat /proc/$(pgrep -f '^python3 prepare.py' | head -1)/io | head; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv

# 36
tail -c 1200 logs/check.log; cat logs/data.log; ls -lh data; date -u

# 37
tail -3 logs/check.log; cat logs/data.log; ls -lh data; cat /proc/$(pgrep -f '^python3 prepare.py'|head -1)/io | head

# 38
cat logs/data.log; ls -lh data; tail -c 300 logs/v45.log; du -sh runs/*

# 39
while [ ! -s data/stats.json ] && pgrep -f '^python3 prepare.py v45 v55' >/dev/null; do sleep 2; done; test -s data/stats.json && CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/torchrun --standalone --nproc-per-node=2 train.py --data data --out runs/expanded --epochs 1 >logs/expanded.log 2>&1

# 40
cat logs/data.log; tail -c 700 logs/expanded.log; date -u; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv

# 41
tail -c 600 logs/expanded.log; python3 - <<'PY'
from common import read
from collections import Counter
for s in ('train','validation','test'):
 g=list(read('data/'+s+'.jsonl'))
 print(s, len(set(x["project"] for x in g)), Counter(x["origin"]["O0"][0].split('/runs/')[1].split('/')[0] for x in g),Counter(x['project'] for x in g).most_common(5))
 print('max chars',max(sum(map(len,x["src"])) for x in g), 'no mappings',sum(not any(y['loc'] for ab in x['views'].values() for y in ab) for x in g))
PY

# 42
tail -4 logs/expanded.log; nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw --format=csv; ls -lh data; date -u

# 43
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u evaluate.py --data data --out eval/base --batch 24 --max-new 384 >logs/base.log 2>&1

# 44
tail -3 logs/expanded.log; tail -c 600 logs/base.log; CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m unittest -v test_patchdec >logs/tests.log 2>&1

# 45
cat logs/tests.log; tail -2 logs/expanded.log; tail -c 650 logs/base.log; date -u; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv

# 46
tail -2 logs/expanded.log; tail -c 380 logs/base.log; head -c 500 eval/base/predictions.jsonl; ls -lh

# 47
tail -2 logs/expanded.log; tail -c 450 logs/base.log; date -u; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv

# 48
tail -c 760 logs/base.log; tail -2 logs/expanded.log; date -u; cat data/stats.json

# 49
while [ ! -s runs/expanded/best.json ] && pgrep -f '^[^ ]*python[^ ]* .*train.py --data data' >/dev/null; do sleep 3; done; test -s runs/expanded/best.json && CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u evaluate.py --data data --adapter runs/expanded --out eval/expanded --matrix --batch 48 --max-new 384 >logs/evaluate.log 2>&1

# 50
cat eval/base/metrics.json; tail -2 logs/expanded.log; .venv/bin/python analyze.py eval/base; .venv/bin/python - <<'PY'
from common import read
from analyze import applies
from evaluate import requests
from argparse import Namespace
from pathlib import Path
rows=list(requests(Namespace(asm=None, data=Path("data"),limit=0,matrix=True)))
print("cases",len(rows),"distinct",len(set(x["prompt"] for x in rows)),"reference applies",sum(applies(dict(x,text=x['gold'],valid=True)) for x in rows))
PY

# 51
tail -2 logs/expanded.log; date -u; ls -lh runs/expanded; head -5 ../patchdec_dataset_v14.py; cat runs/check/run.json; cat /home/jiang/share/model/deepseek-coder-1.3b-base/tokenizer_config.json | head -12

# 52
tail -3 logs/expanded.log; date -u; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv

# 53
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m unittest -v test_patchdec >logs/final-tests.log 2>&1

# 54
mkdir -p example; python3 - <<'PY'
from common import read
from pathlib import Path
g=min(read("data/test.jsonl"),key=lambda g:len(g["views"]["O0"][0]["asm"]))
print(g["project"],g["id"],g["src"])
for i,(name,opt) in enumerate([("before","O0"),("after","O3")]):
    Path("example/"+name+".asm").write_text(g["views"][opt][i]["asm"]+"\n")
PY
tail -3 logs/expanded.log; tail -10 logs/final-tests.log; date -u

# 55
while [ ! -s runs/expanded/best.json ] && pgrep -f '^[^ ]*python[^ ]* .*train.py --data data' >/dev/null; do sleep 3; done; test -s runs/expanded/best.json && CUDA_VISIBLE_DEVICES=1 .venv/bin/python evaluate.py --adapter runs/expanded --asm example/before.asm example/after.asm --out example/prediction >logs/infer.log 2>&1

# 56
tail -3 logs/expanded.log; cat logs/final-tests.log; date -u; cat runs/expanded/run.json; du -sh .

# 57
tail -3 logs/expanded.log; ls -lh runs/expanded; date -u

# 58
tail -4 logs/expanded.log; ls -lh runs/expanded; tail -c 400 logs/evaluate.log; tail -c 400 logs/infer.log; cat runs/expanded/best.json

# 59
cat example/prediction/shared.diff; tail -c 500 logs/evaluate.log; wc -l eval/expanded/predictions.jsonl; date -u

# 60
tail -c 400 logs/evaluate.log; wc -l eval/expanded/predictions.jsonl; date -u

# 61
.venv/bin/python analyze.py eval/expanded; python3 - <<'PY'
import json
m=json.load(open('eval/expanded/metrics.json'))
for k in ['same','cross','O0O0','O0O3','reverse','null','all_views_exact_edits']: print(k,m[k])
for i in range(4): print([round(m[f'O{i}O{j}']['signed_token_f1'],3) for j in range(4)])
PY

# 62
CUDA_VISIBLE_DEVICES=0 .venv/bin/python gate.py --adapter runs/expanded --data data --matrix --predictions eval/expanded >logs/gate.log 2>&1

# 63
cat logs/gate.log; python3 -m compileall -q common.py prepare.py train.py evaluate.py analyze.py gate.py test_patchdec.py; wc -l eval/expanded/*.jsonl; sha256sum runs/expanded/adapter_model.safetensors; cat data/stats.json

# 64
test -s README.md && grep -nE '^## ' README.md && test -s runs/expanded/adapter_model.safetensors && test -s eval/expanded/metrics.json && test -s eval/expanded/gate.json
```

</details>
