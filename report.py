"""Regenerate reports from atomically completed artifacts. No GPU use."""
from ranking import *
import time,csv,os,datetime,statistics
from collections import defaultdict

def write_doc(name,text):
    tmp=Path(name+'.tmp')
    tmp.write_text(text.strip()+'\n')
    tmp.replace(name)

def fmt(x):
    return '—' if x is None else f'{100*x:.2f}%'
def number(x):
    return '—' if x is None else f'{x:.3f}'
def stamp(t):
    return datetime.datetime.fromtimestamp(t,datetime.timezone.utc).strftime('%F %T UTC')
def matrix(m):
    rows=['| 前 / 后 | O0 | O1 | O2 | O3 |','|---|---:|---:|---:|---:|']
    for i in range(4):
        rows.append('| O%d | '%i+' | '.join(fmt(m.get(f'O{i}O{j}',{}).get('token_f1')) for j in range(4))+' |')
    return '\n'.join(rows)

def result_table(items):
    rows=['|实验|评估集|有效 / 总数|Token F1|行 F1|精确 / 正例|误报 / 对照|正确无变化|双侧 EM|',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,part,m in items:
        a=m['all']
        rows.append(f"|{name}|{part}|{a['valid']}/{a['n']}|{fmt(a['token_f1'])}|{fmt(a['line_f1'])}|{a['positive_em']}/{a['real']}|{a['false_positive']}/{a['null']}|{a['correct_null']}|{fmt(a['both_em'])}|")
    return '\n'.join(rows)
def train_table(entries):
    rows=['|实验|状态|任务|Rank，0 为全参|峰值 LR|步数|实际 token|监督 token|尾段损失|token/s|监督/s|峰值 GB|训练秒|',
          '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n,state,c,t in entries:
        rows.append(f"|{n}|{state}|{c['task']}|{c['rank']}|{c['lr']}|{t.get('step','—')}|{t.get('tokens','—')}|{t.get('supervised','—')}|{number(t.get('loss'))}|{int(t.get('tps',0))}|{int(t.get('supervised_tps',0))}|{number(t.get('peak_gb'))}|{int(t.get('seconds',0))}|")
    return '\n'.join(rows)
def examples(d,part):
    groups=get(Path('runs')/d/(part+'.examples.json'),{})
    out=[]
    for label,k in [('编辑精确匹配','exact'),('无变化正确','true_null'),('误报','false_positive'),('漏报','miss'),('部分或错误修改','partial'),('格式或长度失败','invalid')]:
        if not groups.get(k):continue
        e=groups[k][0]
        show=lambda x:('\n'.join(changed(x)) or '未检测到带前缀的修改行')[:900]
        out.append(f"### {label}\n\n{e['id']} · {e['opt']}\n\n参考编辑\n\n```diff\n{show(e['gold'])}\n```\n\n预测编辑（展示最多 900 字符）\n\n```diff\n{show(e['pred'])}\n```")
    return '\n\n'.join(out)
def run():
    events=list(read('experiments.jsonl')) if Path('experiments.jsonl').exists() else []
    last={r['name']:r for r in events}
    data_id=digest(Path('data/manifest.sha256').read_text())
    entries=[]
    scores=[]
    csvrows=[]
    windows=defaultdict(list)
    for ev in events:
        if ev['status']=='running':windows[ev['name']].append(ev)
    gpu=[]
    if Path('logs/gpu.csv').exists():
        for line in Path('logs/gpu.csv').read_text().splitlines():
            try:
                dt,dev,util,mem,power=line.split(',')
                gpu.append((datetime.datetime.strptime(dt,'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc).timestamp(),int(dev),int(util)))
            except ValueError:pass
    for d in sorted(Path('runs').iterdir(),key=lambda x:x.name):
        name=d.name
        c=get(d/'config.json',{})
        t=get(d/'train.json')
        e=last.get(name,{})
        state={'failed':'失败','deferred':'延期','complete':'已完成','trained':'已训练待评估','running':'执行中','oom-retry':'重试中'}.get(e.get('status'),'已完成' if t else '计划')
        if name=='V1':state='既有基线'
        if name=='V1matched':state='同预算评估完成' if (d/'test_cases.metrics.json').exists() else '等待同预算复核'
        if c and name!='V1matched':entries.append((name,state,c,t or get(d/'progress.json',{})))
        timings=[a for a in events if a['name']==name and a['status']=='trained']
        util=[]
        if timings and windows[name]:
            start=windows[name][0]
            util=[u for tm,device,u in gpu if start['time']<=tm<=timings[-1]['time'] and int(start['device'])==device]
        paths=sorted(d.glob('*.metrics.json'))
        for path in paths or [None]:
            split=path.name.split('.')[0] if path else ''
            metrics=get(path)['strict'] if path else {}
            if metrics:scores.append((name,split,metrics))
            r=dict(name=name,status=state,split=split,data_version=data_id if c.get('revision')==2 or name in ('V1','V1matched') else digest(Path('reports/rev1/manifest.sha256').read_text()),checkpoint=str(d/'model') if t or name=='V1matched' else '',
                   config=str(d/'config.json') if c else '',log=str(d/'train.log'),gpu_util_mean=statistics.mean(util) if util else None)
            tr=t or get(d/'progress.json',{})
            r.update(c)
            r.setdefault('revision',1)
            r.update({('actual_'+k):v for k,v in tr.items()})
            if tr.get('distribution'):
                r['observed_null']=sum(v for k,v in tr['distribution'].items() if k[0] in 'ab')/tr['examples']
            r.update(metrics.get('all',{}))
            if path:
                alpha=get(path)['alpha']['all']
                for k in ['token_f1','line_f1','patch_em','token_sim','both_em']:r['alpha_'+k]=alpha[k]
                timing=get(d/(split+'.timing.json'),{})
                r['generation_seconds']=timing.get('seconds')
                r['generation_limit']=timing.get('limit')
                r['original_model']=c.get('init') or c.get('base')
                pos=metrics.get('positive',{})
                r['positive_token_f1']=pos.get('token_f1')
                r['positive_line_f1']=pos.get('line_f1')
                r['high_token_f1']=metrics.get('high',{}).get('token_f1')
                r['cross_token_f1']=metrics.get('cross',{}).get('token_f1')
                if split=='mini':
                    r['conclusion']='检查训练记忆，非泛化结果'
                    r['next']='在未见项目评估'
                elif name in ('V1','V1matched') or c.get('revision')!=2:
                    r['conclusion']='基线或早期审计记录，不参与排名'
                    r['next']='对照相同指标与输入预算'
                else:
                    r['conclusion']=f"精确恢复 {pos.get('positive_em',0)}/{pos.get('real',0)}，无效 {r['n']-r['valid']}/{r['n']}"
                    r['next']='排查生成截断与上下文预算' if r['truncated']>.15*r['n'] else '核查跨级漏报与修改定位' if (r.get('fnr') or 0)>.25 else '检查额外编辑和匿名标识符'
            if path:r['path']=str(path)
            csvrows.append(r)
    if csvrows:
        with open('EXPERIMENT_SUMMARY.tmp','w') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in csvrows for k in r)))
            w.writeheader()
            w.writerows(csvrows)
        Path('EXPERIMENT_SUMMARY.tmp').replace('EXPERIMENT_SUMMARY.csv')
    leaderboard={k:ranked(k) for k in ('screen','dev_cases')}
    dump('leaderboard.json',leaderboard)
    frozen=get('reports/frozen_selection.json',[])
    chosen=frozen or leaderboard['dev_cases'] or leaderboard['screen']
    best=chosen[0] if chosen else {}
    selected=best.get('name','待定')
    done=get('reports/done.json')
    when=stamp(time.time())
    current='已按完整开发集冻结' if frozen else '暂列第一，尚未冻结'
    dump('best_model.json',dict(selection=current,primary=best,full=next((r for r in chosen if r['task']!='B3'),None)))
    best_section=f"截至 {when}，{selected} {current}。依据 {best.get('split','待定')}，路径为 `{best.get('checkpoint','待定')}`。"
    if best.get('task')=='B3':best_section+=' 该模型只恢复修改行，无法独立生成两侧完整 C。'
    full=next((r for r in chosen if r['task']!='B3'),None)
    if full:best_section+=f" 完整源码候选为 `{full['checkpoint']}`。"
    best_section+='\n\n仅依据开发集排名。分数为混合 token F1 × 0.30、行 F1 × 0.28、正例编辑 EM × 0.12、正确无变化率 × 0.12、正例报告变化率 × 0.10、格式有效率 × 0.08 之和。短程 screen 仅作初筛。模型完整配置和训练日志均在同名目录。'
    if done and Path('EVALUATION.md').exists():
        best_section+='\n\n[同预算评估](EVALUATION.md) · [推理命令](REPRODUCE.md) · [独立补丁分析](CONCLUSIONS.md)'
    write_doc('BEST_MODEL.md','# 当前候选\n\n'+best_section)
    screen={n:m for n,s,m in scores if s=='screen' and get(Path('runs')/n/'config.json',{}).get('revision')==2}
    contrasts=[]
    for ctrl,variants in [('clean_B2full',['clean_B1full','clean_B3full','clean_B5full','clean_B2r16','clean_B2r64','weight2','weight4','weight8','lr10','lr50','stage2']),
                          ('clean_B3full',['null0','null10','reverse','high']),('sameOnly',['null0']),('quota0',['quota10','quota20','quota30']),
                          ('scale_longCompactHigh',['domainCompact']),('matched_domainCompact',['focus_domainCompact']),
                          ('matched_domainFull',['focus_domainFull'])]:
        if ctrl not in screen:continue
        for v in variants:
            if v not in screen:continue
            b=screen[ctrl]['all']
            a=screen[v]['all']
            delta=lambda k:100*((a[k] or 0)-(b[k] or 0))
            contrasts.append(f"- {v} 相对 {ctrl} 的 token F1、行 F1、正确无变化率分别变化 {delta('token_f1'):+.2f}、{delta('line_f1'):+.2f}、{delta('no_change_acc'):+.2f} 个百分点。")
    ablation='\n'.join(contrasts) or '等待成对实验。'
    write_doc('ABLATION_REPORT.md','# 筛选对照\n\n'+ablation+'\n\n'+result_table([(n,'screen',m) for n,m in screen.items()])+
        '\n\n短程预算 180 万输入和目标总 token，末步可略超。训练目标长度不同，监督量、样本组成和步数并不相等。stage2 还用过 B1 预训练。跨模型比较不能归因于单一变量。各试验单种子，差异不代表显著性。')
    info=[]
    for name,part,m in scores:
        if name!=selected or part not in ('screen','dev_cases','legacy24','test_cases','matrix','original_test'):continue
        a=m['all']
        info.append(f"{part} 有 {a['truncated']} 条生成不完整，{a['false_negative']} 个正例未给出有效编辑，{a['false_positive']} 个对照误报。额外 {a['extra']} 行，漏掉 {a['missed']} 行。至少一侧 O0 和两侧高优化的 token F1 分别为 {fmt(m.get('has_O0',{}).get('token_f1'))}、{fmt(m.get('high',{}).get('token_f1'))}。")
    case=next((p for p in ['test_cases','legacy24','dev_cases','screen'] if Path('runs',selected,p+'.metrics.json').exists()),'screen')
    ex=examples(selected,case)
    err='\n\n'.join(info)+f'\n\n样例来自 {selected} 的 {case}。每类取首个，缺失类别不虚构样本。原始记录在各实验目录的 .pred.jsonl 文件。\n\n'+ex
    write_doc('ERROR_ANALYSIS.md','# 错误分析\n\n'+err)
    matrix_text=[]
    for name,s,m in scores:
        if s in ('legacy24','matrix'):
            matrix_text.append(f"### {name} · {s} 正向带符号 token F1\n\n"+matrix(m))
            if s=='legacy24' and name not in ('V1','V1matched'):
                from compare import compare
                data=get(Path('runs')/name/'legacy24.paired.json') or compare(name)
                table=['|指标|V1|V2|差值（百分点）|配对 95% 区间（百分点）|','|---|---:|---:|---:|---:|']
                for k,x in data.items():
                    lo,hi=x['interval']
                    table.append(f"|{k}|{fmt(x['v1'])}|{fmt(x['v2'])}|{100*x['delta']:+.2f}|[{100*lo:+.2f}, {100*hi:+.2f}]|")
                matrix_text.append('\n'.join(table)+'\n\n按 patch_id 对 24 个补丁有放回配对抽样 10000 次，同一补丁的全部视图一起抽取。区间只描述该小集合的波动，不能代表跨项目总体。两代预测用同一 V2 评分器重算，V1 的历史词元规则略有差别。')
    if not matrix_text:matrix_text=['尚无矩阵。']
    state=('完成，有延期项 '+str(done['unfinished']) if done and done['unfinished'] else '已完成' if done else '运行中，见调度日志')
    issues=[x['name']+' '+x['status'] for x in events if x['status'] in ('failed','deferred','oom-retry')]
    pending=[n for n,state0,c,t in entries if state0 in ('计划','执行中','已训练待评估','重试中')]
    progress=f"{when} · {state}\n\n执行中或待运行 {pending}。失败、延期或重试事件 {issues}。调度计划见 experiment_queue.yaml 和 manage.py，已落盘结果见 EXPERIMENT_SUMMARY.csv。"
    if done and not pending and not issues and not done['unfinished']:
        progress=f"{when} · 已完成。调度队列已清空，无在运行、失败或延期的队列任务。配置和结果见 EXPERIMENT_SUMMARY.csv。"
    write_doc('progress.md','# 运行进度\n\n'+progress+'\n\n'+train_table(entries))
    def subsection(path):
        return '\n'.join(('#'+x if x.startswith('#') else x) for x in Path(path).read_text().splitlines())
    body=['# PatchDec V2 实验报告',progress,'## 选择依据',best_section,'## 审计与数据',
          subsection('V1_AUDIT.md'),subsection('DATASET_REPORT.md'),
          '## 方法和吞吐',Path('METHODS.md').read_text(),train_table(entries),
          '## 生成结果',result_table(scores),'## 开发集对照',ablation,
          '## 跨优化矩阵',*matrix_text,'## 样例与分析',err,
          '## 后续方向','优先看完整开发集上的高优化行召回、无变化正确率和截断率。若行 EM 仍低，先核查不可观测类型、常量和标识符，独立评估定位与内容，再考虑表示损失。未执行的可选分支不视为无效实验。未做动态等价验证。',Path('REPRODUCE.md').read_text()]
    if Path('CONCLUSIONS.md').exists():body.insert(2,Path('CONCLUSIONS.md').read_text())
    if Path('EVALUATION.md').exists():body.insert(5,Path('EVALUATION.md').read_text())
    write_doc('OVERNIGHT_REPORT.md','\n\n'.join(body))

if __name__=='__main__':run()
