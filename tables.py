"""Write final test tables from immutable offline statistics."""
from ranking import get
from pathlib import Path
from report import fmt
names={'V1matched':'V1 同上限','matched_domainCompact':'V2 修改行','focus_domainFull':'V2 双侧'}
def main():
    tables=['## 同预算复核','每一行使用相同评估输入、BF16 贪心、最多 1024 个新 token。不同实验的模型、训练数据与输出格式存在差别，不能将结果归因于单一因素。单一项目 libwebp 占原始同级 832/915，混合测试 642/712，扩展矩阵 2289/2449。不同集合有重叠，不能相加。下表所有 F1 都按真实正例计算，混合测试中的对照另报。']
    for part,title in [('original_test','V14 全部原始同级'),('test_cases','混合测试的真实修改'),('legacy24','V1 的 24 个补丁'),('matrix','完整优化组合扩展评估')]:
        p=get(f'reports/paired_{part}.json')
        if not p:continue
        tables.extend([f'### {title}',f"以 {p['positive']['clusters']} 个独立补丁为单位，重采样 10000 次。不可解析和超长均留在分母。"])
        lines=['|模型|可解析 / 总数|超窗|Token P|Token R|Token F1|行 F1|匿名行 F1|精确编辑|漏报|多报行|漏掉行|',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for n,title in names.items():
            d=p['positive'][n]
            a=get(f'runs/{n}/{part}.metrics.json')['alpha']['positive']
            lines.append(f"|{title}|{d['valid']}/{d['n']}|{d['too_long']}|{fmt(d['token_p'])}|{fmt(d['token_r'])}|{fmt(d['token_f1'])}|{fmt(d['line_f1'])}|{fmt(a['line_f1'])}|{d['positive_em']}|{d['false_negative']}|{d['extra']}|{d['missed']}|")
        tables.append('\n'.join(lines))
        if 'null' in p:
            lines=['|模型|无变化对照|误报|正确|无效|误报率|平均虚报行数|','|---|---:|---:|---:|---:|---:|---:|']
            for n,title in names.items():
                d=p['null'][n]
                lines.append(f"|{title}|{d['n']}|{d['false_positive']}|{d['correct_null']}|{d['invalid_null']}|{fmt(d['fpr'])}|{d['false_lines']:.2f}|")
            tables.append('\n'.join(lines))
        lines=['|子集|模型|Token F1|行 F1|精确编辑 / 总数|相较 V1 的 Token F1 差值 95% 区间，百分点|',
               '|---|---|---:|---:|---:|---:|']
        for k,lab in [('positive','正例'),('cross','跨级'),('high','两侧高优化'),('hard','困难'),('valid_all','三者均有效')]:
            if k not in p:continue
            for n,title in names.items():
                d=p[k][n]
                ci=d.get('token_f1_delta_ci95')
                iv=f'[{ci[0]*100:+.2f}, {ci[1]*100:+.2f}]' if ci else '—'
                lines.append(f"|{lab}|{title}|{fmt(d['token_f1'])}|{fmt(d['line_f1'])}|{d['positive_em']}/{d['n']}|{iv}|")
        tables.append('\n'.join(lines))
        tables.append('三者均有效仅用于诊断格式和截断的影响，该子集按预测结果筛选，不能作为主结论。匿名行分数按首次出现顺序规范化整张符号表，故某一局部行的原有字面匹配也可能消失。')
        if part!='matrix':
            lines=['|模型|前源码|后源码|词元相似|CodeBLEU|AST 子树|共享上下文|位置正确率|双侧精确|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
            for n in ['V1matched','focus_domainFull']:
                d=p['positive'][n]
                lines.append('|'+names[n]+'|'+'|'.join(fmt(d[k]) for k in ('before','after','token_sim','codebleu','ast','context','position','both_em'))+'|')
            tables.append('\n'.join(lines))
        tables.append(f'详细区间见 [配对统计](reports/paired_{part}.json)。')
    Path('EVALUATION.md').write_text('\n\n'.join(tables)+'\n')
if __name__=='__main__':main()
