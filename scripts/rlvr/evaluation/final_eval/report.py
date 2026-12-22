"""Offline paired statistics, without loading model weights onto a GPU."""
from collections import Counter
from itertools import combinations
from math import comb
from statistics import mean
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from scripts.rlvr.evaluation.final_eval.official import inputs, b
from scripts.rlvr.evaluation.final_eval.final import OUT, MODELS, TEST, sha, read, q, c, lock_protocol

EQ='equation_transformation'
TYPES=dict(bit_manipulation='位操作',equation_transformation='方程变换',numeral_system='数字系统',
           physics_gravity='重力物理',text_cipher='文本解密',unit_conversion='单位换算',other='非方程合计')


def compare(a,z):
    counts=Counter(x+y for x,y in zip(a,z,strict=True))
    matrix={x+y:counts[x+y] for x in 'CTW' for y in 'CTW'}
    gain=counts['TC']+counts['WC']
    loss=counts['CT']+counts['CW']
    n=gain+loss
    p=min(1.,2*sum(comb(n,k) for k in range(min(gain,loss)+1))/2**n)
    assert gain-loss==z.count('C')-a.count('C')
    return dict(matrix=matrix,gain=gain,loss=loss,p=p)


def collect(ds,name,rows):
    path=OUT/ds/name
    hist=ds=='mixed' and name=='S0'
    if ds=='continuation':
        meta=read(path/'queue.json')['meta']
        assert meta['pool_sha']==sha(TEST) and meta['policy']==q.identity(*MODELS[name])
        assert meta['engine']==read(OUT/'protocol.json')['test_engine'] and meta['temperature']==0 and meta['group']==1
        results=[q.checked(path,row,0,meta) for row in rows]
        valid=sum(x['status']=='VALID' and x['ids'][-1]==106 and not x['truncated'] for x in results)
        profile=read(path/'profile.json')
        preempt=sum(card['preempted_seqs'] for card in profile['cards'])
        counts=Counter(x['gpu'] for x in results)
    else:
        audit=read(path/'audit.json')
        assert sha(path/'predictions.jsonl')==audit['prediction_sha']
        results=b.previous.read_jsonl(path/'predictions.jsonl')
        counts=audit['counts']
        preempt=sum(x['vllm_preemptions'] for x in results)
    labels=[]
    lengths=[]
    for row,x in zip(rows,results,strict=True):
        key=x['key'] if ds=='continuation' else x
        assert all(row[k]==key[k] for k in ('sample_id','input_sha256'))
        if ds=='continuation':
            ok,cut,length=x['reward'],x['truncated'],x['length']
        else:
            ok,cut,length=x['notebook_correct'],x['hit_token_limit'],x['generated_tokens']
        labels.append('C' if ok else 'T' if cut else 'W')
        lengths.append(length)
    n=len(rows)
    correct=labels.count('C')
    trunc=labels.count('T')
    metrics=dict(correct=correct,n=n,accuracy=correct/n,truncated_fail=trunc,other_wrong=labels.count('W'),
                 correct_mean_length=mean(l for l,y in zip(lengths,labels) if y=='C'),
                 wrong_mean_length=mean(l for l,y in zip(lengths,labels) if y!='C'))
    if ds=='continuation':
        metrics['format']=valid/max(1,n-trunc)
        summary=read(path/'summary.json')
        assert (summary['hits'],summary['truncated'],summary['generated'])==(correct,trunc,sum(lengths))
        assert summary['non_truncated_format_valid_rate']==metrics['format']
    else:
        assert audit['hits']==correct
    if hist:
        wall=read(path/'evaluation_results.json')['evaluation_wall_seconds_this_process']
        peak=None
    else:
        wall=sum(t['end']-t['start'] for t in map(read,path.glob('wall-*.json')))
        peak={}
        telemetry = path / "logs/gpu.jsonl"
        if not telemetry.exists():
            telemetry = path / "gpu.jsonl"
        with telemetry.open() as stream:
            for line in stream:
                if line.endswith('\n'):
                    _,i,used,_=json.loads(line)
                    peak[i]=max(used,peak.get(i,0))
    metrics['performance']=dict(counts=dict(counts),wall_seconds=wall,tokens=sum(lengths),
                                tokens_per_sec=sum(lengths)/wall,peak_mib=peak,preemptions=preempt)
    return labels,metrics


def report():
    lock_protocol()
    assert compare('CC','CC')['p']==1 and compare('C'*6,'T'*6)['p']==.03125
    audit=read(OUT/'continuation/audit.json')
    assert sha(TEST)==audit['sha256']
    protocol=read(OUT/'protocol.json')
    s0=read(OUT/'mixed/S0/audit.json')
    data={}
    lines=['# Gemma 4 12B-IT 最终开封对照','',
        '仅评估预先锁定的 S0 和 Exp4 020。continuation 使用 dev_256 的严格 Final 规则，mixed 使用冻结全文评测。两套数据分别比较。','']
    for ds,rows,title in [('continuation',read(TEST),'continuation 封存测试集'),('mixed',inputs(),'mixed 正式验证集')]:
        n=len(rows)
        labels={}
        metrics={}
        for name in MODELS:
            labels[name],metrics[name]=collect(ds,name,rows)
        pairs={a+' → '+z:compare(labels[a],labels[z]) for a,z in combinations(MODELS,2)}
        data[ds]=dict(metrics=metrics,pairs=pairs)
        lines.extend([f'## {title} · {n} 题','',
            '| 模型 | 正确 | 正确率 | 相对 S0（题 / 百分点） | 截断失败 | 未截断错 |'+(' 未截断格式合规率 | 正确平均 token | 错误平均 token |' if ds=='continuation' else ''),
            '|---|---:|---:|---:|---:|---:|'+('---:|---:|---:|' if ds=='continuation' else '')])
        for name,m in metrics.items():
            delta=m['correct']-metrics['S0']['correct']
            m.update(delta_count=delta,delta_pp=delta*100/n)
            extra=f" {m['format']:.2%} | {m['correct_mean_length']:.1f} | {m['wrong_mean_length']:.1f} |" if ds=='continuation' else ''
            lines.append(f"| {name} | {m['correct']}/{n} | {m['accuracy']:.2%} | {delta:+d} / {delta*100/n:+.2f} | {m['truncated_fail']} | {m['other_wrong']} |"+extra)
        if ds=='mixed':
            lines+=['','### 分题型与非方程合计','','单元格为正确数、正确率和相对 S0 的百分点变化。','',
                    '| 题型 | 题数 | S0 | Exp4 020 |','|---|---:|---:|---:|']
            data[ds]['categories']={}
            for category,cn in TYPES.items():
                idx=[i for i,r in enumerate(rows) if (r['problem_type']!=EQ if category=='other' else r['problem_type']==category)]
                total=len(idx)
                hits=[sum(labels[k][i]=='C' for i in idx) for k in MODELS]
                data[ds]['categories'][category]=dict(n=total,correct=dict(zip(MODELS,hits)))
                lines.append(f'| {cn} | {total} | '+' | '.join(f'{h} · {h/total:.2%}（{(h-hits[0])*100/total:+.2f}）' for h in hits)+' |')
        lines+=['','### 同题变化','','每列第一个字母为来源，第二个为去向。C 为正确，T 为截断失败，W 为未截断错误。','',
                '| 对照 | CC | CT | CW | TC | TT | TW | WC | WT | WW | 转对 | 转错 |','|---|'+'---:|'*11]
        for key,p in pairs.items():
            cells=list(p['matrix'].values())
            assert sum(cells)==n
            lines.append('| '+key+' | '+' | '.join(map(str,cells+[p['gain'],p['loss']]))+' |')
        if ds=='continuation':
            lines+=['','精确双侧 McNemar 检验将 T 和 W 合并为错误，仅使用正确性不一致的题对，按二项分布计算双侧概率，未校正多重比较。','']
            for key,p in pairs.items():
                if key.endswith('Exp4_020'):
                    lines.append(f"- {key} 的 p = {p['p']:.8g}，转对 {p['gain']} 题，转错 {p['loss']} 题。")
        lines+=['']
        with (OUT/ds/'paired.jsonl').open('w') as f:
            for i,r in enumerate(rows):
                f.write(json.dumps(dict(sample_id=r['sample_id'],input_sha256=r['input_sha256'],problem_type=r.get('problem_type',EQ),
                                        **{k:v[i] for k,v in labels.items()}),ensure_ascii=False)+'\n')
    lines+=['## 可复现与审计','',
        '每组均按冻结样本的 ID 和输入 token SHA-256 逐题核验，三方完整配对。continuation 必须正常结束、协议 VALID 且 Final 去除外侧空白后严格等于标准 boxed 答案。长度触顶或末 token 非 106 计截断。mixed 以冻结全文评测判对优先，仅未判对且 hit_token_limit 才计 T。','',
        f"- continuation 上游池 `{protocol['source']}` 的 test 分区，池 SHA-256 为 `{protocol['source_sha']}`。",
        f"- continuation 冻结副本 `{TEST}` 的 SHA-256 为 `{sha(TEST)}`。",
        f"- mixed 原始数据 `{s0['raw']}` 的 SHA-256 为 `{s0['raw_sha']}`。",
        f"- mixed 冻结输入 `{protocol['validation']}` 的 SHA-256 为 `{protocol['validation_sha']}`。",
        f"- 生成配置 SHA-256 为 `{protocol['config']}`，评测脚本 SHA-256 为 `{s0['notebook']}`。",'',
        '| continuation 对照池 | 题数 | ID 重叠 | 输入哈希重叠 | 结构重叠 |','|---|---:|---:|---:|---:|']
    for k,v in audit['overlap'].items():
        lines.append(f"| {k} | {audit['counts'][k]} | {v['sample_id']} | {v['input_sha256']} | {v['structure']} |")
    lines+=['','continuation 排重以 v3 实际划分为准。封存集来自同一个 continuation 原始候选池。','',
            f"模型 revision 为 `{protocol['revision']}`。vLLM {protocol['vllm']}，NF4、BF16、KV auto、T=0、每题 1 条、上下文 8704、单卡并发上限 48。continuation 采用开发集 compact CUDA Graph 与 balance_eval。mixed 采用原共享脚本 Eager，新增任务四卡交错分片并共享逐题锁。",'']
    for name,m in protocol['models'].items():
        lines.append(f"- {name} 使用 `{m['path']}`，权重 SHA-256 为 `{m['weights']}`。")
    lines+=['','### 实际资源与端到端吞吐','','| 数据 | 模型 | GPU | 预算 | 生成 token | 耗时秒 | tok/s | 抢占 | 分卡峰值 MiB |','|---|---|---|---:|---:|---:|---:|---:|---|']
    for ds,group in data.items():
        for name,m in group['metrics'].items():
            p=m['performance']
            gpu='历史 3、4' if not p['peak_mib'] else '、'.join(map(str,sorted(p['peak_mib'])))
            peak=' / '.join((str(p['peak_mib'][i]) for i in sorted(p['peak_mib']))) if p['peak_mib'] else '未记录'
            lines.append(f"| {ds} | {name} | {gpu} | {0.95 if ds=='continuation' else 0.90:.2f} | {p['tokens']} | {p['wall_seconds']:.1f} | {p['tokens_per_sec']:.1f} | {p['preemptions']} | {peak} |")
    lines+=['','本次新推理使用四张 RTX 4090，吞吐按输出 token 除以任务墙钟时间计算，含引擎初始化和退出，不含事后复核。峰值为约 0.5 秒采样的整卡已用显存。',
        f"mixed S0 复用 `{s0['source']}`。GPU3、4 分别完成 1297、127 题，非全程双卡。历史耗时取原报告，已复核两份启动日志、全部 token 解码、原始分片与合并结果，并用冻结评测重新判分。未重复推理。",'',
        '### 文件索引','',f'根目录为 `{OUT}`。','',
        '- `protocol.json`、`continuation/audit.json`、`mixed/<模型>/audit.json` 保存模型与数据核验信息。',
        '- `continuation/<模型>/<order>-0.json` 保存生成 token、Final 和判分，`mixed/<模型>/predictions.jsonl` 保存原始预测。',
        '- `continuation/paired.jsonl` 和 `mixed/paired.jsonl` 保存逐题配对结果，`results.json` 保存汇总与完整精度统计。',
        '- `final.py`、`official.py` 和 `report.py` 分别负责 continuation、mixed 和离线统计。']
    c.write(OUT/'results.json',data)
    tmp=OUT/'report.md.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(OUT/'report.md')
    print(OUT/'report.md')


if __name__=='__main__':
    report()
