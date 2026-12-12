"""Write the paired outcome from observed logs, after both models finish."""
from pathlib import Path
import json,re
p=Path(__file__).resolve().parent
s=json.loads((p/'summary.json').read_text())
cfg=json.loads((p/'selected-config.json').read_text())
label={'positive':'预设条件下支持低频事实曝光代价','negative':'预设条件下不支持低频事实曝光代价','inconclusive':'低频召回证据不足','acceptance_conditions_failed':'验收条件未全部满足，不能判定目标现象'}[s['verdict']]
ratios=', '.join(f'{v:+.2%}' for v in s['relative_nll_gaps'])
bins=[1,2,4,8,16,32,64,128,256]
head=s['bf16'];nv=s['nvfp4']
def cal(m):
    a=m['all'];b=m['low']
    return f"全体 {a['gains']}/{a['n']} 错转对、{a['flips']}/{a['n']} 双向翻转，低曝光为 {b['gains']}/{b['n']}、{b['flips']}/{b['n']}"
def crosses(m):return '未唯一跨过 50%' if m['exposure50'] is None else f"{m['exposure50']:.2f} 次"
rows=['| 曝光次数 | '+' | '.join(map(str,bins))+' |','|---|'+'---:|'*9]
for m,k in [(head,'BF16'),(nv,'模拟 NVFP4')]:rows.append('| '+k+' 延迟答对人数 | '+' | '.join(map(str,m['hit_counts']))+' |')
log=(p/'controller.log').read_text()
bal=re.findall(r'Current balance: ([\d.]+)',log)
cost=(f'实例释放后余额 {float(bal[-1]):.2f} CU，由本次起始余额 358.30 CU 折算支出 {358.30-float(bal[-1]):.2f} CU。' if bal else '账单余额需另行核对。')
doc=f"""# 40M 架构图 1 实测结果

**判定：{label}。** 两个分支各完成 {cfg['steps']:,} 步、{cfg['steps']*32768:,} 个目标词元。{cost}

三个预定检查点的自然验证损失相对差（NVFP4 减 BF16）为 {ratios}。末点 BF16 为 {head['gate_nll'][-1]:.4f}，模拟 NVFP4 为 {nv['gate_nll'][-1]:.4f} nat/token。校准事实停曝后经过 524,288 个训练目标词元：BF16 {cal(head)}；NVFP4 {cal(nv)}。同一评估间隔用于主评测。

{chr(10).join(rows)}

各档分母为 128。1 至 8 次曝光档的等权平均召回差（BF16 减 NVFP4）为 {s['low_diff']*100:+.2f} 个百分点，按人物配对重抽得到的 95% 区间为 [{s['low_ci'][0]*100:+.2f}, {s['low_ci'][1]*100:+.2f}] 个百分点。达到 50% 召回的插值曝光数为 BF16 {crosses(head)}、NVFP4 {crosses(nv)}。这是一组同种子、有独立校准事实的模型比较。事实抽样区间只针对该种子及生成器。

![图 1 · 延迟召回与 FineWeb-Edu 验证损失](figure1.png)

[实际统计](summary.json) · [运行前协议](protocol.md) · [分段原始记录](output/)。
"""
(p/'result.md').write_text(doc)
readme=p/'README.md';original=readme.read_text()
if '[完整配对结果](result.md)' not in original:
    pos=original.index('\n\n')+2
    readme.write_text(original[:pos]+f'**已完成，两组各 {cfg["steps"]:,} 步。{label}。** [完整配对结果](result.md)\n\n'+original[pos:])
