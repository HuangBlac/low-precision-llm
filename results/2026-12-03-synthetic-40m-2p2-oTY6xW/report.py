import json
from pathlib import Path
p=Path(__file__).resolve().parent;s=json.loads((p/'summary.json').read_text());meta=json.loads((p/'data.json').read_text())
v={'positive':'达到既定门槛，支持本次合成设置下的曝光代价。','negative':'达到既定门槛，低频差异等效或反向。','acceptance_conditions_failed':'至少一项验收门槛未过，不能按协议判定目标现象。','inconclusive':'验收门槛通过，主曲线证据不足。'}[s['verdict']]
def mul(x):
 return '无共同唯一交点' if x is None else f'{x:.3f} 倍'
def cal(m):
 return '，'.join(f'{tag}错转对 {m["cal"][k]["gain_share"]:.2%}、双向翻转 {m["cal"][k]["flip_share"]:.2%}' for k,tag in [('all','全体'),('low','低曝光')])
b,n=s['bf16'],s['nvfp4']
docs=['# 40M 合成传记：同分布验证与微批对照','',f'**结果：{v}** 单种子 {s["seed"]}，各组 {s["train_tokens"]:,} 个目标词元、{s["steps"]:,} 步，模型 {b["parameters"]:,} 个参数。','',
'## 图 1','',
f'在同一 BF16 前向评估下，低频四档的召回差（BF16 减 NVFP4）为 {s["low_diff"]*100:+.2f} 个百分点，按人物聚类重抽的 95% 区间为 [{s["low_ci"][0]*100:+.2f}, {s["low_ci"][1]*100:+.2f}]。共同覆盖的 20%–80% 召回水平的几何平均曝光倍数为 {mul(s["readout_bf16"]["token_matched"]["geomean"])}，50% 水平为 {mul(s["readout_bf16"]["token_matched"]["by_level"].get("50"))}。使用 NVFP4 自身前向读出时的等词元多水平倍数为 {mul(s["readout_nvfp4"]["token_matched"]["geomean"])}。','',
'| 曝光次数 | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |','|---|'+'---:|'*9]
for m,k in [(b,'BF16'),(n,'模拟 NVFP4')]:docs.append('| '+k+' 召回率 | '+' | '.join(f'{z:.2%}' for z in m['recall'])+' |')
docs+=['',f'末三个检查点的同分布验证损失相对差为 '+ '、'.join(f'{g:+.2%}' for g in s['relative_gaps'])+f'。末点 NLL 分别为 {b["nll"][-1]:.5f} 和 {n["nll"][-1]:.5f}。校准 BF16：{cal(b)}。NVFP4：{cal(n)}。同一模型内跟踪最后曝光后 16 步，校准各档人数为 {meta["cal_people_per_bin"]}。','',
'![终点评测与同分布验证曲线](figure1.png)','','## 微批、显存与缓存','',
'单张 L4，同时保持每步 32,768 个有效批位置。步时取 3 次预热后 7 次的中位数。显存是 PyTorch 活跃张量峰值。梯度相对差与相同精度下 8 微批、无缓存的首步比较。','',
'| 配方 | 微批数 | 缓存前向权重 | 秒/步 | 峰值 GiB | 梯度相对差 |','|---|---:|---|---:|---:|---:|']
for z in sorted(s['benchmark'],key=lambda a:(a['mode'],-a['microbatches'],a['cache_forward_weight'])):
 cells=[z['mode'],str(z['microbatches']),'是' if z['cache_forward_weight'] else '否']
 cells+=([f"{z['median']:.4f}",f"{z['peak_GiB']:.2f}",f"{z['grad_rel']:.4g}"] if z['ok'] else ['OOM',f"{z['peak_GiB']:.2f}",'—'])
 docs.append('| '+' | '.join(cells)+' |')
docs+=['',f'正式使用 {s["selection"]["microbatches"]} 个微批，前向权重缓存={s["selection"]["forward_cache"]}。改变微批会改变每张量尺度与反向舍入/旋转的随机抽样范围，速度与质量需配对看待。','',
'数据审计：2,000 条新验证传记均由训练生成器产生，覆盖全部 30 种句式；主探针使用各属性第一种训练句式。人物名、属性值库及部分模板为重建，末批用掩码排除补齐位置。本轮测量合成传记学习，不能替代自然文本的 40M 长程验证。','',
'[预设](protocol.md) · [生成与内容审计](data-audit.json) · [完整汇总与读出对照](summary.json) · [原始记录](output/)']
i=docs.index('## 微批、显存与缓存')
j=next(t for t in range(i,len(docs)) if docs[t].startswith('数据审计：'))
docs=docs[:i]+['两组使用 8 微批、无前向权重缓存。等形状性能对照见[较短预算的实测](../2026-12-03-synthetic-40m-HCNXih/README.md)。','']+docs[j:]
(p/'README.md').write_text('\n'.join(docs)+'\n')
