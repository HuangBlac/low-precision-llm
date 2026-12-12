# Step 5 实验初读

指标文件 `results/2026-12-11-dec18-two-pilots/summary.json`

注：`delta_pp`、`ci95_pp`单位均为**百分点**，非百分比。

- **A**：`counts`下`correct/original/paraphrase`=20/24、19/24、20/24。`comparisons.original`（correct−original）点估计净+1、+4.17，95%CI[0,12.5]；`comparisons.paraphrase`净0、0.00，CI[0,0]。验收需两比较各净≥2且无单种子净损失；`net_by_seed`为1/0、0/0，无损失但净增不足。`generation.original.truncated=1`。
- **B**：`counts`下`bf16_residual/w3/w3_writeback`均39/48正确、9/48错误。`comparisons.w3`、`w3_writeback`（BF16−对照）点估计均净0、0.00，95%CI[-8.33,8.33]；`transitions`均C→E3、E→C3，`net_by_seed`均0/0。验收需各净≥3且两种子无净增；无净增但净减不足。
- `scoring_sensitivity`：`initial_blinded`净6、+12.50，CI[4.17,20.83]；`additional_blinded_read`净3、+6.25，CI[-4.17,16.67]；`three_boundary_cases_at_initial_labels`净3、+6.25，CI[-2.08,14.58]。后两CI含0，评分口径可改变门槛判断。
- `resampling`为题内种子平均后配对百分位bootstrap 20,000次。无独立`verdict`字段；原样保留`A.passed=false`、`B.passed=false`。待核实：实际后端、输出覆盖、冻结文件/原始哈希、自回写logits一致性、原评分争议单列均无字段，口径未知；A截断影响亦待核实。

初读归档 `outputs/step-reviews/results/2026-12-11-dec18-two-pilots/summary.json/c5b2930493f858b96aabeb9fefbf1e581cca8d1b8c2bfb0a778fee7bc44ab235.md`
