# PF-G1 选档与重编码消融

**结论**　五家报完量化档位后，第五家没有通过验收。其余四家有时可以改用更精细的量化档位。用同一批更新比较，复核使加权聚合的平均绝对误差降低 12.51%。代价是 4,410 个受影响轮次中有 504 轮需要四家重新提交。分类准确率和 Macro-F1 没有呈现一致的提升。

[运行代码](../../../experiments/pf_ablation.py) · [复核代码](../../../fedfe/analysis/pf_ablation.py) · [协议与假设](../README.md) · [旧实验](../../../docs/REVIEW.md)

![同输入聚合误差和需要重试的轮次占比](ablation.svg)

图中每组覆盖 30 个划分，每个划分包含 49 个受影响轮次。左图数值越小，量化后的加权平均值越接近浮点结果。右图统计复核组需要重新提交的比例。[绘图脚本](plot.py)读取明文汇总表，可用 `python research/pf_g1/ablation/plot.py pf-figure.svg` 重画。

## 先看哪张表

| 问题 | 记录 | 读法 |
|---|---|---|
| 复核本身改变了什么 | [50 轮汇总](plain/summary.csv) | 先看 matched_mae，再看 retries 和 extra_submissions |
| 分类效果有变化吗 | [配对差值](plain/paired.csv) | review-initial 的差值等于复核组减去动态选档组。准确率和 Macro-F1 的单位是百分点 |
| 结果是否集中在少数划分 | [每个种子的结果](plain/per_seed.csv) | 相同 dataset 和 seed 才能配对 |
| 加密开销多大 | [第 2 轮汇总](encrypted/summary.csv)与[逐次记录](encrypted/attempts.csv) | 每次重试的两次尝试都计费。payload_B 只累计三类载荷 |
| 连续加密能否保持一致 | [常规轨迹](long/summary.csv) · [反复重试](breast104/summary.csv) · [间歇重试](pneumonia105/summary.csv) | 比较同一划分、同一策略的逐轮加权整数和与最终验证指标 |

## 三组怎样比较

基于[原版 PF-G1](https://github.com/rx-clear/fedfe/tree/443422237ef353151f1e95bf6ad3e1db2200dd15/research/pf_g1)的串行路径。每项任务模拟五家机构，按 Dirichlet(0.5) 划分，种子 101 至 130。第 1 轮统一让五家明文预热。三组从完全相同的共享分类头和私有状态出发，之后各自训练。共享更新为 16 维，以训练样本数为权重。第 2 至 50 轮让第五家首次验收失败，只更新前四家的私有状态。使用这四家分到的官方验证样本合并计算准确率和 Macro-F1。没有使用测试集或方向验证。

| 策略 | 怎么选尺度 | 第五家未通过验收后 |
|---|---|---|
| fixed128 | 预热后固定 128 | 按 128 聚合 |
| initial | 五家都能用的最大尺度 | 保留初选尺度 |
| review | 与 initial 使用同一选档规则 | 仅当四家可共同提高尺度时，从缓存的浮点更新重新编码并提交一次 |

四档为 512、256、128、64，整数范围为 [−31, 31]，中点舍入到偶数。128 依据旧实验的四家回放结果事后选取，属于探索性基线。新训练中三组都要求五家在注入故障前可编码。无法满足时终止该轨迹，标记 infeasible，不裁剪、不偷偷换档，也不把未完成的训练计入最终指标。本次三组均全部完成。发生协议错误或聚合不一致时程序直接报错，缺少 FINISHED.txt 的目录不能用于本地复核。

明文模拟把第五家提交的第一个整数设为 32。加密实验使用已有 PF-G1 失败用例令第五家的证明无效。两者控制相同的验收结果，故障类型不同。复核需要重试时，第一次尝试不发恢复响应，第二次只由合格四家使用新会话重新提交，无需再次训练。实验假设预报如实、各方看到一致的名单，不检验训练诚实性或范围内投毒。

## 50 轮明文结果

**同输入比较**　取复核组每一轮实际缓存的前四家更新，对三种尺度分别量化。初选尺度仍来自当轮五家的预报。先计算每个坐标的加权量化平均值与浮点加权平均值之差，再取绝对值，依次对坐标、轮次、种子取平均。表内误差乘以 1,000 方便阅读，CSV 保留原始单位。

| 数据集 | 固定 128 | 动态选档 | 动态加复核 | 相对动态的降幅 | 重试轮次 |
|---|---:|---:|---:|---:|---:|
| BreastMNIST | 1.02768 | 0.31875 | 0.28291 | 11.25% | 201 / 1,470 |
| PneumoniaMNIST | 1.12467 | 0.59219 | 0.47726 | 19.41% | 303 / 1,470 |
| VesselMNIST3D | 1.08455 | 0.29467 | 0.29467 | 0.00% | 0 / 1,470 |
| 等权平均或合计 | 1.07897 | 0.40187 | 0.35161 | 12.51% | 504 / 4,410 |

12.51% 由汇总后的两个均值计算。逐轮样本来自复核组，属于条件回放。trajectory_mae 另按每组自己的训练轨迹计算。动态组独立训练时有 515 轮未达到四家可用的最大尺度，复核组发生 504 次重试。两组后续模型状态会分化，这两个计数无需相等。

**独立训练结果**　每格为 30 个划分的平均准确率和 Macro-F1，单位为 %。最后一列给出复核相对动态组的准确率配对差值和 95% 区间，单位为百分点。

| 数据集 | 固定 128 | 动态选档 | 动态加复核 | 准确率差值 [95% CI] |
|---|---:|---:|---:|---:|
| BreastMNIST | 84.50 / 79.63 | 84.80 / 80.08 | 84.86 / 80.03 | +0.06 [−0.06, +0.18] |
| PneumoniaMNIST | 86.48 / 78.43 | 87.67 / 79.50 | 87.05 / 80.03 | −0.63 [−2.05, +0.80] |
| VesselMNIST3D | 90.59 / 72.53 | 90.50 / 72.31 | 90.50 / 72.31 | 0.00 [0.00, 0.00] |

每个区间基于同一数据集内的配对种子差值，使用双侧 t 区间，未校正多重比较。它描述固定公开数据上的划分波动。BreastMNIST 仅 5 个种子、PneumoniaMNIST 仅 11 个种子的回放平均误差有所下降，其余划分持平。VesselMNIST3D 没有触发重编码。不能据此宣称每个任务都获益、分类性能等价或已经适用于真实医院。

## 加密核对与代价

所有加密实验的第 1 轮均为共同明文预热。每次输出核对 16 个整数坐标、合格方、样本总权重与密钥验证状态。已执行的加密轮次逐条与明文记录比对。各批次含重叠的划分与轮次，分开报告。

| 实验 | 加密范围 | 成功聚合 | 额外尝试 |
|---|---|---:|---:|
| [全部 90 个划分](encrypted/rounds.csv) | 每组三个任务各 30 个种子的第 2 轮 | 270 | 5 |
| [种子 101](long/rounds.csv) | 三个任务、三组各连续 49 轮 | 441 | 0 |
| [BreastMNIST 104](breast104/rounds.csv) | 三组各连续 49 轮 | 147 | 49 |
| [PneumoniaMNIST 105](pneumonia105/rounds.csv) | 三组各连续 49 轮 | 147 | 33 |

后两项专门选取已知会重试的划分，只检查多次重试后模型能否保持一致。重试率采用上面完整的 30 种子明文实验。加密数据没有覆盖全部 270 条长轨迹。

第 2 轮的 90 个划分中，固定、动态、复核三组的平均协议墙钟时间分别为 930.90、912.94、971.52 毫秒。按种子轮换三组执行顺序。计时包括 PF-G1 内部准备、生成证明、核验、恢复与解码，排除本地训练、长期身份创建和网络传输。单机模拟使用 Intel Xeon Platinum 8573C，存在其他并发任务，时间只作记录。每个划分仅测一次，不能据此声称稳定加速。

| 单次尝试 | 密文向量 B | 范围证明 B | 密封份额 B | 合计 B |
|---|---:|---:|---:|---:|
| 五家首次提交 | 3,840 | 74,720 | 1,840 | 80,400 |
| 四家重新提交 | 3,072 | 59,776 | 1,104 | 63,952 |

一次重试的累计载荷为 144,352 B。若把上述固定长度套用到明文的 504 次重试，预计多出 2,016 份提交、32,231,808 B，约增加 9.09%。这是估算，未计入选档报告、签名、承诺、恢复响应或网络协议开销。单机模拟和逐轮一致性检查不能替代安全证明。

## 可用于论文的英文结果段落

> We compared a fixed scale of 128, initial scale selection, and post-verification scale review across 30 non-IID partitions per dataset. After a common five-client warm-up, one designated client failed admission in each of the remaining 49 rounds. Replaying the same four accepted updates from the review trajectories reduced mean absolute aggregation error from 0.000402 to 0.000352 relative to initial scale selection (12.51% using unrounded means). Review triggered one additional submission from each accepted client in 504 of 4,410 rounds (11.43%). Validation accuracy did not improve consistently. We separately checked encrypted aggregation at the first affected round of each partition and across all 49 affected rounds in five selected partitions. The encrypted weighted integer sums agreed with their plaintext references in every checked round.

## 在本地复现

以下命令在仓库根目录执行，使用 Python 3.12。已经安装基础依赖时，可直接离线复核归档，不需要图像。

~~~sh
python -m fedfe audit-pf-ablation
~~~

该命令从逐种子数据重建汇总与配对表，检查加密尝试、释放条件和会话去重，对照每条明文轨迹的第 2 轮或全程摘要。归档不含原始图像、私钥或证明。要重算明文轨迹，请继续执行下列命令。已有数据会先做摘要校验。

~~~sh
python -m pip install -r requirements-matched.txt
python -m fedfe prepare --datasets BreastMNIST PneumoniaMNIST VesselMNIST3D
python -m fedfe pf-ablation --workers 3 --out runs/pf-plain
python -m fedfe audit-pf-ablation --run runs/pf-plain --paper
~~~

下面两条命令覆盖 90 个划分的第 2 轮。复核使用同一台机器刚刚生成的明文记录。不同数值库和并行设置可能影响浮点摘要。

~~~sh
python -m fedfe pf-ablation --mode encrypted --rounds 2 --out runs/pf-real
python -m fedfe audit-pf-ablation --run runs/pf-real --against runs/pf-plain --paper
~~~

连续训练可按下列命令分别重跑。省略种子和数据集、设置 50 轮时，会对 90 个划分全部运行三组加密训练，成本较高。

~~~sh
python -m fedfe pf-ablation --mode encrypted --rounds 50 --seeds 101 --workers 3 --out runs/pf-long
python -m fedfe audit-pf-ablation --run runs/pf-long --against runs/pf-plain --paper
python -m fedfe pf-ablation --mode encrypted --datasets BreastMNIST --seeds 104 --out runs/pf-breast
python -m fedfe audit-pf-ablation --run runs/pf-breast --against runs/pf-plain --paper
python -m fedfe pf-ablation --mode encrypted --datasets PneumoniaMNIST --seeds 105 --out runs/pf-pneumonia
python -m fedfe audit-pf-ablation --run runs/pf-pneumonia --against runs/pf-plain --paper
~~~

每次运行使用新目录。每个数据集和种子分别写入 runs.csv、rounds.csv，加密模式另存 attempts.csv。复核在 report 子目录写入汇总。--paper 对照已有 BlockSys 的动态、复核轨迹与固定尺度回放，只适用于原归档涵盖的种子和轮次。--against 逐轮核对三组明文与加密记录，轮数一致时也核对最终分类指标。
