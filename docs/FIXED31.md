# 固定整数范围后，哪些客户端能参加聚合？

> 本文记录论文实验。统一版归档位于 `results/blocksys/`。`runs/` 表示本地新输出，完整复核与表格导出见[使用说明](BLOCKSYS.md)。

本次修改基于 [FedFE cb60014](https://github.com/rx-clear/fedfe/tree/cb60014dc4a163623b0c4c39217c01e542544c85)。论文实验的训练脚本和分块证明都使用整数闭区间 `[-31, 31]`。本次只调整选档、日志与复核，不改动密码构造，不启用方向验证。

## 先看结果

使用五个模拟客户端、Dirichlet(0.5) 划分、种子 101 至 130，每个种子、每项任务和每种策略各训练 50 轮。三项任务各运行 60 次，共 180 次、9,000 轮。这里用官方验证集，按客户端分配样本合并计算个性化指标，再对 30 个种子求均值。所有训练都完成了。

| 任务 | 优先五家准确率 | 优先五家宏平均 F1 | 至少四家准确率 | 至少四家宏平均 F1 |
|---|---:|---:|---:|---:|
| BreastMNIST | 85.47% | 81.09% | 82.31% | 77.13% |
| PneumoniaMNIST | 87.04% | 81.43% | 81.31% | 74.28% |
| VesselMNIST3D | 91.31% | 74.24% | 90.58% | 72.49% |

**主实验建议采用 Dynamic5。** 在这三项正常训练中，五家均可参与。与六档存档相比，4,500 轮的缩放系数和入选名单逐轮一致，90 对最终准确率和宏平均 F1 也一致。旧规则中 8、16、31 三个上限都对应 S = 512，五家都能通过时，统一上限并不会改变编码后的整数。

**Dynamic4 用来观察精度与参与人数之间的取舍。** 每项任务共 7,500 次客户端提交。下表中，差值为同一随机种子下新版减去旧版，单位为百分点。括号内为配对 t 区间，置信水平 95%，未做多重比较校正。

| 任务 | 六档排除次数 | 四档排除次数 | 入选名单改变的轮数 / 1,500 | 准确率差值及区间 |
|---|---:|---:|---:|---:|
| BreastMNIST | 1,316 | 846 | 494 | +0.09（−0.37 至 +0.54） |
| PneumoniaMNIST | 1,089 | 938 | 450 | +0.15（−1.53 至 +1.84） |
| VesselMNIST3D | 1,231 | 476 | 757 | +0.26（−0.13 至 +0.65） |

正常提交的排除比例由 3,636/22,500（16.16%）降到 2,260/22,500（10.04%），少排除 1,376 次。排除次数的变化与名单改变的轮数可能不同，因为两个版本也可能排除不同客户端。三个准确率差值区间均包含 0，尚无充分证据认定准确率提高。与历史固定 S = 64 的对照相比，Dynamic5 在三项任务的准确率差值区间同样均包含 0。

## 用五个数理解选档和验收

每家先固定本轮更新。按 512、256、128、64 的顺序尝试 S，报告能让自己所有坐标取整后都在区间内的第一档。每个坐标使用最近整数，正好居中时选偶数。服务器根据报告选择统一的 S。

假设五家各提交一个坐标，原值分别为 `[1, 2, 3, 4, 32] / 512`。

- Dynamic5 优先容纳五家。选 S = 256 后，编码为 `[0, 1, 2, 2, 16]`，五家都能通过。
- Dynamic4 选择能容纳至少四家的最大 S。选 S = 512 后，第五家是 32，故只纳入前四家。若第五家提交的是 31，则五家都可通过。
- 预报只用于选档。验收按实际提交重新检查。核验后不足四家时，本轮不更新。动态训练不裁剪。手动设置的明文固定上限与旧版裁剪模式仅用于对照。

设通过并纳入的客户端集合为 A，训练样本数为 nᵢ，编码后的向量为 qᵢ。服务器将合格客户端的加权整数和除以当轮缩放系数与合格客户端样本总数的乘积。

$$
\Delta H_r=\frac{\sum_{i\in A} n_i q_i}{S_r\sum_{i\in A} n_i}.
$$

在明文模拟中可直接检查 qᵢ。加密原型对实际上传的证明进行核验。无法为原值生成合规证明时，诚实执行的客户端会在上传前退出。两种情况应分别统计。限值固定在整数域，原始浮点更新的可表示幅度仍随 S 改变。预报会透露幅度区间，当前主实验假设如实预报。

## 复核存档

运行 `python -m fedfe audit-paper`，或用 `python -m fedfe verify results/blocksys/b31_dynamic` 单独检查 9,000 个训练轮次。`python -m fedfe verify` 默认检查原主线六档记录。只有下方的 `--fixed31` 才会让 dynamic 按论文四档训练。

## 从原始数据重跑

使用一个不存在的输出目录。原始图片由 prepare 下载或检查本地缓存，压缩包未附原始数据。默认 30 个种子，每次 50 轮。

```sh
python -m fedfe prepare --datasets BreastMNIST PneumoniaMNIST VesselMNIST3D
python -m fedfe dynamic --fixed31 --datasets BreastMNIST PneumoniaMNIST VesselMNIST3D --targets 5 4 --workers 3 --out runs/my_b31
python -m fedfe verify runs/my_b31
python -m experiments.compare_fixed31 runs/my_b31
```

## 单独检查异常提交

```sh
python run.py robust --dataset WDBC --seeds 11 --rounds 5 --attacks overflow --bad-clients 5 --no-plot --out runs/my_overflow
python run.py robust --dataset WDBC --seeds 11 --rounds 5 --attacks overflow --bad-clients "4,5" --no-plot --out runs/my_quorum
python run.py crypto --case fault --seed 1 --rounds 2 --verify-workers 5 --compare-verification --out runs/my_crypto
```

第一条是明文模拟。在 `runs/my_overflow` 的时间戳目录中打开 `rounds.csv`，选择 overflow、personal_q。第 2 至 5 轮，客户端 5 在选档后提交越界坐标，四次均被拒绝。客户端 1、2、3、4 继续聚合，权重总和由 409 变为 351。峰值列在注入前记录，请以 range_reject_ids 和 included_ids 判断拒绝情况。

第二条在相同划分中让第 4、5 家同时越界。查看 `runs/my_quorum` 的 personal_q 记录，第 2 轮只剩 3 家合格，committed 为 0，权重总和为 0。程序以 insufficient_contributors 结束，本次训练没有最终准确率。

第三条使用 WDBC 的 16 维共享分类头，单机执行真实加密、分块证明、验钥与解密。在 `runs/my_crypto` 的时间戳目录中查 `quantization.csv`、`crypto_rounds.csv` 和 `crypto_coordinates.csv`。第 2 轮的故障设置是第 5 家上传无效证明、第 4 家验收后离线。本次第 1、2 轮分别使用 S = 128、256。第 2 轮最终纳入第 1 至 4 家，第 4 家保留权重 81，第 5 家未纳入，权重总和为 328。两轮各完成双行功能密钥验证，共 32 个坐标，解密整数与明文加权整数和的最大绝对差为 0。这里比较的是量化后的整数，原始浮点数仍有舍入误差。明文越界实验与加密实验使用不同划分，样本权重总和应分开看。

三项医学任务采用明文训练模拟。WDBC 只检查选档、越界处理和加密流程的功能正确性，无法据此认定已抵御范围内投毒或证明协议安全。不同实验并行运行，计时不用于论文性能比较。方向验证保持关闭。
