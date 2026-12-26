# FedFE 六数据集实验

本版保留三个 MedMNIST 二分类任务，加入 MNIST、Fashion-MNIST 与 CIFAR-10 十分类。默认训练新增三项。准备脚本下载原始图像或校验已有缓存，训练后端已随仓库提供，仓库内提供复现实验的脚本、配置、汇总和逐轮记录。

## 从仓库根目录复核

按 [总览](../README.md) 安装依赖。离线复核使用已发布统计，无需图像或额外源码。

```sh
python -m fedfe verify
```

## 重跑实验

默认准备 MNIST、Fashion-MNIST 与 CIFAR-10。原始文件存放在 `data/`。使用已有缓存时设置 `VISION_ROOT` 和 `MEDMNIST_ROOT`。以下示例分别重跑三个十分类任务的动态与固定范围。

```sh
python -m fedfe prepare
python -m unittest -v tests.test_model
python -m fedfe dynamic --targets 5 4 --workers 3 --out runs/dynamic-new
python -m fedfe fixed --workers 3 --out runs/fixed-new
python -m fedfe verify runs/dynamic-new --fixed runs/fixed-new
```

重跑六个动态任务并与已发布的固定档位比较时运行以下命令。默认 30 个种子，每次 50 轮。内存有限时可设 `--workers 1`。

```sh
python -m fedfe prepare --all
python -m fedfe dynamic --datasets MNIST Fashion-MNIST CIFAR-10 BreastMNIST PneumoniaMNIST VesselMNIST3D --targets 5 4 --workers 3 --out runs/dynamic-all
python -m fedfe verify runs/dynamic-all --fixed results/fixed
```

## 数据与模型

| 任务 | 输入 | 训练样本数 | 评估样本数 | 划分 |
|---|---|---:|---:|---|
| MNIST | 28 × 28 灰度 | 60,000 | 10,000 | 测试 |
| Fashion-MNIST | 28 × 28 灰度 | 60,000 | 10,000 | 测试 |
| CIFAR-10 | 32 × 32 RGB | 50,000 | 10,000 | 测试 |
| BreastMNIST | 28 × 28 | 546 | 78 | 验证 |
| PneumoniaMNIST | 28 × 28 | 4,708 | 524 | 验证 |
| VesselMNIST3D | 28 × 28 × 28 | 1,335 | 191 | 验证 |

保留官方训练与评估边界。五个客户端按类别独立抽取 Dirichlet(0.5) 比例，保证每家至少 25 个训练样本。用同一组类别比例分别分配训练样本和评估样本，类内打乱后按最大余数法分完。随机种子加 1000 控制划分，加 2000 控制初始化。同一任务和种子的各策略共享划分、初始模型和学习率。评估标签参与模拟客户端划分，训练和选档均不使用评估数据。

新增任务将像素除以 255，图像按原分辨率展平，CIFAR-10 保留 R、G、B 三个完整通道。无增强、下采样或预训练。模型为 16 个 tanh 隐藏单元和 10 类 softmax，只共享 16 × 10 的分类权重 H。编码器和偏置保持私有。每轮对分类权重和输出偏置做 3 次全批量更新，学习率 0.15，再更新 1 次私有编码器，学习率 0.10。本地十分类计算采用 float32，服务器用 int64 加权求和后以 float64 解码并更新模型。二分类沿用 float64 和 16 × 1 的共享权重。十分类脚本按浮点容差与上游公式做单元测试。

## 每轮如何选范围

1. 每个客户端固定一次本地计算的更新 ΔH，求最大坐标绝对值 m。按下表顺序，报告使 round(S × m) ≤ B 的首个档位。round 使用最近整数，正好居中时取偶数。客户端不对上传更新做裁剪。
2. dynamic5 取能容纳最多客户端的最窄预设档，优先让五家参与。dynamic4 取容纳至少四家的最窄档，第五家只要通过也会参与。利用档位的嵌套性，排序后取对应的第 5 或第 4 小报告即可。少于四家可用时无法提交。
3. 服务器公布统一的 S 和 B，各家按 q = round(S × ΔH) 编码。服务器核查每个整数坐标的绝对值是否不超过 B。只要有一个坐标越界，就拒绝该客户端的整份更新，并保留其旧私有参数。通过者按训练样本量加权，聚合后除以 S。固定方案使用 B = 31 和恒定 S，若少于四家通过则停止该次训练。
4. 对任一分类权重坐标，梯度是 tanh 输出与预测误差乘积的样本平均，两个因子的绝对值均不超过 1。本模型的单轮更新绝对值上界为 3 × 0.15 = 0.45，最宽一档 round(64 × 0.45) = 29 ≤ 31。此界只针对当前共享层、训练规则和正常有限值，不能外推到任意模型或优化器。

| 档位 | 缩放系数 S | 整数限值 B | 最大解码幅度 B/S |
|---:|---:|---:|---:|
| 1 | 512 | 8 | 0.015625 |
| 2 | 512 | 16 | 0.031250 |
| 3 | 512 | 31 | 0.060547 |
| 4 | 256 | 31 | 0.121094 |
| 5 | 128 | 31 | 0.242188 |
| 6 | 64 | 31 | 0.484375 |

B/S 表示可解码的最大幅度。实际判定先取整再检查。档位 4 至 6 允许比固定 512 更大的解码幅度。预报需要一次额外交互并透露幅度区间。这里是单机同步明文模拟，假设客户端全部在线、如实报告且不更换更新。实验未引入异常值或加密通信，完成情况只适用于该设置。

## 如何读表

- results/dynamic/summary.csv 共 24 组，记录完成次数、越界拒绝数、通过率、准确率与宏平均 F1。百分数为每次完成训练末轮的指标再按种子求均值，标准差使用样本标准差，单位为百分点。中止时保留尝试记录，分数留空。通过率以全部尝试提交为分母，含中止轮。
- accuracy_pct 与 macro_f1_pct 采用个性化口径。各客户端只预测分到的评估样本，将预测合并后打分，每张图仅计一次。该分配与训练标签分布相关。common_accuracy_pct 与 common_macro_f1_pct 让每个个性化模型单独评估完整测试集，再对五个分数取算术平均。两者回答不同问题。医疗任务只报告按分配汇总的验证成绩。
- results/dynamic/paired.csv 为同一种子下 dynamic5 减对应方案的差值。仅配对双方均完成的种子，n_pairs 给出可用对数。95% 配对 t 区间仅反映本批数据上划分与初始化的波动，未经多重比较校正。results/dynamic/profiles.csv 统计各档轮数，未出现的档位记作零。
- results/dynamic/任务名 里有 runs.csv、rounds.csv、sites.csv，新增三项另有 confusion.csv 记录每个动态策略和种子的 10 × 10 混淆矩阵。fixed_results 是新增三项的固定对照。reference 提供上一版的医疗固定对照和动态结果。本次重跑了六项动态实验与新增三项的固定对照。医疗任务的动态结果与上一版逐种子核对。
- results/dynamic/audit.json 记录核验状态。核验包括选档规则的 33,614 种报告与目标组合、取整边界、每轮人数和权重、十分类混淆矩阵以及完成状态与得分一致性。程序在训练时还核对量化误差、服务器实际检查与聚合结果。

## 数据来源

各文件的下载地址和校验值见 [sources.json](../configs/sources.json)。数据说明见 [MNIST](https://keras.io/api/datasets/mnist/)、[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)、[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 和 [MedMNIST](https://doi.org/10.1038/s41597-022-01721-8)。医疗数据版本信息见 [MedMNIST v1](https://doi.org/10.5281/zenodo.4269852) 与 [MedMNIST v2](https://doi.org/10.5281/zenodo.10519195)。
