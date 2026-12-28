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
2. FedFE (Ours)（记录标识为 `dynamic5`）取能容纳最多客户端的最窄预设档，优先让五家参与。dynamic4 取容纳至少四家的最窄档，第五家只要通过也会参与。利用档位的嵌套性，排序后取对应的第 5 或第 4 小报告即可。少于四家可用时无法提交。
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

- [范围消融表](../results/paper/dynamic.csv)由[原始汇总](../results/dynamic/summary.csv)生成，共 24 组，记录完成次数、越界拒绝数、通过率、准确率与宏平均 F1。百分数为每次完成训练末轮的指标再按种子求均值，标准差使用样本标准差，单位为百分点。中止时保留尝试记录，分数留空。通过率以全部尝试提交为分母，含中止轮。
- accuracy_pct 与 macro_f1_pct 采用个性化口径。各客户端只预测分到的评估样本，将预测合并后打分，每张图仅计一次。该分配与训练标签分布相关。common_accuracy_pct 与 common_macro_f1_pct 让每个个性化模型单独评估完整测试集，再对五个分数取算术平均。两者回答不同问题。医疗任务只报告按分配汇总的验证成绩。
- results/dynamic/paired.csv 为同一种子下 FedFE (Ours) 减对应方案的差值。仅配对双方均完成的种子，n_pairs 给出可用对数。95% 配对 t 区间仅反映本批数据上划分与初始化的波动，未经多重比较校正。results/dynamic/profiles.csv 统计各档轮数，未出现的档位记作零。
- results/dynamic/任务名 里有 runs.csv、rounds.csv、sites.csv，新增三项另有 confusion.csv 记录每个动态策略和种子的 10 × 10 混淆矩阵。fixed_results 是新增三项的固定对照。reference 提供上一版的医疗固定对照和动态结果。本次重跑了六项动态实验与新增三项的固定对照。医疗任务的动态结果与上一版逐种子核对。
- results/dynamic/audit.json 记录核验状态。核验包括选档规则的 33,614 种报告与目标组合、取整边界、每轮人数和权重、十分类混淆矩阵以及完成状态与得分一致性。程序在训练时还核对量化误差、服务器实际检查与聚合结果。

## 数据来源

各文件的下载地址和校验值见 [sources.json](../configs/sources.json)。数据说明见 [MNIST](https://keras.io/api/datasets/mnist/)、[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)、[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 和 [MedMNIST](https://doi.org/10.1038/s41597-022-01721-8)。医疗数据版本信息见 [MedMNIST v1](https://doi.org/10.5281/zenodo.4269852) 与 [MedMNIST v2](https://doi.org/10.5281/zenodo.10519195)。

## 量化实验模式

`python run.py` 的 `compare`、`robust`、`sweep`、`crypto` 和 `blocks` 共用 [量化策略](../fedfe/range_check/policy.py)。六数据集的 `dynamic`、`fixed` 仍沿用各自的预设和命令行。FedAvg、FedProx 等浮点方法不做整数编码。

| `--quantization` | 缩放系数 S | 整数限值 B | 客户端裁剪 |
|---|---|---|---|
| `dynamic`（默认） | 逐轮选档，优先容纳五家 | 明文按档位，加密固定 31 | 关闭 |
| `fixed` | `--scale` 可选 512、256、128、64，默认 512 | 明文 `--limit` 可选 1 至 31，默认 31。加密固定 31 | 关闭 |
| `legacy` | 512 | 31 | 将越界值截到 ±31，复现早期结果 |

个性化方法只对共享分类头选档。`global_q` 对所有共享层统一选档，并检查每一份完整更新。`personal_unchecked` 是取消接收端范围检查的消融组。`robust --attacks overflow` 从第二轮起在选档和编码后将异常站点的首个分类头坐标替换为 B + 1，防止预报阶段把异常吸收到更宽的档位。浮点对照在固定模式下使用 (B + 1) / S，其他模式沿用 32 / 512。因此跨方法解读时应留意扰动幅度。

```sh
python run.py robust --dataset WDBC --seeds 11 --rounds 5 --attacks overflow --bad-clients 5
python run.py compare --quantization fixed --scale 256 --limit 24
python run.py compare --quantization legacy
python run.py crypto --case fault --seed 1 --rounds 2
```

- 明文实验的 `rounds.csv` 记录实际 `scale`、`limit`、裁剪前整数峰值 `max_abs_before_clip`、裁剪坐标数 `clipped_coordinates`、拒绝名单和是否提交。峰值与裁剪数在模拟异常注入前计算。首轮没有提交时，准确率留空。`runs.csv` 和 `summary.csv` 的异常统计从第二轮起算，首轮拒绝情况请查逐轮记录。
- `crypto` 在本机进行真实加密聚合，服务端默认串行验证范围证明，也可以选择[多进程验收](VERIFICATION.md)。预报在本机模拟，证明范围始终为 [−31, 31]。每轮使用当轮签入配置的 S 解码，并按上一轮的 S 核对上一轮签名记录。若无法对未裁剪的整数生成合规证明，该客户端不上传密文。`quantization.csv` 记录这些客户端，`crypto_rounds.csv` 单独记录验收时拒绝的证明。少于四家时查看 `crypto_status.csv`。`blocks` 使用首轮五家全参与生成第二轮测试输入，固定范围不足时会停止。
- `crypto` 的例子中两轮 S 分别为 128、256。第二轮第 5 家的错误证明被拒绝，第 4 家在验收后掉线。用 `crypto_coordinates.csv` 核对两轮共 32 个整数坐标。多进程 TLS 通信开销另见 [恢复实验](RECOVERY.md)。
- `config.json` 中动态模式的可变参数为 `null`，候选档位见 `profiles_scale_limit`。历史报告只选取 `range_only_v1` 配置。`python -m fedfe reproduce` 会显式选择历史裁剪模式。

### 五种子回归对照

下表取 `personal_q`，使用默认非独立同分布划分（α = 0.5）、种子 11、22、33、44、55 和 50 轮。每个模式分别运行 `python run.py compare --no-plot --quantization MODE`，将 `MODE` 替换为首列的值。统计每个数据集完整运行次数，并对全部尝试轮的 `clipped_coordinates` 求和。

| 模式 | WDBC 完成 | WDBC 裁剪坐标 | Digits 完成 | Digits 裁剪坐标 |
|---|---:|---:|---:|---:|
| `dynamic` | 5/5 | 0 | 5/5 | 0 |
| `fixed`（512、31） | 2/5 | 0 | 0/5 | 0 |
| `legacy` | 5/5 | 280 | 5/5 | 269 |

这组结果反映默认训练配置下的完成情况。比较精度时只使用双方都完成的相同种子。固定 512 的 Digits 组没有可配对的最终准确率。
