# FedFE 联邦学习实验

本仓库收录联邦学习的动态范围检查、基线比较、客户端掉线和加密聚合实验。训练与复核分开运行。已有结果随仓库提供，离线复核无需下载原始图片。

**高斯扰动实验**　见[运行命令、验证口径和读表说明](docs/GAUSSIAN.md)。先运行 `python -m fedfe.accuracy.gaussian_suite smoke --download`。

**PF-G1 准确率与验证实验**　从[本地运行和读表指南](docs/ACCURACY.md)开始。安装依赖后运行 `python -m fedfe.accuracy.suite smoke --download`。新增流程按执行方式区分明文、规则模拟、组件和实际加密，输出到 `runs/accuracy_v1`，历史论文表格保持原样。

**会议稿复核**　运行 `python -m fedfe audit-paper` 核对 BlockSys 论文。原主线继续使用 `python -m fedfe audit`。见[统一版使用说明](docs/BLOCKSYS.md)，包括表格导出、四档量化、加密重试与历史主线的区别。

**FedFE (Ours)** 是本文在六数据集对照中使用的方案。它只共享分类权重，每轮动态选取量化范围，逐坐标检查更新，客户端不裁剪。FedAvg、FedProx 和 FedRep 是对照方法。这里的准确率与模型载荷来自明文模拟，加密训练和掉线恢复开销见[多客户端实测](docs/MULTICLIENT.md)与[TLS 恢复实验](docs/DROPOUT_GRID.md)。

| 实验 | 运行入口 | 已发布结果 | 说明 |
|---|---|---|---|
| 动态与固定范围 | `dynamic`、`fixed` | [六数据集汇总](results/paper/dynamic.csv) | [范围策略和量化](docs/RANGE.md) |
| FedAvg、FedProx、FedRep 等 | `baselines` | [指标](results/paper/baselines.csv) · [配对差值](results/baselines/paired.csv) | [基线设计](docs/BASELINES.md) |
| 训练前掉线 | `dropout` | [分组指标](results/paper/dropout.csv) · [通信预算](results/dropout/schedule.csv) | [可用性实验](docs/DROPOUT.md) |
| 随机掉线下的多轮收敛 | `convergence` | [精度与载荷](results/paper/convergence.csv) · [学习曲线](results/convergence/curves.svg) · [完成率](results/convergence/completion.csv) | [四种方法对照](docs/CONVERGENCE.md) |
| 固定成功更新 50 次，四种方法 | `fixed-updates` | [论文主表](results/fixed_updates/tables.md) · [补足更新前后](results/fixed_updates/changes.svg) · [配对区间](results/fixed_updates/paired.csv) | [公平性实验](docs/FIXED_UPDATES.md) |
| 统一聚合计时与范围证明加速 | `matched` | [单机整数和](results/matched/summary.csv) · [配对 TLS 实测](results/matched/tls_pairs.csv) · [耗时图](results/matched/timing.svg) | [测量边界和双向验证](docs/MATCHED.md) |
| 五个数据集的恶意客户端对照 | `python -m fedfe audit-client-trials` | [三种子预实验](research/pf_g1/client_trials/pilot/summary.csv) · [医学任务 30 种子](research/pf_g1/client_trials/medical30/summary.csv) | [从三轮示例开始](research/pf_g1/client_trials/README.md) |
| PF-G1 验收和恢复条件 | `python -m fedfe audit-pf-checks` | [两次运行与实验表](research/pf_g1/validation/README.md) | [数学论证与安全边界](research/pf_g1/validation/claims.md) |
| PF-G1 固定、动态与复核消融 | `python -m fedfe audit-pf-ablation` | [50 轮训练](research/pf_g1/ablation/plain/summary.csv) · [加密核对](research/pf_g1/ablation/encrypted/summary.csv) | [结果解读和本地命令](research/pf_g1/ablation/README.md) |
| PF-G1 无配对聚合与输入验证 | `python -S research/pf_g1/audit.py` | [并行消融](research/pf_g1/parallel/results/summary.csv) · [重编码](research/pf_g1/parallel/results/checks/review.csv) | [研究方案、示例和复现](research/pf_g1/README.md) |
| PF-FedFE 打包对照（仅公开数据） | `pf-fedfe` | [六任务耗时](results/pf_fedfe/by_dataset.csv) · [掉线与训练图](results/pf_fedfe/study.svg) · [50 轮训练](results/pf_fedfe/training/raw.csv) | [无配对可行性与缺失的验证环节](docs/PF_FEDFE.md) |
| 密文加权求和与配对并行 | `ciphertext` | [六数据集耗时](results/ciphertext/summary.csv) · [同批密文](results/ciphertext/paired.csv) · [逐轮模型核对](results/ciphertext/training.csv) | [服务端耗时分解与复现](docs/CIPHERTEXT.md) |
| 固定更新下的安全聚合 | `aggregation` | [逐组计时](results/aggregation/summary.csv) · [FedFE 实测](results/aggregation/tls.csv) · [通信估算](results/aggregation/communication_model.csv) | [六种方案的复现范围和结果](docs/AGGREGATION.md) |
| 成对掩码小实验 | `protocols` | [NoEnc 与成对掩码](results/protocols/summary.csv) | [Lepcat 论文表 I 与本仓库的测量范围](docs/PROTOCOLS.md) |
| FedFE 单方案重试 | `retry` | [重试结果](results/retry/summary.csv) | [重试方法](docs/DROPOUT.md#重试实验) |
| 验收后掉线与密文补发 | `recovery` | [中文汇总](results/recovery/FedFE_Recovery.csv) · [完整会话](results/recovery/full_sessions.csv) | [TLS 测量边界](docs/RECOVERY.md) |
| 服务端并行验收 | `legacy crypto`、`recovery --full` | [同批证明计时](results/verification/paired/crypto_rounds.csv) · [TLS 记录](results/verification/parallel/raw.csv) | [验证方法与复现](docs/VERIFICATION.md) |
| 验证可扩展性 | `scaling` | [三项对照](results/scaling/summary.csv) · [耗时图](results/scaling/scaling.svg) | [测量边界与重跑](docs/SCALING.md) |
| 5、10、20 家加密训练 | `multiclient` | [逐轮结果](results/multiclient/summary.csv) · [实测图](results/multiclient/costs.svg) | [训练、聚合与掉线恢复](docs/MULTICLIENT.md) |
| 加密份额目录通信优化 | `multiclient --directory compact` | [配对差值](results/directory/comparison.csv) · [通信量图](results/directory/comparison.svg) | [原版和按接收方分发的对照](docs/DIRECTORY.md) |
| 批量验收与流水线验收 | `compute` | [均值和标准差](results/compute/summary.csv) · [配对差值](results/compute/paired.csv) · [耗时图](results/compute/compute.svg) | [计时与复现](docs/COMPUTE.md) |
| 客户端规模与验证进程数 | `worker-grid` | [进程数建议](results/worker_grid/choices.csv) · [耗时图](results/worker_grid/grid.svg) | [交叉实验](docs/WORKER_GRID.md) |
| 验收后掉线与加密恢复 | `dropout-grid` | [分组结果](results/dropout_grid/summary.csv) · [恢复开销图](results/dropout_grid/grid.svg) | [客户端规模与掉线率](docs/DROPOUT_GRID.md) |
| WDBC、Digits 原始实验 | `legacy` | [原始记录](results/legacy/) · [历次复现](results/local_runs/) | [迁移说明](docs/MIGRATION.md) |

[论文用表](results/paper/)中的 `FedFE (Ours)` 对应原始记录的 `Dynamic5`（范围实验中为 `dynamic5`）。`dynamic4` 单列为消融对照。用 `python -S -m fedfe paper-tables --out runs/paper` 可从四份 `summary.csv` 离线导出到新目录。只有 `method` 列的方案名变化，统计值与原表一致。

## 快速开始

在仓库根目录使用 Python 3.12。建议在独立环境中安装依赖。

```sh
python -m venv .venv
# Linux 或 macOS
source .venv/bin/activate
# Windows PowerShell 可改用 .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m fedfe --help
python -m unittest discover -v
python -m fedfe audit
```

`audit` 复核 19 组结果，保留原始记录。`analyse`、`audit-verification`、`audit-scaling`、`audit-multiclient`、`audit-directory`、`audit-compute`、`audit-worker-grid`、`audit-dropout-grid`、`audit-aggregation`、`audit-matched`、`audit-ciphertext` 和 `audit-pf-fedfe` 默认只依赖 Python 标准库。

## 从一组短实验开始

```sh
python -m fedfe prepare --datasets BreastMNIST
python -m fedfe dynamic --datasets BreastMNIST --seeds 101 --rounds 2 --workers 1 --out runs/demo
python -m fedfe verify runs/demo
```

重跑时使用新的输出目录。命令的完整参数可通过 `python -m fedfe dynamic --help` 等查看。数据集默认缓存在 `data/`。已有缓存可分别设置 `MEDMNIST_ROOT` 和 `VISION_ROOT`。六个数据集的来源及校验值见 [sources.json](configs/sources.json)。

## 检查裁剪和越界拒绝

用同一份 WDBC 划分比较动态选档和固定范围。下面两条命令都不裁剪更新。

```sh
python run.py compare --dataset WDBC --split iid --seeds 11 --rounds 2 --no-plot
python run.py compare --dataset WDBC --split iid --seeds 11 --rounds 2 --no-plot --quantization fixed --scale 512 --limit 31
```

在各自输出的 `rounds.csv` 中筛选 `personal_q`。第一轮动态模式选择 256，五家通过。固定 512 时五家都出现越界，模型停在初始状态。详细参数、历史复现和加密验证见 [量化实验说明](docs/RANGE.md#量化实验模式)。

## 对比服务端验证耗时

```sh
python -m fedfe audit-verification
python run.py crypto --seed 1 --case fault --rounds 2 --verify-workers 5 --compare-verification
```

第一条命令离线核对已发布数据。第二条命令会真实生成密文，对同一批范围证明分别做串行和并行验证。省略 `--compare-verification` 可关闭额外的串行复核。默认仅使用一个进程。完整 TLS 会话也支持 `--verify-workers`，详见 [服务端验收实验](docs/VERIFICATION.md)。

若只关心验证进程数、提交份数和维度对耗时的影响，可运行 `python -m fedfe scaling --out runs/scaling`。先用 `python -S -m fedfe scaling --plan` 预览工作量。已发布的 [11 组实测](docs/SCALING.md) 使用同批输入复测，单独计量服务端范围证明验证。

## 比较不同客户端数量下的加密训练

```sh
python -S -m fedfe audit-multiclient
python -m fedfe prepare --datasets BreastMNIST
python -m fedfe multiclient --clients 5 10 20 --out runs/multiclient
python -m fedfe audit-multiclient runs/multiclient --replay
```

第一条命令离线复核仓库中的六轮实测。重跑时，每组按客户端数量重新分配同一批样本，使用真实密文和 TLS 完成两轮训练。第二轮在验收后断开 20% 的客户端。每组另有 50 轮明文对照。计时范围、通信明细和结果见[多客户端实验](docs/MULTICLIENT.md)。

### 减少目录传输

默认的 `--directory full` 保留原有的完整清单。使用 `--directory compact`，服务端按接收方分发核验信息。两种模式使用相同的训练分片、签名算法、份额加密、范围证明和恢复门限。查看[两种模式的通信量对比](docs/DIRECTORY.md)。

```sh
python -S -m fedfe audit-directory
python -m fedfe multiclient --directory compact --clients 5 10 20 --out runs/compact
python -S -m fedfe audit-directory --full runs/multiclient --compact runs/compact
```

### 比较加密计算耗时

```sh
python -S -m fedfe audit-compute
python -m fedfe compute --repeat 4 --out runs/compute
python -m fedfe audit-compute runs/compute --replay --export runs/compute --plot runs/compute/compute.svg
```

`compute` 对相同初始更新重复计时，先预热一次，随后交替执行两种验收流程。连续训练仍用 `multiclient`，默认 `--admission batch` 收齐后集中验收。添加 `--admission pipeline` 后，每份上传通过身份和密钥份额校验就可提前提交范围证明验证。详见[计算开销对照](docs/COMPUTE.md)。

### 选择服务端验证进程数

`worker-grid` 用 BreastMNIST 分别训练 5、10、20 家客户端，每种规模保留一批完整的 16 维提交。训练结束后，用 1 到 5 个进程对同一批提交各验证 3 次。查看[每组计时和配置建议](docs/WORKER_GRID.md)。

```sh
python -S -m fedfe audit-worker-grid
python -S -m fedfe worker-grid --plan
```

### 对比随机掉线下的学习曲线

`convergence` 比较 FedAvg、FedProx、FedRep 和 FedFE (Ours)。在相同的随机在线名单下，跟踪每次联系后的准确率、首次达到共同目标的进度、更新完成率和累计模型载荷。安装仓库依赖后可直接复核[六个数据集的记录](docs/CONVERGENCE.md)，无需下载图片。

```sh
python -S -m fedfe convergence --plan
python -m fedfe audit-convergence
```

### 按成功更新次数对齐训练

[固定更新实验](docs/FIXED_UPDATES.md)让四种方法在相同的在线名单下训练，达到 50 次成功更新才停止。每个种子同时保留第 50 次联系的成绩。可对照 20% 和 40% 掉线率下的[主表](results/fixed_updates/tables.md)，查看准确率、宏平均 F1、联系次数和明文模型载荷。

```sh
python -S -m fedfe fixed-updates --plan
python -m fedfe audit-fixed-updates
```

### 测量验收后的掉线恢复

`dropout-grid` 先验收全部提交并冻结名单，再让 0%、20%、40%、60% 的客户端关闭连接。5、10、20 家客户端各自按四种掉线率重复 3 次。成功恢复和低于门限时的停止通知分开统计。详见[实验结果与复现方法](docs/DROPOUT_GRID.md)。

```sh
python -S -m fedfe audit-dropout-grid
python -S -m fedfe dropout-grid --plan
```

## 读懂实验结果

- MNIST、Fashion-MNIST、CIFAR-10 使用官方测试集。BreastMNIST、PneumoniaMNIST、VesselMNIST3D 使用官方验证集。
- 六数据集的动态、固定范围和基线训练均为明文仿真。新的 WDBC、Digits 量化实验也默认动态选档，不裁剪更新。复现旧结果时使用 `--quantization legacy`。
- 原五客户端掉线实验在训练前需要至少 4 家可用。多客户端实验要求所有客户端先通过验收。加密恢复在验收名单冻结后要求至少 3 家有效响应。两种掉线率按各自实验阶段解释。
- `recovery` 使用同机多进程 TLS。288 次恢复阶段测试与 7 次完整加密会话分别统计，使用预先生成的输入。`multiclient` 的整轮计时还包括客户端本地更新。两者均未测量跨机器延迟。

## 代码与记录

| 路径 | 用途 |
|---|---|
| [fedfe/core](fedfe/core/) · [baselines](fedfe/baselines/) | 模型、本地更新、聚合与基线 |
| [fedfe/datasets](fedfe/datasets/) · [range_check](fedfe/range_check/) | 数据划分、量化和范围选择 |
| [fedfe/crypto](fedfe/crypto/) · [recovery](fedfe/recovery/) | 协议、证明、掉线状态与 TLS 通信 |
| [fedfe/analysis](fedfe/analysis/) | 离线复核、配对统计和报告 |
| [experiments](experiments/) | 实验任务与命令行入口 |
| [configs](configs/) | 数据来源、后端版本和公开首轮输入 |
| [tests](tests/) | 训练、掉线、传输和目录布局测试 |
| [results](results/) | 已发布的实验记录及历史归档 |
| `runs/` | 本机新运行的输出，默认不提交 |

以前使用根目录脚本的用户可以直接运行 `python run.py` 的原有子命令。其他旧命令可通过 `python -m fedfe compat` 在本地恢复。详细路径和命令映射见 [迁移说明](docs/MIGRATION.md)。
