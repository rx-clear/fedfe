# PF-G1 · 支持输入验证和掉线恢复的无配对加权聚合

PF-FedFE 研究分支 · 2026 年 12 月 30 日 · [串行实现与基线](serial/README.md) · [并行消融](parallel/README.md) · [重编码记录](parallel/results/checks/review.csv)

**研究问题**　如果一名客户端压低了整轮的量化精度，随后又未通过验收，怎样让其余客户端按更细的精度重新提交，同时只恢复一次加权和？这里把[验收后复核](../../docs/REVIEW.md)接入无配对 PF-G1，比较不同证明调度的成本，并检查冻结名单后的掉线恢复。

本目录以 [3250ed8](https://github.com/rx-clear/fedfe/tree/3250ed894d1f2f63a3d108b2fe369909cbc133f0) 为基线。仓库已有的 [DCR 打包版](../../docs/PF_FEDFE.md)信任本地编码，执行的是另一套验证。原有 `pf-fedfe` 命令和会议稿归档保持独立。所有角色均在一台主机上模拟，只使用公开数据。

## 快速复核

在仓库根目录运行。前两条只需要 Python 3.12 标准库，无需训练数据或网络。

~~~sh
python -S research/pf_g1/audit.py
python -S -m unittest discover -s research/pf_g1/parallel -v
~~~

[复核程序](audit.py)校验归档摘要和证明后端版本，从 [六组公开更新](../../configs/fixtures.json) 重算首轮加权整数和，并对齐两次实验的训练、异常与重编码记录。归档没有会话秘密或原始证明。离线复核只验证记录的一致性。

要执行真实的证明生成、验收和恢复，在 Linux 的 Python 3.12 虚拟环境中运行以下命令。无需下载医学图像。

~~~sh
python -m pip install -r requirements-matched.txt
python research/pf_g1/demo.py
PYTHONPATH="$PWD" python -m unittest discover -s research/pf_g1/serial -v
~~~

[示例](demo.py)用五个公开的单坐标更新模拟同一轮的两次提交。第五家决定初始系数 256，第一次提交包含一份预设的无效证明。四家合格客户端将同一批原值按 512 重编码。程序检查两次会话标识不同，并与直接在这四家上计算的结果比较。

~~~text
attempt=1 scale=256 q1=0 decision=retry responses=0
attempt=2 scale=512 q1=1 decision=release responses=4
PASS | weighted integer sum=8 | weight=10
~~~

## 协议和研究边界

假设服务器遵循协议但可能尝试了解参与方的信息，身份表可信，参与方看到相同的预报和名单。研究范围包括不合格提交、错误份额、响应不足和冻结后掉线。**可验证性限于加密输入范围、份额与聚合密钥一致性。** 客户端独立验证服务器公布的最终结果不在本稿范围内。

1. **选档与加密。** 客户端缓存本轮的浮点更新 $\Delta_i$。从 512、256、128、64 中依次选择使全部坐标落在 $[-31,31]$ 内的最大系数，取候选方预报中的最小值 $s_0$。按 $q_i=\operatorname{round}_{\rm even}(s_0\Delta_i)$ 量化，恰好居中时取偶数。按 32 个坐标一块生成[绑定密文与登记值的证明](../../fedfe/crypto/block_proof.py)。
2. **验收与重编码。** 核对签名、份额承诺与范围证明。五家中少于四家合格即中止。对合格集合 $A$ 重新取最大公共系数 $s_*$。仅当 $s_*>s_0$ 时，由合格方在新会话中从缓存原值重新量化、加密、证明。此前不发恢复响应，不重新训练。若第二次有人缺失或未通过验收，本轮中止。每轮最多重试一次。[选档与状态转换](../../fedfe/range_check/review.py)
3. **冻结与恢复。** 固定最终名单、样本权重和上传摘要。只有合格方才能响应。冻结后掉线者的贡献和权重仍保留。至少收到三份不同的有效响应，才插值恢复本次聚合密钥 $d$。对公共基矩阵 $B$ 的两行分别核对 $Bd=\sum_{i\in A} w_i K_i$，其中 $K_i$ 是登记承诺。两行通过后解码加权整数和 $Z=\sum_{i\in A} w_i q_i$。共享模型使用 $Z/(s_*\sum_{i\in A}w_i)$ 更新。

无配对指本实验聚合路径使用 BLS12-381 G1 的加法和标量乘法。代码对常用配对入口设置失败断言。范围证明不能验证训练诚实性、预报真实性、样本数或两次提交所用浮点更新相同。单次释放依赖模拟器状态一致且不回滚。门限只表示恢复所需响应数，未给出串谋安全或与原版等价的证明。请勿用于敏感数据。

## 恶意客户端对照

[教程与数据](client_trials/README.md)使用 MNIST、CIFAR-10 和三个医学影像任务，把越界提交、范围内更新取反、训练标签错置分开测量。包含一个三轮示例、独立的加密验收检查和前四家任务指标。使用 `python -m fedfe audit-client-trials` 离线复核。

## 释放条件与异常处理

[两次独立的验收和恢复实验](validation/README.md)每次覆盖 1,352 个预设用例。212 个用例的加权和完全正确，1,140 个用例在启动解码前停止，其中 354 个已经进入响应阶段。另见[数学论证与安全边界](validation/claims.md)。运行 `python -m fedfe audit-pf-checks` 可复核归档。实验没有建立完整的输入隐私或抗串谋证明。

## 已完成的实验

[重编码场景](parallel/results/checks/review.csv)均为定向测试。它们用于检查是否按规则释放，不能用来估计自然触发率。

| 用例 | 首次验收 | 第二次验收 | 结果 |
|---|---|---|---|
| BreastMNIST，种子 104 | 256，四家合格 | 512，四家合格 | 释放一次 |
| PneumoniaMNIST，种子 105 | 256，四家合格 | 512，四家合格 | 释放一次 |
| VesselMNIST3D，种子 101 | 512，四家合格 | 无需重试 | 释放一次 |
| BreastMNIST，第二次验收失败 | 256，四家合格 | 512，三家合格 | 中止，未发恢复响应 |

[48 场调度对照](parallel/results/measures/raw.csv)覆盖六项任务。每项重复两次、每次四种调度，第二次反向排序。五家全在线，从量化值和权重就绪计到整数和可用。下表为预热后的墙钟时间中位数，每格六次，不含训练、进程池启动或 TLS 传输。

| 维度 | 串行 | 仅客户端并行 | 仅服务端并行 | 两端并行 |
|---|---:|---:|---:|---:|
| 16 | 1.39 s | 1.38 s | 1.14 s | 0.89 s |
| 160 | 12.98 s | 11.03 s | 8.66 s | 6.65 s |

![两种维度下四种调度的耗时中位数与范围](parallel/results/latency-zh.svg)

- [调度汇总](parallel/results/summary.csv)与[英文矢量图](parallel/results/latency-en.svg)记录同机调度差异。并行增加了 CPU 用量，未降低通信载荷。与[早期不同实现计时](serial/results/timings.csv)分开报告。
- [连续训练](parallel/results/checks/training.csv)覆盖三个医学任务，各 50 轮，IID、种子 101。150 个检查点均与串行记录和明文轨迹一致。它们检验计算正确性，不能说明重编码提高了模型准确率。
- [24 场异常测试](parallel/results/checks/faults.csv)中 12 场正常输出、12 场按规则停止。[同一批证明交叉验证](parallel/results/checks/cross.csv)中串行与并行均接受 8 份有效证明、拒绝 2 份预设无效证明。

## 固定、动态与复核消融

[三组实验与复现步骤](ablation/README.md)覆盖三个医学任务，每项 30 个非独立同分布划分。复核使同输入回放的平均聚合误差相对动态选档降低 12.51%，4,410 个受影响轮次中 504 轮需要重试。验证准确率没有一致提高。分类结果来自明文训练，加密对照覆盖全部划分的第 2 轮与五个划分的连续训练。运行 `python -m fedfe audit-pf-ablation` 可离线核对表格与加密记录。

## 相关工作

- [ACORN，USENIX Security 2023](https://www.usenix.org/conference/usenixsecurity23/presentation/bell) 讨论安全聚合中的输入约束。
- [Nguyen、Phan、Pointcheval，Verifiable Decentralized Multi-Client Functional Encryption for Inner Product](https://opencryptology.org/2023/268) 讨论多客户端函数加密中的可验证输入。本文原型未继承该文安全证明。
