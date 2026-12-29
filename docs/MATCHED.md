# 一次加权聚合需要多久

后续实验在相同的证明配置下，分开测量服务器密文加权求和与双线性配对。见[六数据集会话与训练核对](CIPHERTEXT.md)。

[六数据集计时](../results/matched/summary.csv) · [证明互验](../results/matched/proof_comparison.csv) · [TLS 配对结果](../results/matched/tls_pairs.csv) · [加密训练核对](../results/matched/training_check.csv) · [原始记录](../results/matched/)

本次把 **FedFE (Ours)** 的范围证明运算接入可选的 pyblst 后端。py_ecc 仍是默认实现。实测分三层，分别回答能否兼容历史证明、相同输入得到整数和需要多久、用户等待一次完整会话需要多久。

## 完整 TLS 会话

**BreastMNIST 三组配对的耗时降幅中位数为 46.9%。** MNIST 的一次配对从 279.04 秒降至 78.92 秒，下降 71.7%。其中聚合解密与解码占新实现会话时间的 86.3%。本次优化改变了证明计算开销，密文和证明长度均保持不变。三组和一组观测只描述本机结果。

![配对会话的分阶段耗时](../results/matched/timing.svg)

| 数据集 | 组 | py_ecc（s） | pyblst（s） | 耗时降幅 | py_ecc 流量（B） | pyblst 流量（B） |
|---|---:|---:|---:|---:|---:|---:|
| BreastMNIST | 1 | 23.23 | 12.34 | 46.9% | 114,172 | 114,172 |
| BreastMNIST | 2 | 25.15 | 11.66 | 53.6% | 114,172 | 114,172 |
| BreastMNIST | 3 | 23.71 | 13.79 | 41.8% | 114,172 | 114,172 |
| MNIST | 1 | 279.04 | 78.92 | 71.7% | 819,830 | 819,830 |

每组按相同公开向量、权重、名单、证明布局、进程数和超时配置重建两场会话。每场使用独立测试密钥和新进程，客户端与服务端都使用指定的证明实现。BreastMNIST 三组依次由 py_ecc、pyblst、py_ecc 先运行，MNIST 由 pyblst 先运行。客户端 5 家、服务端验证工作进程 5 个，均通过本机 TLS 1.3 通信。每场均验收五份证明、检查两行功能密钥并与明文加权和逐坐标核对，共 416 个坐标。

会话从下发配置到服务端确认聚合结果并签署回执。上传等待包含五家并行生成密文和证明的时间，服务端验证计时包含任务分派、工作进程首次启动和结果收集。聚合解密与解码单独计时。图中的其余阶段包含准备、签名与密钥份额检查、冻结、恢复、验钥及测试回执等。训练、TCP 建连和握手不计入会话耗时。通信量指准备、提交和恢复三阶段双向 TLS 字节，握手另计。[计时与通信细节](RECOVERY.md)

## 固定输入到整数输出

使用[首轮公开向量](../configs/fixtures.json)，从各客户端已量化的有符号整数和样本权重就绪开始计时，计入本轮预加权或协议内加权、临时材料、保护和聚合，直到完整的加权整数和可用。停止后才与独立明文结果核对。每种实现每个数据集重复 3 次，批内执行顺序按数据集与重复编号打乱，5 家全在线。108 次本地聚合的 9,504 个整数坐标全部匹配。

| 实现 | 16 维中位数（ms） | 160 维中位数（ms） | 实际执行内容 |
|---|---:|---:|---|
| NoEnc | 0.100 | 0.537 | 预加权、32 位序列化、求和 |
| Masking | 23.51 | 26.22 | 成对掩码、个人掩码、签名、加密份额和重构 |
| BatchCrypt-packed | 97.27 | 197.24 | 无裁剪打包、Paillier 加密、同态求和与解包 |
| Lepcat-packed | 442.37 | 450.02 | 打包、向量掩码、分布式密钥份额与解包 |
| DCR-MCFE-reference | 407.44 | 874.28 | 集中式算术参照，单独列示 |
| **FedFE (Ours)** | **17,393.41** | **100,774.85** | 完整单机协议，含本轮材料、签名、范围证明、验收、门限合成和双行验钥，使用 pyblst 加速证明 |
| HybridAlpha | — | — | [已有结果](AGGREGATION.md)止于编码后的群元素，未得到整数 |
| CryptoFE | — | — | 尚无可核实的原版实现，只有[通信量估算](../results/aggregation/communication_model.csv) |

[维度汇总表](../results/matched/by_dimension.csv)中的每个数对应 3 个数据集 × 3 次重复的 9 条墙钟观测。16 维包含 BreastMNIST、PneumoniaMNIST 和 VesselMNIST3D，160 维包含 MNIST、Fashion-MNIST 和 CIFAR-10。各方法在同一工作进程中按顺序模拟各方，最多 4 个进程处理不同批次。原始记录还提供进程 CPU 时间。单次系统和模数初始化、长期身份注册、训练、量化、网络和结果回执不计入这一栏。FedFE 使用固定零初始向量绑定首轮上下文，聚合的是公开的真实更新。后续训练验证使用实际模型。

**对齐计时起止点后，FedFE 的执行内容依然更多。** 这些数值描述本仓库实现的成本，不能解释为同等功能与安全条件下各原版协议的排名。四个对照组件的实现范围见[安全聚合对照](AGGREGATION.md)。这里的全在线首轮与此前 600 次训练更新的样本、机器负载和计时边界不同，不跨实验计算加速比。

### FedFE 的耗时分布

| 维度 | 五家密文与范围证明生成 | 五份范围证明串行验证 | 聚合解密与解码 | 解密与解码占比 |
|---|---:|---:|---:|---:|
| 16 | 456 ms | 545 ms | 6,589 ms | 39.7% |
| 160 | 4,426 ms | 5,204 ms | 80,099 ms | 79.2% |

各阶段独立取中位数。占比先按每次完整本地聚合的墙钟时长分别计算，再取中位数。三段未列全流程，另有一次性材料生成、承诺登记、密钥份额证明、门限恢复及验钥等。160 维下，后续工程测量应优先关注聚合解密阶段。现有聚合解密与密钥验证实现保持原样。

## 新旧证明如何互验

[适配器](../fedfe/crypto/native_proof.py)把范围证明使用的 BLS12-381 G1 运算交给 [pyblst 0.3.15](https://pypi.org/project/pyblst/0.3.15/) 和 [blst](https://github.com/supranational/blst)。两套实现共用[证明和验证逻辑](../fedfe/crypto/block_proof.py)。保留范围 [−31, 31]、32 坐标分块、公共基的域分离、挑战编码、规范编码与子群检查。适配器仅从本地已登记的语句构造群点。尝试启用时若无依赖或指定了旧版外部源码，程序会报错。此适配器是研究实现，未接受独立安全审计。

每个数据集使用第一家客户端的公开向量和同一份测试语句。两端分别用独立随机量生成证明，密文字节必须一致。每份证明交给两种验证器，12 份证明共通过 24 次检查。单个客户端生成密文与证明的配对耗时比为 60.9–70.0 倍。对同一份证明分别验证，每个数据集两次耗时比的中位数为 57.2–65.3 倍。这里每个数据集仅取一个向量，不能据此推断总体加速幅度。

## 真实训练与断线恢复

[两轮加密训练](../results/matched/training/5/rounds.csv)使用 BreastMNIST、种子 101、5 家 IID 划分、动态范围、关闭裁剪。首轮全员在线，第二轮在冻结后断开一名客户端。两轮都纳入五家已验收的更新，参与样本总数均为 546。验证集准确率依次为 73.08%、73.08%。两轮模型摘要、量化缩放、聚合权重和验证指标均与[此前 py_ecc 训练](../results/multiclient/5/rounds.csv)及独立明文重放对应结果一致。只对前两轮执行了加密训练，50 轮参考轨迹的其余轮次用于明文复核。

另有一场[验收后掉线测试](../results/matched/recovery/raw.csv)，使用 BreastMNIST 公开输入和两个验证进程。五家均已提交并通过验收，两家在冻结后断线，另有一份密封材料在首发时暂留。服务端补发 1 包，三名响应者完成门限恢复，16 个坐标的最大误差为 0。这场只检验功能，不加入全在线速度统计。

## 如何复核

从仓库根目录运行。第一条命令仅需 Python 标准库，检查输入摘要、输出与权重、观测覆盖、证明长度和交叉验收记录、TLS 收发计数、训练轨迹以及汇总文件。离线记录不含可复用密钥或原始证明，重做密码运算需重新运行实验。

```sh
python -S -m fedfe audit-matched
python -m pip install -r requirements-matched.txt
python -m unittest -v tests.test_matched
python -m fedfe prepare --datasets BreastMNIST
python -m fedfe matched --with-training --workers 4 --out runs/matched
python -S -m fedfe audit-matched runs/matched --export
python -S -m fedfe audit-matched runs/matched
python -m fedfe audit-multiclient runs/matched/training --replay
```

不加 `--with-training` 可仅用公开向量重跑证明互验、单机聚合、配对会话及断线恢复。完整重跑还需 OpenSSL 命令行。结果来自共享主机，两组本地任务在发布测量时有部分时间重叠，配对 TLS 会话在本地测量结束后串行运行。不同执行环境的时间会变化。

单独启用新实现可使用以下命令。

```sh
python -m fedfe recovery --full --cases all5 --verify-workers 5 --proof-backend pyblst --out runs/native
python -m fedfe multiclient --clients 5 --cases all_on drop20 --proof-backend pyblst --out runs/native-training
```
