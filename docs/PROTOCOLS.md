# 安全聚合方案对照

[固定更新次数实验](FIXED_UPDATES.md)比较训练方法。这里把共享层和量化后的客户端更新固定下来，比较传输、保护和汇总这些更新的开销。两类实验分别报告，避免把共享参数量的差异归因于加密。

## 六种方案的出处

Qian 等人在 [Decentralized Multi-Client Functional Encryption for Inner Product With Applications to Federated Learning](https://doi.org/10.1109/TDSC.2024.3386357)（IEEE Transactions on Dependable and Secure Computing, 2024, 21(6), 5781–5796）中将去中心化多客户端内积函数加密（DMCFE-IP）用于跨机构联邦学习，方案名为 **Lepcat**。第 IV 节介绍方案，第 V 节表 I 比较 BatchCrypt、HybridAlpha、Masking、CryptoFE、Lepcat 和 NoEnc。Lepcat 是该文提出的方案，FedFE (Ours) 是本仓库的方案。

## 哪些结果可以引用

| 方案 | 对照意义 | 当前证据与范围 |
|---|---|---|
| NoEnc | 无加密、无掩码的明文参照 | 本仓库已测。按样本量预加权，每个坐标使用 32 位整数 |
| [Masking](https://research.google/pubs/practical-secure-aggregation-for-privacy-preserving-machine-learning/) | 表 I 引用的 Bonawitz 等人安全聚合协议，见原文参考文献 [28] | 完整协议未复现。本仓库单列 `Masking-pairwise`，固定参与名单，仅测成对掩码求和 |
| [BatchCrypt](https://www.usenix.org/conference/atc20/presentation/zhang-chengliang) | 批量编码与同态加密 | 已定位[作者代码](https://github.com/marcoszh/BatchCrypt)，尚未接入。需记录打包位宽、量化和裁剪配置，并把原论文配置与本仓库的无裁剪条件分开报告 |
| [HybridAlpha](https://research.ibm.com/publications/hybridalpha-an-efficient-approach-for-privacy-preserving-federated-learning) | 用函数加密实现安全多方计算 | 已定位论文，未实测。需明确密钥机构、函数密钥发放、参与名单和掉线阶段 |
| [CryptoFE](https://doi.org/10.1109/GLOBECOM48099.2022.10001080) | 多客户端函数加密聚合 | 已定位论文，未实测。需对齐权重、精度、密钥服务和解密成本 |
| [Lepcat](https://doi.org/10.1109/TDSC.2024.3386357) | 支持客户端掉线的去中心化多客户端函数加密聚合 | 已核对原论文，尚未实现或实测。比较时需按掉线发生的阶段对齐参与名单与权重 |
| FedFE (Ours) | 量化更新、范围检查、加密聚合和验收后恢复 | 已有[完整 TLS 会话](RECOVERY.md)和[验收后掉线实验](DROPOUT_GRID.md)。下方两项只计本地聚合，不能与完整会话直接计算加速比 |

## 对齐论文实验时要区分的条件

- **训练任务。** 原文第 V-A、V-B 节采用 MNIST 和 CIFAR-10，默认 10 个客户端，学习率 0.1，CNN 参数量为 129,550，默认无掉线。表 I 中 Lepcat 分别训练 40 和 300 个 epoch，BatchCrypt 使用不同模型和更多 epoch。仓库的[固定更新对照](FIXED_UPDATES.md)采用 5 个客户端、16 个隐藏单元和 50 次成功更新。比较应分别报告固定更新预算下的指标和达到共同精度目标的成本。
- **计时范围。** 表 I 报告多线程模拟的总时间，不含端到端网络耗时。下方是首轮整数向量上的本地聚合计时。[FedFE 加密训练](MULTICLIENT.md)还包括训练、验收和 TLS 通信。三者分别报告。
- **参与和掉线。** 第 IV-A 节描述 Round 0 至 Round 3，初始权重为 1，区分密文提交前后退出的客户端。图 11、12 使用 0%、10%、20%、30% 四档，各协议轮的掉线率相加得到设定值。本仓库分别模拟[各客户端训练前独立缺席](DROPOUT.md)和[验收冻结后断线](DROPOUT_GRID.md)，按训练样本量加权。后续同条件复测需对齐掉线时刻、最终纳入的客户端与总权重。
- **复核范围。** 论文结果不写入本仓库的实测 CSV。此处 NoEnc 只测明文聚合，Masking-pairwise 只测成对掩码聚合，两者均未执行论文表 I 的完整 CNN 训练。

## 同一组更新下的 NoEnc 与 Masking-pairwise

使用六个数据集的[首轮公开整数向量与训练权重](../configs/fixtures.json)。每个数据集分别选择全部五家和前四家，后者模拟第五家在名单确定前缺席。两种方法都计算同一个加权整数和。输入包含已经量化的分类层更新，计时前按样本量预加权并检查有符号 32 位范围。

- **NoEnc** 将每个加权向量按小端 32 位整数序列化，服务端解析后求和。
- **Masking-pairwise** 每次重新生成 X25519 密钥。每对客户端各自用共享秘密和 HKDF-SHA256 派生掩码，一方加，另一方减。使用模 2³² 求和并还原有符号结果。所有参与者均提交，掩码相消。公钥目录在进程内直接信任，无身份认证、秘密分享或中途掉线恢复。本实验只能验证求和结果及其开销。

每组预热一次，正式运行 30 次，交替切换先后顺序。单机单进程串行执行，计时包括生成密钥、客户端处理和服务端求和。共完成 720 次聚合，63,360 个坐标都与按样本量加权的明文整数和一致。下表给出五家全在线时的示例。

| 数据集 | 坐标数 | NoEnc 总耗时中位数 | Masking-pairwise 总耗时中位数 | 两者各自的向量上传量 | Masking-pairwise 另计公钥载荷 |
|---|---:|---:|---:|---:|---:|
| BreastMNIST | 16 | 26.4 μs | 1,845.7 μs | 320 B | 800 B |
| MNIST | 160 | 199.5 μs | 3,091.9 μs | 3,200 B | 800 B |

[全部 24 组汇总](../results/protocols/summary.csv) · [720 条计时记录](../results/protocols/samples.csv) · [实验配置](../results/protocols/config.json)

向量上传量取实际序列化字节数。公钥载荷按每家上传一份 32 字节公钥、服务端转发给其余各家计算。没有实发网络消息。计时不含训练、量化、模型下发、网络等待、TLS、范围证明或断线恢复。单次总耗时相加后再取中位数，与各阶段中位数之和可能不同。相同维度下的时间波动不能解读为数据集本身的影响。

## 复核与重跑

```sh
python -S -m fedfe protocols --check
python -m fedfe protocols --out runs/protocols --repeat 30
python -S -m fedfe protocols --check runs/protocols
python -m unittest -v tests.test_protocols
```

复核使用原始向量独立计算参考和，逐条检查其摘要、重复编号、字节数和计时字段，并重建汇总表。实时重跑还会检查每个输出坐标。更换环境会改变耗时。若要报告完整协议的相对开销，应在相同平台和输入上统一计入密钥分发、客户端处理、服务端处理和恢复消息，分开测试名单确定前缺席和提交后断线。
