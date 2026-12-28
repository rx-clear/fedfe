# 安全聚合方案对照

[固定更新次数实验](FIXED_UPDATES.md)比较训练方法。这里把共享层和量化后的客户端更新固定下来，比较传输、保护和汇总这些更新的开销。两类实验分别报告，避免把共享参数量的差异归因于加密。

## 哪些结果可以引用

| 方案 | 对照意义 | 当前证据与范围 |
|---|---|---|
| NoEnc | 无加密、无掩码的明文参照 | 本仓库已测。按样本量预加权，每个坐标使用 32 位整数 |
| Masking | 成对掩码聚合 | 本仓库已测 `Masking-pairwise`，固定在线名单，仅测试掩码求和。没有实现 [Bonawitz 等的完整安全聚合协议](https://research.google/pubs/practical-secure-aggregation-for-privacy-preserving-machine-learning/) |
| [BatchCrypt](https://www.usenix.org/conference/atc20/presentation/zhang-chengliang) | 批量编码与同态加密 | 已定位[作者代码](https://github.com/marcoszh/BatchCrypt)，尚未接入。需记录打包位宽、量化和裁剪配置，并把原论文配置与本仓库的无裁剪条件分开报告 |
| [HybridAlpha](https://research.ibm.com/publications/hybridalpha-an-efficient-approach-for-privacy-preserving-federated-learning) | 用函数加密实现安全多方计算 | 已定位论文，未实测。需明确密钥机构、函数密钥发放、参与名单和掉线阶段 |
| [CryptoFE](https://doi.org/10.1109/GLOBECOM48099.2022.10001080) | 多客户端函数加密聚合 | 已定位论文，未实测。需对齐权重、精度、密钥服务和解密成本 |
| Lepcat | 候选掉线对照 | [相关文献](https://doi.org/10.1016/j.csi.2026.104207)提到这一名称。尚未确认原文与实现版本，未实测 |
| FedFE (Ours) | 量化更新、范围检查、加密聚合和验收后恢复 | 已有[完整 TLS 会话](RECOVERY.md)和[验收后掉线实验](DROPOUT_GRID.md)。下方两项只计本地聚合，不能与完整会话直接计算加速比 |

## 同一组更新下的 NoEnc 与 Masking

使用六个数据集的[首轮公开整数向量与训练权重](../configs/fixtures.json)。每个数据集分别选择全部五家和前四家，后者模拟第五家在名单确定前缺席。两种方法都计算同一个加权整数和。输入包含已经量化的分类层更新，计时前按样本量预加权并检查有符号 32 位范围。

- **NoEnc** 将每个加权向量按小端 32 位整数序列化，服务端解析后求和。
- **Masking-pairwise** 每次重新生成 X25519 密钥。每对客户端各自用共享秘密和 HKDF-SHA256 派生掩码，一方加，另一方减。使用模 2³² 求和并还原有符号结果。所有参与者均提交，掩码相消。公钥目录在进程内直接信任，无身份认证、秘密分享或中途掉线恢复。本实验只能验证求和结果及其开销。

每组预热一次，正式运行 30 次，交替切换先后顺序。单机单进程串行执行，计时包括生成密钥、客户端处理和服务端求和。共完成 720 次聚合，63,360 个坐标都与按样本量加权的明文整数和一致。下表给出五家全在线时的示例。

| 数据集 | 坐标数 | NoEnc 总耗时中位数 | Masking 总耗时中位数 | 两者各自的向量上传量 | Masking 另计公钥载荷 |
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
