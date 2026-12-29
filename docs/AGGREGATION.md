# 固定成功更新次数下的安全聚合对照

后续的[统一计时实验](MATCHED.md)把 FedFE 和能返回明文整数和的组件放在同一计时边界下比较，同时单列新旧证明实现的 TLS 配对测量。

[六种方案的论文出处](PROTOCOLS.md) · [逐组统计](../results/aggregation/summary.csv) · [原始组件计时](../results/aggregation/cores/) · [完整 TLS 会话](../results/aggregation/fedfe/) · [核对计数和文件摘要](../results/aggregation/audit.json)

本实验固定 FedFE 的训练轨迹，研究保护同一批更新时的聚合开销。训练方法的准确率排名见[四种训练方法、十个种子的公平性实验](FIXED_UPDATES.md)。这里使用其中的种子 101，独立重跑六个数据集、两档训练前掉线率，每组获得 50 次成功更新。另取六组五家全在线的[公开首轮输入](../configs/fixtures.json)，单独测试聚合组件和 FedFE 完整加密会话。

## 聚合结果与计时

**600 次成功更新中，返回整数的组件都与参考加权和逐坐标一致。** 连同 6 组公开输入共完成 3,636 次组件测试，其中 266,640 个坐标按整数核对，另有 53,328 个 HybridAlpha 坐标按群元素核对。

只看返回整数的保护组件，Masking 的中位耗时最低，16 维为 28.35 ms，160 维为 33.14 ms。BatchCrypt 从单块变成两块，中位耗时从 98.73 ms 增至 201.92 ms。Lepcat 的两档中位数接近，分别为 433.07 和 421.51 ms。Lepcat 在同轮复用指数计算。本次的差距小于运行波动，不能据此认为维度增加会加速。

![同一批更新下的单机聚合耗时](../results/aggregation/timing.svg)

[按维度合并的中位数和 P95](../results/aggregation/pooled.csv)只含 600 次更新。16 维来自三个医学任务，160 维来自三个图像分类任务。每种组件、每种维度各有 300 条观测。相邻轮共享训练历史，时间分位数只描述本机运行波动。

| 方案 | 本地执行和核对内容 | 限制 |
|---|---|---|
| NoEnc | 按样本量预加权，按 32 位小端整数序列化并求和 | 明文基准 |
| BatchCrypt-packed | 批量打包、2048 位 Paillier 加密、同态聚合与解包 | 采用统一无裁剪量化，未跑原版 FATE 管线 |
| Masking | 成对与个人掩码、签名确认名单、加密传输份额、门限重构个人掩码种子 | 固定名单，全员提交并响应，未模拟提交后掉线。与[旧成对掩码实验](PROTOCOLS.md)分开 |
| HybridAlpha-encoded | 按论文第 2.3 节构造多输入函数加密的加法群版本，用 Ed25519 子群逐坐标核对编码后的和 | 未解码为整数，未执行差分隐私、完整密钥服务和网络交互 |
| CryptoFE | 按 Qian 等人表 II 估算通信量，见下一节 | 缺少可核实的完整实现。实测列留空，不能按零耗时处理 |
| Lepcat-packed | 按论文第 IV 节实现打包、同轮复用标签与指数、成对向量掩码、带掩码的功能密钥份额、秘密分享与解包 | 完成名单确定后的聚合组件，未复现整个网络协议、掉线恢复或原 CNN |
| DCR-MCFE-reference | 单独测量集中发放功能密钥、每块使用不同标签的打包求和 | 额外的算术参照。不能用作 CryptoFE 的测量值 |
| FedFE (Ours) | 训练时记录动态量化后的整数和，另在六组公开输入上实测带证明的完整 TLS 会话 | 本轮没有把 600 次训练更新逐次通过 TLS 发送 |

计时以单个进程串行执行各参与方的计算，五个工作进程处理不同批次，各自预热一次。使用种子 101 打乱批次和每批组件的顺序，每个组件在每个输入上计时一次。包含在线密钥材料生成、聚合与输出计算，验证参考和在计时之外。排除训练、量化、预加权、一次性模数和 Paillier 密钥生成、网络、额外范围证明和恢复。不同组件执行的功能与安全假设不同，不能据此给原版协议作端到端排名。

[组件实现](../fedfe/crypto/sum_bench.py)仅用于公开测试数据的功能与性能研究。打包前为客户端 i 的每个整数加上偏移 31wᵢ，令 W 为参与样本总数。每槽位宽取 62W 的二进制长度，每块可容纳 ⌊2047 / 位宽⌋ 个坐标，末块按实际长度解包。预加权后用单位函数系数。Masking 与 Lepcat 采用 X25519、Ed25519、ChaCha20-Poly1305 和门限 3 的 Shamir 分享。DCR 测试采用有限精度截断正态抽样。所有参与方都在测试进程内，未对实现作安全审计，不应用于真实敏感数据。

## 通信量的三种口径

1. [组件向量](../results/aggregation/summary.csv)的 `vector_B` 是该组所有参与方上传的主向量字节数之和。明文和掩码向量按实际序列化长度计，打包密文按每块 512 B 计，群元素按每坐标 3 × 32 B 计。不计公钥、份额、签名、证明、封装和往返消息。
2. [通信估算](../results/aggregation/communication_model.csv)按成功更新时的实际参与人数 n 和坐标数 m 逐轮计算，单位为 bit。五个加密或掩码方案沿用 [Qian 等人](https://doi.org/10.1109/TDSC.2024.3386357)表 II 的 Total 列，BatchCrypt 和 Lepcat 用上述本地槽宽对每家块数向上取整。Masking 沿用原表的 20 位，和本地 32 位不同。NoEnc 仅计 32 位上传向量，FedFE 仅计上传密文与范围证明。各行的 `model_scope` 标出覆盖范围。
3. [FedFE TLS 实测](../results/aggregation/tls.csv)记录回环网络上准备、提交和恢复三个阶段的双向实发字节。握手另列，计时从配置下发到服务端核对聚合结果并签署测试回执。详细边界见[恢复实验](RECOVERY.md)。各数据集各跑一场，不能用单次观测推断速度优势。

以 MNIST 的 50 次成功更新为例，CryptoFE 的表 II 总量按每轮 n(6144m + 31672) bit 累加。20% 和 40% 掉线下分别为 28,285,097 B 和 27,270,385 B。后者参与人次较少，额外联系没有纳入公式。该估算不能用于推断真实延迟。为便于查证，Qian 等人表 I 中的 CryptoFE 结果为 MNIST 40 个 epoch、76,563 s、96.08%，CIFAR-10 300 个 epoch、574,222 s、71.54%。原文使用不同的 CNN、客户端数和训练预算，这两条文献记录不计入本地实测。

**FedFE 的 6 场完整 TLS 会话均成功，528 个整数坐标的最大绝对误差为 0。** MNIST 上五家客户端各上传 7,680 B 密文和 148,960 B 范围证明，证明占这两项合计的 95.1%。三个实测阶段共传输 819,830 B，会话用时 209.38 s。完整会话还包括生成和核验证明等工作，不与单机组件时间相除。

## 准确率应该怎样读

[训练结果](../results/aggregation/accuracy.csv)按在线客户端的训练样本数加权。5 家客户端中至少 4 家在线才更新，客户端不裁剪。每个数据集在 20% 和 40% 缺席概率下分别联系 70、158 次，完成 50 次更新，分别有 223、215 个参与人次。没有达到人数要求的联系不执行聚合。这里的掉线发生在训练之前，验收后断线另见[恢复对照](DROPOUT_GRID.md)。

| 数据集 | 20% 本地 | 40% 本地 | 20% 完整集 | 40% 完整集 |
|---|---:|---:|---:|---:|
| BreastMNIST | 84.62% | 83.33% | 65.13% | 57.44% |
| PneumoniaMNIST | 80.92% | 79.39% | 81.49% | 53.47% |
| VesselMNIST3D | 90.05% | 90.05% | 87.85% | 87.85% |
| MNIST | 85.57% | 85.46% | 54.15% | 53.75% |
| Fashion-MNIST | 79.81% | 79.74% | 53.27% | 53.09% |
| CIFAR-10 | 34.19% | 35.91% | 17.03% | 18.12% |

本地准确率合并各客户端在分配样本上的混淆矩阵，完整集准确率先让五个模型各自预测整个评估集再取平均。三个医学任务用验证集，其余用测试集。相同量化、权重、参与名单和整数和给出相同的模型更新，因此只报告一份训练成绩。不能将这份成绩解释为六套原版协议各自独立训练所得，也不能从编码相等推断 HybridAlpha 已完成明文解码。

## 复核与重跑

仅检查公开记录时不需要数据集或扩展依赖。复核器检查批次完整性、名单、量化档位、权重、向量长度、计时顺序、同批参考摘要、首轮公开向量、TLS 校验和汇总文件。仅凭摘要无法复算其余 600 组的原始加权和，使用 `--replay` 可从训练数据重新生成并核对。

```sh
python -S -m fedfe audit-aggregation
```

重跑使用 Python 3.12、OpenSSL 命令行和[仓库的数据准备方式](../README.md)。建议为每次实验使用新目录。重新训练核对逐轮名单、整数峰值、档位、最终本地混淆矩阵和完整评估集正确数。训练产生的单客户端更新只暂存于临时目录，公开记录保留加权和摘要，不含这些向量或私钥。

```sh
python -m pip install -r requirements-aggregation.txt
python -m fedfe prepare --all
python -m fedfe aggregation --workers 5 --out runs/aggregation
python -m fedfe recovery --full --cases all5 --datasets BreastMNIST VesselMNIST3D PneumoniaMNIST MNIST Fashion-MNIST CIFAR-10 --verify-workers 5 --order-seed 11 --out runs/aggregation/fedfe
python -S -m fedfe audit-aggregation runs/aggregation --export
python -m fedfe audit-aggregation runs/aggregation --replay
python -m unittest -v tests.test_aggregation
```
