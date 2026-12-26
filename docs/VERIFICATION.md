# 服务端范围证明的并行验证

在 WDBC 两轮测试中，5 个验证进程处理同批范围证明共用 35.06 秒，串行共用 75.94 秒。两种方式逐客户端的验收决定一致。**2.17 倍是这两轮范围证明的合计加速比**。客户端训练、证明生成、掉线恢复和解密均不计入这一比值。

## 验收流程

服务端先核对签名、客户端身份和密钥份额证明，再根据已经确认的配置构造各客户端的公开声明。验证进程只接收公开声明、密文和范围证明，调用同一套分块验证函数。工作进程通过 `spawn` 创建，复用于后续轮次。服务端按原提交顺序收集结果，避免进程完成顺序改变冻结名单。工作进程异常、校验结果缺失或串并行决定不一致都会中止本次运行。

`--verify-workers` 支持 1 至 5。默认 1 在主进程串行验证。设为 2 至 5 时，此数值是进程池上限。首次分派时的按需启动、进程间传递和结果回收均计入验证耗时。可用 CPU、其他负载、证明长度和进程启动成本会影响实际收益。

## WDBC 同批证明对照

测试采用 IID、种子 1、5 个客户端、16 个共享坐标和动态无裁剪量化。每轮只生成一批密文与证明。开启 `--compare-verification` 后，串行和并行验证共用同一批输入，先后顺序逐轮交换。两次判断一致后只执行一次聚合和解密，另用明文整数加权和逐坐标核对。

| 轮次 | 验证顺序 | 通过数 | 串行耗时 | 5 进程耗时 | 加速比 |
|---|---|---:|---:|---:|---:|
| 1，正常 | 串行先 | 5/5 | 35.576 秒 | 18.401 秒 | 1.93 |
| 2，故障 | 并行先 | 4/5 | 40.363 秒 | 16.659 秒 | 2.42 |
| 合计 | | 9/10 | 75.939 秒 | 35.060 秒 | 2.17 |

第二轮第 5 家的证明无效。第 4 家在验收后掉线，权重仍计入聚合。服务端补发一次，前 3 家响应，完成门限恢复。两轮共 32 个坐标的最大整数误差为 0。

[逐轮记录](../results/verification/paired/crypto_rounds.csv) 中 `proof_serial_ms` 为额外的串行复核时间，`proof_verification_ms` 为所选验证方式的时间。`proof_speedup` 取两者之比，合计用总时间之比。未开启对照时串行复核时间和比值留空。`R2 验收与冻结` 还包括身份与密钥份额检查、故障断言和冻结签名等开销。该字段与 `protocol_s` 均扣除了额外串行复核时间。[逐坐标记录](../results/verification/paired/crypto_coordinates.csv) 仅含聚合整数及误差。

## BreastMNIST 完整 TLS 会话

使用同一组 16 维公开测试输入，每次会话独立建立 TLS 连接，并重新生成密钥、密文和证明。每个表格行只运行一次。`off2` 为五家通过后两家掉线，`clr1` 在此基础上增加一份已送达缓存的丢失。`four_off1_gap1` 只有四家上传，其中一家在验收后掉线，首发时缺一份材料。

| 会话 | 验证进程上限 | 范围证明 | 完整会话 | 恢复阶段 TLS 字节 | 三阶段 TLS 字节 |
|---|---:|---:|---:|---:|---:|
| off2 | 1 | 41.38 秒 | 80.96 秒 | 2,062 | 113,014 |
| off2 | 5 | 26.66 秒 | 60.03 秒 | 2,062 | 113,014 |
| clr1 | 5 | 27.23 秒 | 63.09 秒 | 2,255 | 113,207 |
| four_off1_gap1 | 5 | 17.33 秒 | 43.22 秒 | 2,187 | 96,126 |

串行与并行的 `off2` 会话通信量相同。两个并行场景 `clr1` 和 `off2` 的准备、提交字节数均相同，恢复阶段补发一份使三阶段合计增加 **193 字节**。所有 4 次会话共核对 64 个坐标，最大整数误差为 0。

[串行](../results/verification/serial/raw.csv)和[并行](../results/verification/parallel/raw.csv)会话各自独立计时，样本量只适合功能核验和初步性能观察。三阶段含准备、提交和恢复，均使用同机 TLS 1.3 回环连接。完整会话时间不含本地训练、TLS 握手和模型下发。详见[计时与通信边界](RECOVERY.md#读表与时间边界)。

## 离线复核与重新运行

仓库根目录执行以下命令，仅使用 Python 标准库。它核对日志、名单、权重、误差和通信字节，并重算耗时比。归档没有保存会话密文、私钥或证明原文，离线复核依据已记录的结果。

```sh
python -S -m fedfe audit-verification
```

安装项目依赖后，可用一个新的输出目录重跑。以下命令包含实际加密计算，无需下载图像。两轮 WDBC 对照需额外运行串行验证。仅测并行路径时去掉 `--compare-verification`，用不同的输出目录保存结果。

```sh
python run.py crypto --seed 1 --rounds 2 --case fault --verify-workers 5 --compare-verification --out runs/verification/paired
python -m fedfe recovery --full --datasets BreastMNIST --cases off2 clr1 four_off1_gap1 --verify-workers 5 --out runs/verification/parallel
python -m fedfe recovery --full --datasets BreastMNIST --cases off2 --out runs/verification/serial
python -S -m fedfe audit-verification runs/verification
```
