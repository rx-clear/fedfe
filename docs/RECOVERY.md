# FedFE 验收后掉线实测

完整加密会话可另行指定 `--sum-backend pyblst` 与 `--pairing-workers 4`，默认用 `py_ecc` 求和与串行配对。使用前请查看[耗时实测和服务器进程的信任边界](CIPHERTEXT.md)。

完整会话可选 `--proof-backend pyblst` 加速范围证明，默认仍为 `py_ecc`。安装与配对测量见[统一聚合实验](MATCHED.md)。

服务器和 5 个独立客户端进程通过 IPv4 回环地址建立 TCP 连接，每次重新握手，使用 TLS 1.3。服务器证书只在本次测试临时生成，客户端验证证书。测试驱动在进程启动时分发签名公钥，控制管道仅用于公开目录和启动信号。每个会话重新生成临时材料。结果目录只记录测量值和公开测试向量，不记录会话私钥、恢复份额或可复用的密钥材料。

该实现是针对固定版本 [rx-clear/fedfe](https://github.com/rx-clear/fedfe/tree/aca08a3214123863c5922bbf8f9728924c8b81e5) 编写的多进程测试程序。原项目的 secure_round 函数在单个进程里模拟参与方。这里在真实套接字上重新编排消息，调用固定版本的协议原语和证明验证接口，引入自定义的消息封装、冻结回执和时间记录。打包后的源码路径与版本见 [迁移说明](MIGRATION.md)。测量不涉及外网、生产部署、真实移动网络、网络安全评估或完整 50 轮加密训练。

## 并行验证范围证明

`recovery --full` 可通过 `--verify-workers 2` 至 `--verify-workers 5` 启用服务端验证进程池。默认值 1 保持串行。五个客户端和服务器始终是六个参与方进程，`max_processes` 另计验证池的最大容量。仅计量恢复阶段时没有范围证明，命令会拒绝多进程验证选项。

完整会话中的 `proof_verification_ms` 是 `verification_and_freeze_ms` 的一部分，包含向工作进程分派任务和收集结果的耗时。首次调用也计入按需启动工作进程的耗时。以下原始归档沿用串行设置。新测量和复现命令见 [服务端验收实验](VERIFICATION.md)。

## 两类实测

1. 恢复阶段重复测量。四轮随机顺序，每轮包含六种公开输入配置和十二个场景。每个场景 24 次，共 288 次，另有每个场景 1 次预热，iteration=0 不计入统计。每次都真实生成、加密、登记、转发并核验恢复份额。客户端用签名的就绪信息代替本阶段用不到的模型上传，构造冻结名单。此路径不计算模型密文和范围证明，适合隔离恢复开销。六组配置来自原有六个数据集的首轮权重、维数和量化设置。这里没有用六个数据集分别进行全程加密计时。
2. 完整加密聚合。使用 BreastMNIST 的 16 维和 MNIST 的 160 维首轮更新。客户端实际发送分类权重更新的密文、联合分块范围证明、密钥份额、一致性证明与签名。服务器检查后冻结名单，执行掉线恢复、合成功能密钥、双行验钥和授权聚合解密，并独立核对每个坐标的明文整数加权和。每个配置只做 1 次完整测量，用于端到端核验。不要对单次耗时作显著性判断。

configs/fixtures.json 是使用前一版公开数据实验 seed=101、非 IID 划分、5 客户端、动态选档、关闭上传裁剪，按第一轮生成的数值测试向量。每家按本地样本数加权。原始图片没有打包。完整测试的参与者在本地加载自己的测试输入，程序使用公开向量核对最终和，并没有通过网络发送未加密的模型更新。在真实隐私数据部署中不能向服务器提供这类参考输入。

## 掉线与缺件

本次测试按时点确定缺席人数，不使用独立掉线概率。验收人数必须至少 4 家，已验收材料冻结后，至少 3 份完整的、合格的响应才能恢复。已经提交并验收后掉线的客户端仍计入本轮加权和。另有 four 系列只接受 4 份上传，第 5 家已登记并分发密封份额，随后在模型上传前退出。因此与先前的选档前随机缺席实验口径不同。

| 场景 | 冻结人数 | 冻结后掉线 | 首发缺件 | 说明 |
|---|---:|---:|---:|---|
| all5 | 5 | 0 | 0 | 五家全在线 |
| off1 | 5 | 1 | 0 | 关闭 TCP 连接 |
| off2 | 5 | 2 | 0 | 余三家均可响应 |
| off1_gap1 | 5 | 1 | 1 | 仍有三家完整，缺件持有者无需回答 |
| off2_gap1 | 5 | 2 | 1 | 必须补发一份 |
| off2_gap3 | 5 | 2 | 3 | 三个在线持有者各缺一份 |
| silent1 | 5 | 1 | 0 | 保持连接但不应答，服务器按 250 ms 期限等待 |
| off3 | 5 | 3 | 0 | 人数不足，停止 |
| four | 4 | 0 | 0 | 四家验收的基线 |
| four_off1 | 4 | 1 | 0 | 余三家均可响应 |
| four_off1_gap1 | 4 | 1 | 1 | 必须补发一份 |
| four_off2 | 4 | 2 | 0 | 人数不足，停止 |

以下两项只用于完整聚合测试，场景标签和 off2 均为 4 个 ASCII 字符，以保持初始配置报文大小相同。

| 场景 | 冻结人数 | 冻结后掉线 | 送达后丢失 | 说明 |
|---|---:|---:|---:|---|
| clr1 | 5 | 2 | 1 | 首发全部送达并校验后，1 家在线客户端丢失一份缓存 |
| clr3 | 5 | 2 | 3 | 首发全部送达并校验后，3 家在线客户端各丢失一份缓存 |

故障由程序定点注入。收到冻结回执后，服务器发状态请求。离线端在收到请求后直接关闭真实连接，或者在 silent1 中保持静默。名称带 gap 的场景由服务器在首次转发时有意暂留一个或多个已登记的加密原包产生，缓存保留原件。clr1 和 clr3 在收到冻结通知后、回复冻结回执前，主动清除已经校验成功的指定本地份额，服务器端仍保留完整缓存。缺件的发送方随后离线，补发仅用服务器缓存，不要求原客户端重新上线。此设置不模拟 TCP 层随机丢包。恢复过程调用上游 repair_plan 选择凑足门限所需的补发包。正常情况下会收集所有完整持有者的响应，因而离线会减少响应、签名核对和份额验证的次数。

## 读表与时间边界

- results/recovery/FedFE_Recovery.csv 为中文汇总。掉线占比按验收后掉线人数除以已验收人数计算，表示固定场景，不代表每家独立掉线的概率。每行的通信量为单次传输字节。
- results/recovery/summary.csv 为程序可读的分组汇总。recovery_median_ms 和 recovery_p95_ms 是本次恢复阶段的墙钟中位数与第 95 百分位。below_threshold 行为发现门限不足并通知停止的耗时，不能计作成功恢复。P95 使用线性插值。server_cpu_median_ms 只包含服务器进程 CPU 时间。
- results/recovery/paired.csv 对同一输入和重复编号配对，给出目标场景减参考场景的变化。delta_recovery_ms_median 为逐对相减后再取中位数，和分别求中位数后再相减可能不同。区间为 5,000 次配对重抽样的 95% 百分位区间，反映本机运行波动。off2_gap1 对 off2、off2_gap3 对 off2 可隔离补发开销。silent1 对 off1 比较等待与关闭连接。
- 恢复计时从服务器发出首个缺件查询到聚合恢复材料通过承诺核验。status_ms 包含响应与断线判定，check_ms 包含必要的补发、客户端解密校验和所有在线端的二次状态确认，release_ms 包含授权和接收响应，answer_checks_ms 包含合并承诺与逐份验证，combine_ms 包含门限合并和最终承诺核验。各阶段中位数不必相加为总时间中位数。停止时段另含通知停止。客户端验证计时的回传在恢复阶段后执行。
- results/recovery/full_sessions.csv 记录完整运行。synthesis_ms 为合成功能密钥，key_check_ms 为双行验钥，decryption_ms 为聚合解密与解码。这三项单独计量，不包含在 recovery_ms 中。session_ms 从下发配置到完成本轮校验与本地测试回执签名，含恢复后测试统计回传，不含加载数据、模型训练、进程启动、初始公钥分配和 TLS 握手。测量止于服务器核对聚合结果，不含后续模型下发或掉线端重连。单次完整运行的时间可能受共享主机调度影响。
- 所有字节计数基于服务器读写的实际 TLS 字节流，每次传输只计一次。down 指服务器发出，up 指服务器收到。recovery_tls_B 覆盖查询、补发、复查和授权响应，含 TLS 记录开销。*_app_B 含 MessagePack 和 4 字节长度前缀。resent_inner_B 仅指被补发的内部密封材料。measured_phases_tls_B 是准备、提交和恢复三阶段之和。均不含 TCP/IP 包头、TCP 确认包、连接关闭、服务发现、握手和仪器回传。handshake_tls_B 单独记录。补发使恢复阶段增加的字节不能当作整轮净增加量，首发暂留会减少前一阶段的字节。
- results/recovery/full_traffic.csv 对完整聚合中的缺件场景和同数据集、同轮次的 off2 进行配对。delta_measured_phases_tls_B 是准备、提交和恢复三个阶段合计的实际字节差。delta_config_label_B 是测试场景名称经 5 路下发的长度差。delta_excluding_label_B 扣除了这个测试开销。首发暂留一包会在准备阶段减少 192 字节的转发内容，真实缓存丢失组的初始转发量与基线完全相同。
- results/recovery/ 下的 recovery、small、large 和 cache 各有 config.json、raw.csv 和完成标记。results/recovery/audit.json 核验会话、门限、响应数、收发计数、证明长度与完整解密结果。raw.csv 不含会话密文和秘密。统计可以离线重算，重新运行时的随机密钥、摘要和耗时会变化。

## 复核与重新测量

在仓库根目录执行 `python -m fedfe analyse` 可以只用 Python 标准库复核历史记录。重新测量时按 [总览](../README.md) 安装依赖。快速测试不必下载图片。

```sh
python -m fedfe source
python -m unittest -v tests.test_wire
python -m fedfe recovery --out runs/quick/recovery --repeat 2 --cases all5 off1 off2 off2_gap1 off3 silent1
python -m fedfe analyse runs/quick --full-folders
```

完整复现实验的命令如下。新会话使用独立的临时材料，耗时会随机器与调度情况变化。

```sh
python -m fedfe recovery --out runs/net/recovery --warmup 1 --repeat 4 --datasets BreastMNIST PneumoniaMNIST VesselMNIST3D MNIST Fashion-MNIST CIFAR-10
python -m fedfe recovery --full --out runs/net/small --datasets BreastMNIST --cases all5 off2 off2_gap1 four_off1_gap1
python -m fedfe recovery --full --out runs/net/large --datasets MNIST --cases off2_gap1
python -m fedfe recovery --full --out runs/net/cache --datasets BreastMNIST --cases clr1 clr3
python -m fedfe analyse runs/net
```

要重新生成首轮测试向量，可先执行 `python -m fedfe prepare --all`，然后执行 `python -m fedfe fixtures regenerated.json`，与 [fixtures.json](../configs/fixtures.json) 对比。默认引用 [动态训练记录](../results/dynamic/)，不需要早期压缩包。
