# PF-FedFE 无配对聚合研究包

这是 [PF-G1 研究方案](../README.md) 的串行基线。实验使用公开数据，每次会话的各方状态同处一个进程。基线版本为 [3250ed8](https://github.com/rx-clear/fedfe/tree/3250ed894d1f2f63a3d108b2fe369909cbc133f0)。勿用于敏感数据。

## 先看结果

- `results/timings.csv` 按维度列出全在线单机时间。每个维度有三个数据集，每个任务独立重复三次。每次运行包含五个客户端。从量化整数和权重就绪计至整数加权和可用。不同组有并发任务，实测时间随机器和负载变化。结果不能当成同等安全下的加速比。
- `results/metrics.csv` 汇总三项二分类任务。每项一个种子 101，五家 IID，验证集，50 轮。多数类准确率按各任务训练集多数类在官方验证集上的频率计算。离线校验器采用本次核实的类别数，原始 NPZ 由仓库的 meddata.ensure_file 核对。
- `results/packed/` 为原版参考、Lepcat 对照、打包 PF 候选与 BreastMNIST 训练重跑结果，含仓库原生复核输出。`results/packed_extra.csv` 是同一打包版对另两项任务的训练。
- `results/g1/` 的 first、training、faults、review 分别是新原型的首轮、连续训练、异常和重编码记录。时间单位见列名。admitted 和 mass 记录当前通过方及权重和，只有 outcome 为 ok 才有实际结果。sent 是已发送响应数，valid 是通过核验的不同响应数。延迟包为密封原包补发，未实际等待网络。
- `results/pilot/` 为添加可选复核接口前的 G1 预试记录。仅用于对照重复性，不并入最终计时。两次使用同一组量化输入，均经整数核对。复算时可省去预试。

## 离线复核

在仓库根目录运行，只需要 Python 3.12 标准库，无需图像。

```sh
python -S research/pf_g1/serial/check_results.py
```

按任务和轮次对齐打包版与 G1 版，核对参考聚合、模型摘要、指标、授权决定和各组计数。文件中没有保存密钥、份额和密文。离线复核不会重新执行密码运算。SHA256SUMS 用于核对文件是否改变，不提供来源认证。

## 重新运行

在仓库根目录运行。使用 Linux、Python 3.12、OpenSSL 和新的输出路径。请先安装根目录 requirements-matched.txt 中的依赖。

~~~sh
export PYTHONPATH="$PWD"
lab=research/pf_g1/serial
python -S -m fedfe audit-pf-fedfe
python -m unittest discover -s "$lab" -v
python -m fedfe prepare --datasets BreastMNIST PneumoniaMNIST VesselMNIST3D
python -m fedfe pf-fedfe reference --out runs/pfr/packed/reference
python -m fedfe pf-fedfe candidate --out runs/pfr/packed/candidate
python -m fedfe pf-fedfe training --out runs/pfr/packed/training
python -m fedfe audit-pf-fedfe runs/pfr/packed --export --replay
python "$lab/study_packed.py" runs/pfr/packed_extra.csv
python "$lab/study_g1.py" first runs/pfr/g1
python "$lab/study_g1.py" training runs/pfr/g1
python "$lab/study_g1.py" faults runs/pfr/g1
python "$lab/review_g1.py" runs/pfr/g1/review.csv
python "$lab/check_results.py" runs/pfr --export
~~~

首轮和普通故障试验只读公开的 configs/fixtures.json。连续训练、明文回放和复核重编码需要验证过的三份 NPZ。若已有仓库数据，可设置 MEDMNIST_ROOT。客户端身份和会话随机生成，重新运行时摘要中的会话标识与计时会变。

## 协议边界

- 打包路径直接调用仓库的 pf_fedfe.aggregate。它对公开样本量预加权，按 DCR 组件打包，信任本地量化，执行签名和个人掩码恢复。其签名不证明打包正确或份额和密文之间的代数关系。
- 新增 PF-G1 用两行公共基登记二元会话秘密，并对每个系数作相同形式的线性承诺。现有 block_proof 负责量化值与密文的联合证明。加权响应经两行校验后只合成聚合密钥。复用原仓库的签名算法、点处理、门限插值和合法聚合整数解码。pairing_guard 在实验时对仓库常见配对入口设置失败断言。
- 正常训练轮换全在线、掉线一家、掉线两家、掉线两家并补发。已冻结的权重和保持不变。故障测试另外覆盖冻结前排除、无效份额、响应不足和验钥失败。重编码仅使用原仓库四个第二轮案例，重试限定一次。
- 实验假设所有参与方看到一致的名单和预报，身份可信，单次释放状态不回滚。没有实现跨主机共识、客户端对最终结果的独立验证或秘密擦除。没有证明与原版安全等价，也没有验证恶意服务器、动态串谋或多重授权下的隐私。范围证明不验证样本数的真实性或更新方向。每轮只研究一种冻结加权和。
- 计时列 prove_ms 含加密、证明生成及上传签名，verify_ms 含验证上传签名及范围证明。prepare_ms 含密封分发和初验，recover_ms 含冻结、恢复和双行验钥，open_ms 含密文加权、解除聚合掩码和整数解码。未发布完整网络流量。不可直接将 G1 密文加证明的字节数与打包裸密文相除后宣称总通信量优势。
