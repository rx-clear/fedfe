# 高斯扰动下的 PF-G1 准确率和验证

主要问题是范围检查能排除多少提交、剩余参与者能否继续聚合，以及合法范围内的随机更新如何改变模型表现。五个客户端由公开数据划分模拟，全程关闭方向验证。沿用[原实验的模型、划分、方法来源与可复现范围](ACCURACY.md)，新输出写到 `runs/gauss`，不改历史结果。

## 在 Windows PowerShell 复现

当前目录应为仓库根目录。建议先激活原来的 Python 3.12 环境，保留已安装的配套 torch 和 torchvision。训练可选 CUDA，原 PF-G1 后端使用 CPU。复核这里的 CPU 实验时，可加 `--device cpu`，并使用 PyTorch 2.8.0、NumPy 2.3.5。

```powershell
python -m pip install -r requirements-accuracy.txt -r requirements-matched.txt
python -c "import pyblst, py_ecc, torch; print(torch.__version__,torch.cuda.is_available())"
python -m unittest -v tests.test_gaussian
python -m fedfe.accuracy.gaussian_suite smoke --download
python -m fedfe.accuracy.gaussian_suite test encrypted-test --download
python -m fedfe.accuracy.dashboard --root runs/gauss
Invoke-Item .\runs\gauss\PF-G1-results.html
```

`smoke` 先跑三轮。正式测试的 `test` 跑明文与模拟，`encrypted-test` 运行真实后端并比较相同输入下的逐轮输出。勾选结果时确认 `pf-g1` 有记录，只有模拟列不能作为实际加密结果。完整矩阵耗时较长，可分组运行。

```powershell
python -m fedfe.accuracy.gaussian_suite core methods crypto --download
python -m fedfe.accuracy.gaussian_suite repeats scale --download
python -m fedfe.accuracy.gaussian_suite wide --download
python -m fedfe.accuracy.gaussian_suite cnn architecture --download
python -m fedfe.accuracy.gaussian_suite components --download
python -m fedfe.accuracy.dashboard --root runs/gauss
```

- `core`、`methods` 是三套主要数据的验证集。前者含五组附加扰动，后者补充优化、个性化与鲁棒聚合。含 FedAWA、FedLWS、ARC-Trim。FedGH 传原型，Local 无共享更新，这两项没有可直接替换的同类消息。FedBN 在 CNN 组运行。
- `crypto` 在 BreastMNIST 验证集上运行 12 个场景，并添加无效提交的明文参照。方向识别和加密安全证明均不在本测试的结论范围内。
- `repeats` 将三套主要任务上五种方法的验证集种子由 101–103 扩展至 110、130，前缀复用。子集彼此重叠，不能把三组当作独立重复。单独执行这一组时会按顺序跑 10、30 个种子。
- `scale` 在 BreastMNIST 上另测 IID、Dirichlet 0.1、1.0 和默认 0.5 下的 100、200 轮。`wide` 将两个主要扰动扩展到其余 26 套公开任务。共 29 套，包含全部 18 套 MedMNIST v2。没有将模拟医院标成真实 FLamby 医院。
- `cnn` 比较六种方法在普通高斯替换下的表现。`architecture` 只做 3D CNN 和 ResNet-18 三轮兼容性测试。`components` 只测范围内更新的求和，依赖和各实现的局限见原实验指南。组件缺失写 NA。不能据此宣称复现了其他论文的完整训练或恶意检测机制。

每个分组自动生成报告并复核。加 `--dry-run` 可打印命令。中途退出时重跑同一命令，自动复用完成的任务并恢复已有断点。设备、依赖版本或预算改变时用新的 `--root`。只恢复自己生成的可信训练断点。可直接用 CLI 只补一小组。

```powershell
python -m fedfe accuracy run --out runs/gauss/ac_main --datasets BreastMNIST --methods review unchecked --cases clean gauss gauss_bound gauss_fit --download
python -m fedfe accuracy report --out runs/gauss/ac_main
python -m fedfe accuracy audit --out runs/gauss/ac_main
```

## 扰动与对照

参照[高斯随机上传的定义](https://doi.org/10.1007/s11280-026-01424-9)，本仓库在模型差分上实施。默认 50 轮，首轮正常，第 2 轮起每轮修改第 5 家的对外共享更新。随机数只由固定域标识、训练种子、轮次、客户端编号生成，与批次顺序及算法无关。共享维数相同时，同一组的上传噪声完全配对。所有坐标的标准差以模型权重为单位。下列强度是本实验设定。

| 场景 | 第 2 轮开始的行为 |
|---|---|
| clean | 所有参与方正常提交 |
| gauss | 用独立同分布的零均值正态向量替换上传更新，σ = 16/512。量化方法先正常选尺度 |
| gauss_low、gauss_high | 同一标准正态样本分别乘 4/512、64/512 |
| gauss_add | 保留原更新，再叠加与 gauss 相同的噪声 |
| gauss_bound | 对超出 ±31/512 的坐标重复抽样，保留区间内部分。原分布 σ = 16/512，截断后的方差较小 |
| gauss_fit | 与 gauss 同一噪声，在选尺度之前替换。用于检验共同尺度会否放宽实际可上传的范围 |
| gauss_two | 默认第 4、5 家独立替换，观察双越界后是否达到至少四份合格贡献的条件 |
| gauss_proof、gauss_share | 在 gauss_bound 上分别叠加无效提交证明、错误秘密份额 |
| gauss_reply、gauss_dropout | 在 gauss_bound 上分别叠加无效恢复响应、名单冻结后掉线，检查贡献是否保留 |
| gauss_key | 在 gauss_bound 上叠加聚合密钥错误，检查能否停止发布 |

明文方法只改共享参数差分，保留私有参数、辅助统计量和控制变量。模型上传维数不同，即使每个坐标的 σ 相同，噪声总能量也会不同。应优先比较同一共享结构的 FloatHead、unchecked、initial、review、pf-g1。不能将全模型 FedAvg 与只传分类权重的 PF-G1 的差值全部归于验证。

量化整数模长上限为 31。按最接近的偶数舍入时，连续分布下单坐标越界阈值为 31.5/S。若先确定尺度 S 后再抽取 d 维独立普通高斯向量，至少一维越界的理论概率为
`1 - (2 Φ(31.5/(S σ)) - 1)^d`。Φ 为标准正态分布函数。此式不适用于先替换再选尺度、截断或叠加噪声。维数越大越容易至少一维越界。

**真实执行边界**　当高斯样本编码后合规，PF-G1 加密并验证真实整数，解码结果驱动训练。仓库正常证明器无法为超范围整数生成有效证明。发生越界时，实验先在明文确定越界名单，后端对相应位置使用零占位和无效证明来检查拒收与恢复路径。该次数在 proxy_submissions 单列。合格方仍执行实际加密与求和。此实验不能估计密码学伪造成功率，不能把占位路径计为对原始越界密文的独立检测。正常组与攻击组均不改变评价样本。

## 先看哪些文件

在 `ac_test/report` 读独立测试集，`ac_main/report` 读扩展验证集。图表与表格按实验目录分开。

| 文件 | 建议读法 |
|---|---|
| summary.csv、core_seeds.csv | 全部种子和前三个种子。先看 n、complete，再看 accuracy、accuracy_sd、macro_f1、auroc、auprc。误拒率和违规接纳率无分母时留空 |
| paired.csv | 选择 metric=accuracy，delta_pp 为当前减对照，drop_pp 为正常减扰动。按划分和种子配对，95% t 区间未经多重比较校正。三种子只作探索 |
| per_seed.csv | 对照目标方权重、逐家样本数与得分。默认 accuracy 固定合并第 1–4 家。双客户端组含第 4 家，另看 peer3_accuracy 固定合并第 1–3 家 |
| rounds.csv | attacked、attack_dim、noise_sha256、first_scale、outside、out_coordinates、admitted、proxy_submissions、response_sent、valid_replies、key_rows、committed 分别定位扰动和验证阶段 |
| agreement.csv | 检验每轮名单、权重、尺度、整数和摘要及末轮模型是否与明文参照一致。错误证明、份额与排除同一方的 overflow_1 比较，错误响应和掉线与 gauss_bound 比较 |
| jobs.csv | 检查 NA、ERROR、缓存及轨迹状态。中止不填零分。先看 post_warmup_commits 和 post_warmup_rounds，避免首轮正常提交掩盖故障 |
| gaussian_changes、gaussian_curves、gaussian_ablation、impact、verification | 依数据是否可用生成热图、验证集收敛、消融、配对影响与验证图。测试集只在末轮评价，不补画测试集曲线 |

在量化组的非预热轮，outside_pct 是被扰动提交中越界的比例，attack_accepted_pct 是这些提交进入名单的比例。invalid_accepted_pct 只统计违反协议条件的提交。范围内随机更新可能全部通过，仍会改变准确率。组合故障下还要检查响应和密钥是否通过以及最终提交状态。单机并发执行的计时不能替代隔离性能基准。

使用复核包时，将证据与报表 ZIP 解压到同一个新目录，保证每组的 `raw`、`splits`、`config.json` 和 `report` 同级。用仓库脚本重新检查。

```powershell
Get-ChildItem .\evidence -Directory -Filter 'ac_*' | ForEach-Object {
    python -m fedfe accuracy audit --out $_.FullName
    if ($LASTEXITCODE -ne 0) { throw $_.FullName }
}
```
