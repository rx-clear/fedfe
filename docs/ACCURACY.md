# PF-G1 准确率与验证实验

这组实验回答三个问题。正常训练时，量化、验收和实际加密各改变了多少准确率？违规提交被排除后，剩余更新能否按正确的名单和权重完成聚合？无法完成时，系统有没有停止发布？所有数据均来自公开分类任务，五家是模拟客户端，不对应五所真实医院。实验不启用方向验证。

## 一、PowerShell 从三轮开始

在项目根目录使用 Python 3.12。已装好兼容的 PyTorch 和 torchvision 时，可以跳过第一行。第一行对应 [PyTorch 2.8 的 CUDA 12.8 安装包](https://pytorch.org/get-started/previous-versions/)，仅用于支持该版本的 NVIDIA 环境。CPU 可将 `cu128` 改为 `cpu`。

```powershell
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-accuracy.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m fedfe accuracy list
python -m unittest -v tests.test_accuracy
python -m fedfe.accuracy.suite smoke --download
Import-Csv .\runs\accuracy_v1\ac_quick\report\summary.csv | Format-Table dataset,method,case,complete,accuracy
```

`smoke` 按 BreastMNIST、MNIST、CIFAR-10 的顺序运行，1 个种子、3 轮。实际完成 18 个适用的组合。6 个不接收整数提交的组合在 jobs.csv 标为 NA。看到 PASS 后再扩展。首次下载需要联网，大型数据集应预留足够的存储和内存。下载失败可按原命令重跑。输入数据默认位于 data 目录，旧加载器继续接受 MEDMNIST_ROOT 和 VISION_ROOT 环境变量。

```powershell
python -m fedfe.accuracy.suite core methods stress --download
python -m fedfe.accuracy.suite wide scale repeats --download
python -m fedfe.accuracy.suite cnn architecture --download
python -m fedfe.accuracy.suite test test-methods --download
```

每组自动写表、画图并复核。可组合组名或分批调用。加 `--dry-run` 打印展开的命令，加 `--root runs/paper2` 使用全新目录。默认优先 GPU，`--device cpu` 强制 CPU。公开结果使用 CPU。GPU 上使用尽可能确定的算子，遇到缺乏确定性实现的算子会告警。密码运算和 SciPy 求解仍在 CPU 上执行。跨设备、环境或代码版本请另开目录。避免多进程同时写相同的任务。

| 组名 | 输出子目录 | 覆盖范围 |
|---|---|---|
| smoke | ac_quick | 先检查数据下载、训练和报表 |
| core | ac_main | 上述三套加 Fashion-MNIST、PneumoniaMNIST、VesselMNIST3D。8 种正常训练，3 种策略在四类异常下配对 |
| methods | ac_main | 前三套的优化、个性化、鲁棒方法，另做更新取反与训练标签错置 |
| stress | ac_main | 前三套，单独标注的人为粗尺度试验 |
| wide | ac_main | 余下 23 套的 FedAvg、FloatHead、review 正常组 |
| scale | ac_main、ac_100、ac_200 | BreastMNIST 正常组，3 扩至 10、30 个种子。FedAvg 和 review 另做 IID、α=0.1、1.0 及 α=0.5 的 100、200 轮 |
| repeats | ac_main | 前三套数据的验证集，正常组 5 种方法、单越界 3 种策略，从 3 个种子扩至 10、30 个 |
| faults | ac_main | BreastMNIST 验证集，三个种子各执行 50 轮真实 PF-G1 或按协议中止，覆盖全部故障 |
| cnn | ac_cnn | 前三套，各 6 种方法，含 FedBN，50 轮，每步最多 64 例 |
| architecture | ac_vol、ac_deep | VesselMNIST3D 的 3D CNN、CIFAR-10 的 ResNet-18，1 个种子、3 轮，仅验证运行 |
| test、test-methods | ac_test | 前三套官方测试集，轻量模型，锁定预算，末轮评估。含明文普通越界配对 |
| crypto | ac_smoke、ac_main、ac_test | 原 PF-G1 串行后端。三套短跑、BreastMNIST 故障与 50 轮正常、越界、粗尺度组。粗尺度只在验证集 |
| encrypted-test | ac_test | 补 MNIST、CIFAR-10 正常和单方排除组真实 PF-G1 50 轮 |
| components | ac_smoke | 三套数据各 3 轮，真实执行可选求和组件，依赖缺失明确列 NA |

## 二、加密执行和单独复核

```powershell
python -m pip install -r requirements-matched.txt
python -c "import pyblst, py_ecc; print('PF-G1 ready')"
python -m fedfe.accuracy.suite crypto faults encrypted-test --download
python -m fedfe pf-checks --out runs/accuracy_conformance --workers 3
python -m fedfe audit-pf-checks --run runs/accuracy_conformance
python -m fedfe accuracy audit --out runs/accuracy_v1/ac_test
```

原后端使用 pyblst，若系统缺少匹配的二进制包，可在 WSL2 的 Linux 环境重新安装依赖，使用新的输出根目录。真实加密耗时明显更长，先做单组也可以。

```powershell
python -m fedfe accuracy run --datasets BreastMNIST --methods review pf-g1 --cases all --rounds 3 --seeds 101 --download --out runs/check_one
python -m fedfe accuracy report --out runs/check_one
python -m fedfe accuracy audit --out runs/check_one
```

只装基础依赖即可复核已保存的训练记录。复核需同时具备 config.json、jobs、splits、raw 和 report。检查划分文件和预测文件的摘要、逐轮验收、权重、会话是否重复、恢复响应数和双行验证状态，重算预测指标和七张 CSV。配对的真实执行与 review 要求每轮整数和摘要、名单、尺度、分母、提交状态和末轮模型摘要一致。摘要用于发现文件错误，无法替代独立重跑和密码学证明。独立重跑时比较整数和、模型与准确率，独立随机会话、时间和密文字节内容会不同。

如需单独指定配置，下面以 BreastMNIST 为例。修改了轮数、模型、设备、目标客户端、学习率或数据用途时需换目录。

```powershell
$seeds = 101..110
python -m fedfe accuracy run --datasets BreastMNIST --methods FloatHead unchecked initial review pf-g1 --alpha 0 0.1 0.5 1 --rounds 50 --seeds $seeds --cases clean overflow_1 --out runs/ten --download
python -m fedfe accuracy report --out runs/ten
python -m fedfe accuracy audit --out runs/ten
```

运行过程中默认每 10 轮原子保存断点，PF-G1 每轮保存。用相同参数再执行会跳过已完成记录并恢复中断的训练。断点只保存训练状态，不持久化协议私钥。进程重启后在下个轮次重新建立实验身份。协议按规则中止是有意义的结果，程序不会把这类任务重跑到成功。下载或代码出错会生成 jobs 子目录中的 errors.json，进程最终返回非零状态。更换实现后用新目录以免沿用旧缓存。不要载入来历不明的断点。

## 三、数据、训练和公平性

- 29 套任务包括 MNIST、Fashion-MNIST、CIFAR-10、CIFAR-100、EMNIST Balanced、KMNIST、SVHN、USPS、STL-10、WDBC、Digits 和 [MedMNIST v2](https://medmnist.com/) 全部 18 项。二维有 Path、Chest、Derma、OCT、Pneumonia、Retina、Breast、Blood、Tissue、OrganA、OrganC、OrganS，三维有 Organ、Nodule、Fracture、Adrenal、Vessel、Synapse。使用标准低分辨率，保留彩色通道和体数据。MedMNIST 不重复计作两套版本。
- MedMNIST 沿用官方三分。其他图像任务保留官方测试集，训练集分层留出 10% 验证。Digits 和 WDBC 先固定留出 20% 测试。WDBC 将恶性记作 1，仅用最终训练集拟合标准化参数。ChestMNIST 用逐标签 BCE，RetinaMNIST 用分类训练，另报序数 MAE 和二次加权 κ。FLamby 的真实中心划分、任务与数据许可各异，本次没有把它重分为五个模拟机构，也未生成相应分数。
- 五方全部参与。IID 对每类等比例分派，Non-IID 逐类抽取同一套 Dirichlet 比例给训练和评估，按最大余数分配。训练端至少 25 个样本，小样本时下限为总数的 10% 向下取整。评估端空站点从最大站点挪一例。多标签任务按阳性标签数量分层。默认 α=0.5、种子 101–103。10 和 30 种子含先前的种子，不能合并算作 43 次。
- 默认 50 轮，SGD 学习率 0.05，每客户端每轮 4 步，每步单独无放回抽取至多 128 例。相同种子、数据、模型、轮次、客户端采用相同初值和训练批次。light 为 16 维 tanh 编码器，头部单个二分类 logit 或每类一个 logit。原论文训练入口未改动。2D/3D CNN 用两组卷积和 BN，ResNet-18 使用小图像输入层，最后都输出 16 维表示。该训练预算没有针对每个任务择优调参。
- FloatHead、四种整数策略及 PF-G1 共享分类权重，偏置和编码器留在本地。先训头部 3 步，再训表示 1 步。依训练样本数加权，验收后只提交入选者的本地候选状态，向所有客户端同步共享权重。FedAvg 共享全模型，故量化效应应首先与 FloatHead 比较。
- 采用共同训练批次和轮次。Ditto 额外训练私人模型，FedALA 对分类头学习逐元素插值，FedBABU 最后用本轮批次微调头部。FedGH 用类别原型训练共享头，FedClassAvg 使用第二个加噪视图与监督对比损失，FedPAC 从当轮批次估计原型和分类头组合权重。因附加计算不同，不能称总 FLOPs 完全相同。这些是预算适配实现，不代表各论文原始最优配置。
- FedProx 使用 μ=0.1，FedPer 联合训练本地头和共享表示，FedRep 交替训练，FedBN 保留本地 BN。SCAFFOLD 使用控制变量，FedAdam 使用服务器一、二阶矩。FedNova 在各方步数相同的本实验中可能与 FedAvg 近似相同。Krum 和 Multi-Krum 设 f=1，Multi-Krum 选两个候选。Median、TrimmedMean 和 RFA 使用坐标中位数、两侧各去掉一个和几何中位数近似。鲁棒明文对照可查看逐方更新，威胁模型不同。
- 新增 [FedAWA](https://arxiv.org/abs/2503.15842) 的单纯形求解实现、[FedLWS](https://arxiv.org/abs/2503.15111) 的分层缩放和 [ARC](https://byzfl.epfl.ch/aggregators/preagg.html) 后接截尾均值。ARC 只用于这个明文对照。PF-G1 沿用现有验收规则。

## 四、先把四种验证讲清楚

第一轮全部正常。其后每轮向相同的客户端注入同一种故障。第 5 家为默认目标，可用 `--target` 改变。双违规时还选其他编号最大的客户端。所有正常组和异常组在对应种子上固定评价对象，默认看第 1–4 家。双违规时第 4 家也可能是违规方，这一列不能称为“全部诚实方准确率”。若需检查所有客户端，使用 all_accuracy 或 site1_acc 到 site5_acc。

| 运行标签 | 注入点与判断标准 |
|---|---|
| clean | 全员正常。应完成全部轮次 |
| overflow_1、overflow_2 | 明文模式把提交的第一个整数设为 32，合法区间为 [-31,31]。单个被拒后仍有四方，两个被拒只剩三方，低于最少四个贡献者的限制 |
| unchecked 配合同一 overflow | 关闭提交检查，只作明文反事实。仍用相同划分、初值、客户和首轮。轨迹分叉后重新本地训练，后续整条更新向量可能不同 |
| overflow_coarse | 人为压力条件。先把目标更新首坐标设为 0.2，再按同一故障规则拒绝它，使低初始尺度和二次编码能被实测。与普通越界分表 |
| within_flip、label_shift | 共享更新取反，或仅将训练标签循环移动一位。评估标签不变。范围内不良更新可能合法通过，单列任务效用损失 |
| invalid_proof、bad_share | 调用原后端生成无效证明、错误秘密份额，检查验收名单、排除后的聚合权重与输出 |
| bad_reply、dropout | 名单冻结后分别使一个响应无效、一个持有者离线。其余四份响应满足门限 3。贡献者和响应者分开统计，原有五份更新均计入 |
| bad_key | 对已聚合的功能密钥执行失败测试，预期 key_rejected，无该轮模型输出 |

**实测边界**　PF-G1 的诚实证明器只接受合法坐标。真实加密的 overflow 用仓库的无效证明夹具触发对应名单，实际证明输入仍可编码。其作用是检查排除、后续恢复和有效整数和，不等于完成了对密文 32 的独立攻击实验。此时 overflow 与 invalid_proof 属同一种证明故障机制，不能重复计算独立证据。合法提交、训练是否诚实、密码学安全证明分别论述。

### 消融顺序

| 配对 | 控制的问题 |
|---|---|
| unchecked 减 FloatHead，clean | 同结构量化效应 |
| initial 减 unchecked，相同越界条件 | 单纯启用范围检查、排除违规方并调整分母的总效应 |
| review 减 initial，相同越界条件 | 验收后重新选择尺度的增量。先检查 retries，未触发时不能声称重编码提高精度 |
| pf-g1 减 review，匹配配置 | 后端返回的整数和实际用于更新模型。先看 agreement.csv，再读准确率差值 |

`fixed128` 用作固定尺度补充。其余整数模式按 512、256、128、64 选择能容纳所有待检查更新的最大尺度，最近偶数取整。review 和 PF-G1 仅在验收后尺度严格提高时重试一次，首次不发恢复响应。若有预检查无可用档位的输入，记录 preflight_no_fit 结束。中止没有末轮分数。此处处理对象是公开模拟数据，不用于真实患者或跨机构部署。

## 五、密码学复现范围

| 名称 | 本仓库实际处理 |
|---|---|
| PF-G1 | [原串行协议](../research/pf_g1/serial/pf_g1.py)完成密文、证明、秘密份额、冻结、响应验证、密钥检查和解码。单进程，参与者看到同一份名单。训练只支持共享权重维数 16 或 160，标量另见协议测试 |
| FedFE-pairing、PF-FedFE | 调用已有配对实现及已签名的打包聚合路径，仅用于诚实条件的逐轮组件比较 |
| Chotard DMCFE | [GoFE](https://github.com/fentec-project/gofe) 的 fullysec.DMCFEClient 对每维加密、加权和解密，每轮独立创建客户端。GoFE-DMCFE 是组件复现 |
| RiseFL-L2 | [作者接口](https://github.com/nusdbsystem/risefl)实跑五阶段 L2 验收，输入预加权，使用二次幂公共界限。没有把 L2 验收视为逐坐标范围验证 |
| SecAgg-honest、Masking | [SecAgg](https://research.google/pubs/practical-secure-aggregation-for-privacy-preserving-machine-learning/) 的诚实全员双掩码求和与三份自掩码恢复，另有仅成对掩码的旧组件。双掩码实验使用 X25519、HKDF、AES-GCM、Shamir，未实现掉线私钥恢复或完整主动安全协议 |
| BatchCrypt-packed、DCR-MCFE-reference | 已有打包或求和组件，参数和载荷边界见[加权求和实验](AGGREGATION.md) |
| [Qian 等的 DMCFE-FL](https://doi.org/10.1109/TDSC.2024.3386357) 与 Lepcat-packed | 按仓库的[论文和组件映射](PROTOCOLS.md)归在同一项。执行打包、掩码、份额聚合和解包，限诚实全员在线。没有复现完整掉线协议或原论文训练条件，不重复计算为两个对照 |
| HybridAlpha | 历史路径只核对编码输出，运行 `python -m fedfe audit-aggregation` 复核。未加入准确率排行 |
| [Nguyen](https://opencryptology.org/2023/268)、[Cai 的 VFEFL](https://www.sciencedirect.com/science/article/pii/S2214212626000451)、[Zhang](https://arxiv.org/abs/2510.15367)、[Wu](https://dblp.org/rec/journals/iotj/WuZLHJ26.html)、[ACORN](https://www.usenix.org/conference/usenixsecurity23/presentation/bell)、[RoFL](https://www.research-collection.ethz.ch/entities/publication/b944242b-7f4b-47ec-9d76-2ffb62ea9e3d) | 本次没有通过相同输入输出复核的独立实现。仅作相关工作，不给出替代分数。引用论文原始数字时另列数据集、威胁模型与原始出处 |

可选的 GoFE 组件使用 Go 1.22 或兼容工具链。另有部分打包组件需在 PATH 上提供 openssl。RiseFL 需单独编译。任何组件缺失时先查 jobs.csv 和终端提示。

```powershell
New-Item -ItemType Directory -Force runs | Out-Null
Push-Location research/pf_g1/gofe
go build -o ../../../runs/gofe.exe .
Pop-Location
python -m fedfe.accuracy.suite components --download
```

Linux 或 WSL2 将二进制命名为 runs/gofe。可选 RiseFL 按上游说明安装 libsodium、NTL、GMP、TBB、SWIG、CMake 和 Python 开发头文件，在当前 Python 环境执行下列命令。

```bash
git clone https://github.com/nusdbsystem/risefl.git ../risefl
git -C ../risefl checkout 1fa4d266543ced67e4efce9f3029dafb7afe5fb9
cmake -S ../risefl -B ../risefl/build
cmake --build ../risefl/build --target risefl_interface -j2
export PYTHONPATH="$PWD/../risefl/build:$PYTHONPATH"
python -c "import risefl_interface"
python -m fedfe.accuracy.suite components --download
```

## 六、怎么看论文结果

运行 `python -m fedfe.accuracy.dashboard --root runs/accuracy_v1` 生成本地 PF-G1-results.html，用浏览器打开即可选择数据集、场景和方案，查看各家的成绩和样本量。页面只读取已经生成的表格。每次追加实验后重新生成。

先查 jobs.csv 和日志排除失败或缺项，再看下表。加密和模拟的正常得分可能完全相同，模型一致性应当通过逐轮核对来证实。不要把近似相同的训练轨迹重复计为独立样本。

| report 下的文件 | 解读 |
|---|---|
| summary.csv、core_seeds.csv | 按方法、执行类型、场景、划分分组的均值和样本标准差。前者用全部种子，后者仅用 101–103。先看 n 和 complete。缺少有效分母或没有完成训练时保留空值 |
| per_seed.csv | 每条轨迹的样本身份摘要、目标权重、各家样本量、末轮分数、平均量化误差和重试次数。原始索引位于 splits，真实标签和预测位于 raw 的 predictions.npz |
| paired.csv | 同数据、划分摘要、种子配对，delta_pp 为当前组减参照组。drop_pp 为同算法正常减故障。列出样本交集 n、计划并集、配对 t 的 95% 区间。小样本探索性结果不宜主张统计优势，多重比较未校正 |
| agreement.csv | 对应的加密或组件与 review 的比对。只有两边都存在时才有行。review_case 表明参照场景。响应错误和入选后掉线对照全员正常更新，证明或份额失败对照同一客户端被排除后的更新。中止轨迹只核对已有轮次与终点 |
| rounds.csv | 每轮最终验收名单、违规提交、有效响应、权重、尺度和整数和摘要。核对四类验证、违规接纳率和误拒率时的原始记录 |
| table.tex | 英文全表，导言区加载 longtable。投稿正文按同一任务及口径选列，完整表可作补充材料 |
| accuracy、impact、convergence、ablation、recode、verification 开头的 PDF 和 PNG | 分别为固定评价方的准确率热力图、异常与正常差、收敛曲线、越界对照、粗尺度压力测试和四类协议验证。仅有符合条件的数据时出图，测试集只测末轮，不画收敛图。热图不混入多标签任务 |

accuracy、macro_f1、balanced_accuracy、recall 以百分数表示。二分类召回取类别 1，多分类取宏平均。AUROC、AUPRC 介于 0 和 1，后者用 average precision，多分类按可评价类别做一对其余宏平均。ChestMNIST 的 accuracy 是逐标签正确率，主要看 AUROC、AUPRC 和 Macro-F1。first_80 是首次记录到至少 80% 的评估轮，未达到时空白。accuracy_auc 为记录轮次上按轮次跨度归一化的梯形积分。仅用同评估频率的验证曲线比较收敛。

invalid_accepted_pct 的分母是违规提交次数，valid_rejected_pct 的分母是有效提交次数，均限输入规则，不用来检测所有恶意行为。aggregation_success_pct 按实际尝试的训练轮计算，committed_pct 按计划总轮数，completion_pct 按完整训练任务。故障分析先排除正常预热轮，可直接看 post_warmup_commits 与 post_warmup_rounds。response_rejections 记录已收到但无效的恢复响应，掉线不会算成无效响应。

verify_ms 为提交验证阶段，proof_ms 为证明生成阶段，crypto_ms 为相应后端计时。失败处未返回的时间留空。PF-G1 的 crypto_payload_B 汇总密文、证明与密封份额，不含全部控制流量。GoFE 仅计输入密文，RiseFL 计客户端发往服务器的编码消息，各组件的边界不同。upload_B 为模型或逻辑整数载荷估算，不能与 TLS 双向实测混排。正式性能对比用同机器、独占资源、统一计时边界，并参考已有 [TLS 和配对测量](MATCHED.md)。
