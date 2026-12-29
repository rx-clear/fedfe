# 一份仓库复核两组实验

同一个检出目录中保留原有的联邦学习与 TLS 实验，并提供 BlockSys 会议稿中的验收后复核、重编码和定向份额分发实验。论文整合分支从 `03622d3d` 开始，合并时保留了主线 `ed1dd7f` 新增的密文加权求和与并行配对实验。论文实验从 `cb60014d` 分出，纳入的是通信优化版及会议源码中新增的复核程序。所有命令都在项目根目录、Python 3.12 环境下执行。

## 首次检查

已有依赖时可直接从 `source` 开始。下列命令使用仓库中的原始记录，无需下载数据集。完整依赖包含可选的 pyblst 和聚合实验库。

~~~sh
python -m pip install -r requirements-matched.txt
python -m fedfe source
python -m unittest discover -v
python -m fedfe audit
python -m fedfe audit-paper --gate --export runs/blocksys-v1
~~~

`audit` 复核主线的 19 组结果，其中包括密文加权求和与并行配对实验，以及独立的[无配对可行性研究](PF_FEDFE.md)。无配对原型未用于会议稿表格。`audit-paper` 在临时目录内重算会议稿的统计和配对结果。`--gate` 重新枚举五家和六家场景的本地授权决策。`--export` 要求新目录，若只检查数据则直接运行 `python -m fedfe audit-paper`。在导出目录中运行以下命令可单独核对表格并重绘两幅图。

~~~sh
python runs/blocksys-v1/check_results.py
python runs/blocksys-v1/figures.py
~~~

图形写在导出目录。`configs/blocksys_tables.json` 固定了会议稿的 13 份数据文件摘要，比较时统一换行符。数据与投稿版本不一致时复核会报出文件名。若更改训练策略或统计口径，请另建结果目录，重新核对原始数据和论文表格后再建立新版本。

## 实验如何对应

| 想查的问题 | 命令或文档 | 数据口径 |
| --- | --- | --- |
| 六任务准确率和训练前掉线 | `baselines`、`retry`、`fixed-updates` | 保留主线六档和历史结果。retry 以补足成功更新次数为目标 |
| 固定量化界对照 | [dynamic --fixed31](FIXED31.md) | 范围固定为 [−31,31]，仍按轮选择缩放系数 |
| 越界提交与范围内取反 | [malicious](MALICIOUS.md)、`malicious-crypto` | 明文训练的输入干预和加密流程中的无效证明分别记录 |
| 表 2、表 3、图 1 | [review](REVIEW.md)、`audit-paper --replay` | 通过者可以增大尺度时允许一次重编码。12.51% 是同一输入的加权聚合平均绝对误差降幅 |
| 表 4 的四个加密场景 | `review-crypto` | 三个释放、一个中止，第二次仍失败则不再重试 |
| 第 7.3 节的证明长度 | [dimension](DIMENSION.md)、[cost](COST.md) | 135 次证明测量。固定输入上的计时单独解释 |
| 表 5、图 2 | [delivery](DELIVERY.md)、[cohort](COHORT.md) | 50 家时三任务配对中位数下降 71.39%，仅统计五类应用层消息 |
| 服务端聚合加速 | [ciphertext](CIPHERTEXT.md)、`audit-ciphertext` | 密文加权求和和配对进程数的对照，按维度分别报告完整 TLS 会话与求和阶段耗时 |
| 多客户端 TLS 训练 | [multiclient](MULTICLIENT.md)、[目录比较](DIRECTORY.md) | 20 家全在线时整轮 TLS 字节下降 22.75%，含协议的其他流量 |

区分两个时间点。论文实验中，无效证明在名单冻结前被拒绝。主线的多客户端 TLS 训练先要求整批验收通过，再模拟冻结后掉线。两条路径使用各自的会话流程。不能据此声称已在一个 50 家的 TLS 训练中同时完成验收后改档、指定持份者和随机掉线测试。方向验证仍关闭。

## 使用图像重算和执行真实加密

~~~sh
python -m fedfe prepare --datasets BreastMNIST PneumoniaMNIST VesselMNIST3D
python -m fedfe audit-paper --replay --jobs 2
python -m fedfe review-crypto --proof-backend pyblst --workers 1 --out runs/check-review
python -m fedfe audit-review results/blocksys/review --previous results/blocksys/malicious --crypto runs/check-review
~~~

`--replay` 会重算合格方的训练轨迹、4,410 组同轮四尺度误差和公开输入。计时来自历史会话。要生成新密文、证明和解密结果，执行 `review-crypto`。默认后端是 py_ecc，可以省略 `--proof-backend pyblst`。输出中的 `attempts.csv` 记录每次尝试及获准响应者。`coordinates.csv` 提供逐坐标的整数对照。

## 版本约定

- `fedfe/range_check/policy.py` 统一负责舍入、验收和加权更新。旧版第 1 档为 (512,8)，无可用档为 7。`fixed31.py` 复用同一计算逻辑，论文第 1 档为 (512,31)，无可用档为 5。选档记录必须连同策略表一起读取。
- `results/blocksys/` 保存论文输入和归档记录，`results/paper/` 保留原六任务汇总。`runs/` 只保存当前机器新产生的输出。代码摘要用来区分测量版本，复核旧数据不会把测量时间归到当前版本。
- `docs/` 中各实验的训练命令都可单独运行。新实验先用独立分支和新的 `--out` 路径。合并前运行两套复核，并检查 `git status --short`。论文定稿时在已验证的提交上打版本标签，记录提交哈希、数据划分、种子和依赖版本。
- GitHub Actions 已加入两套复核。完整后端和原始图像复跑可在本地执行。归档通过说明记录与计算一致，不能代替密码学安全证明。
