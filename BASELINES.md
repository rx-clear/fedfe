# FedFE 与联邦学习基线的配对实验

在上一版六个数据集的基础上加入六个训练对照和一个类别频率参照，保留无裁剪的动态范围方案 Dynamic5。主结果见 benchmark/summary.csv，逐种子结果见 benchmark/runs.csv。从同一份训练与评估分配出发，每个任务使用 5 个客户端、30 个种子（101 至 130）和 50 轮。采用同步、全部参与的单机明文模拟。训练未加入攻击、掉线、差分隐私、密文或证明开销。

## 复核已有结果

推荐 Python 3.12。安装依赖后，核对已保存的结果无需获取原始图像和上游仓库。

```sh
python -m pip install -r requirements.txt
python verify.py
python analysis_compare.py
```

第一条核验命令检查原始动态实验和固定范围实验。第二条核验命令按混淆矩阵重算基线分数、汇总结果并以相同种子配对。程序会重新生成汇总表，不会重跑训练或改动逐轮数据。

## 重跑对照

```sh
python prepare.py --all
python -m unittest -v test_compare test_model
python compare.py --workers 3 --out rerun
python analysis_compare.py rerun
```

首次准备时，下载并校验指定版本的 rx-clear/fedfe 和各数据集。原始图像和上游依赖不在压缩包内。已有本地缓存时，可用 FEDFE_ROOT、VISION_ROOT、MEDMNIST_ROOT 指向相应目录。上游及数据来源、文件校验、动态选档公式和原六数据集实验命令见 [RANGE.md](RANGE.md) 和 sources.json。输出目录必须是新目录，内存较小时将 workers 设为 1。

只复核某一数据集和种子时，可运行以下命令。分析程序使用 50 轮末的分数和已附动态结果配对。只做快速试跑时可把 compare.py 的参数改为 --rounds 2 并跳过分析命令。

```sh
python prepare.py --datasets MNIST
python compare.py --datasets MNIST --seeds 101 --workers 1 --out demo
python analysis_compare.py demo --datasets MNIST
```

## 对照设计

模型为输入 x 经 16 个 tanh 单元后进行分类。用 A 和 a 表示编码器矩阵与偏置，用 H 和 b 表示分类层矩阵与偏置。二分类使用 sigmoid，十分类使用 softmax。所有训练方法使用同一数据集的相同模型容量、预处理、客户端样本、随机初始化和通信轮数。每类按 Dirichlet(0.5) 分配，训练集与评估集分开打乱，使用相同的类别分配比例。训练时核对各客户端的类别计数。原始像素除以 255，CIFAR-10 将 RGB 图像展平，没有加入 CNN 和增强。

| 表中方法 | 本地计算 | 每轮聚合 | 用途 |
|---|---|---|---|
| Dynamic5 | 分步 | H 量化整数，动态选档，逐坐标核验 | 无裁剪动态 FedFE，优先五家 |
| FedAvg | 联合 | 全参数浮点 | 全局模型 |
| FedProx | 联合，加近端项 | 全参数浮点 | 检查异质性下近端项的影响 |
| FedRep | 分步 | A、a 浮点 | 共享编码器，保留各自的分类器 |
| Local | 分步 | 无 | 检查协作收益，每家独立训练 |
| FloatHead | 分步 | 仅 H 浮点 | 估计动态量化相对于同结构浮点训练的差别 |
| MatchedAvg | 分步 | 全参数浮点 | 固定本地更新步骤后比较共享范围 |
| Majority | 不训练 | 无 | 按训练集中每家的众数类别预测，平票用最小类别编号 |

- 联合更新每轮做 3 次全批量梯度下降，每步同时更新全部参数，学习率 0.10。FedProx 在本地平均交叉熵上加 μ‖θ−θ起点‖²/2，μ 固定为 0.1。两者使用相同的本地步数和起点规则。未在测试集上搜索学习率或 μ。
- 分步更新每轮先固定编码器，用学习率 0.15 对 H、b 做 3 步全批量更新，再固定分类器，用学习率 0.10 对 A、a 做 1 步。Local 的 50 轮仅表示相同次数的本地更新，无上传。两种安排的编码器更新量不同，因此相同轮数不代表相同计算量。
- 聚合一律按各家训练样本数加权。FedRep 采用这一加权方式，区别于原论文算法 1 的客户端等权平均。FedRep 本地训练结束后，用新聚合的编码器和各自最后的分类层评估，不额外微调。FedAvg 与 FedProx 也没有评估前的微调。
- Dynamic5 实验按首个可容纳全部五家的档位选取 S 和 B，整份上传只要有一个 |round(S × ΔH)| 大于 B 就拒绝。五家在线并如实申报的本批数据中全部通过，未触发四家最低门槛。其他浮点方案按各自定义直接聚合，不使用该整数阈值。
- 上一版十分类 Dynamic5 的主口径和共同测试结果直接由 results 读入。医疗 Dynamic5 使用原始逻辑重放，补齐每个模型评估完整验证集的结果，并核对原有准确率与宏平均 F1。六项新训练对照由 compare.py 独立计算。训练脚本在同一个矩阵乘法中按列并排计算不同方案，模型之间没有聚合或交换参数。
- 十分类的本地更新使用 float32。新浮点对照对各层按样本量求加权均值后存回 float32，Dynamic5 的整数加权求和以 float64 解码并保留共享权重，下一轮本地计算再转为 float32。医疗任务全程 float64。FloatHead 与 Dynamic5 的微小差值还可能包含数值精度影响。此对照无法单独估计范围检查的拒绝效应，后者可参考 RANGE.md 中的固定范围和四家目标实验。

## 如何读结果

- **分配评估**对应 accuracy_pct 和 macro_f1_pct。每条评估记录由分配到的模型预测一次，先合并五家预测再求分数。它测量客户端分布与其训练分布类似时的个性化表现。此模拟按真实类别分配评估集，不能将这项结果解释为随机新用户的表现。
- **完整评估**对应 common_accuracy_pct 和 common_macro_f1_pct。每个客户端模型独立预测整个官方测试集或验证集，五个分数取等权均值，不做模型集成。FedAvg、FedProx 和 MatchedAvg 的五个模型相同，因此两种口径一致。三个自然图像任务使用测试集，三个医疗任务使用验证集。
- benchmark/summary.csv 每行给出一种方法和一个任务的种子均值与样本标准差。数值单位为百分数，标准差以百分点表示。benchmark/paired.csv 按相同种子计算 Dynamic5 减对照的均值差及探索性双侧 95% 配对 t 区间，按百分点报告。区间未经多重比较校正，仅反映固定样本上划分与初始化的波动。正、平、负按 1e-9 个百分点的平局容差统计。
- upload_coordinates_per_client_round 表示每家每轮需发送的模型标量数，不计下行、档位预报、密文、证明或协议元数据。整数量化和浮点编码不同，不能由坐标数直接推断字节或运行时间的比例。
- benchmark/各数据集/runs.csv 是新增训练的末轮指标。matrices.csv 保存每家在自身和完整评估集上的混淆矩阵，按行展开，行是真实类别，列是预测类别。curves.csv 记录新训练方案在第 1、10、25、50 轮的分配评估准确率。config.json 记录训练配置。benchmark/audit.json 记录核验计数。results、fixed_results 和 reference 保留上一版的训练记录。

## 参考方法和后续优先级

- [FedAvg，McMahan 等，2017](https://proceedings.mlr.press/v54/mcmahan17a.html) 与 [FedProx，Li 等，2020](https://arxiv.org/abs/1812.06127) 用于全局模型比较。
- [FedRep，Collins 等，2021](https://proceedings.mlr.press/v139/collins21a.html) 用于比较共享表示与共享分类权重。
- 优先补充 [Ditto，Li 等，2021](https://proceedings.mlr.press/v139/li21h.html)，检验保留完整个性化模型相对局部共享的得失。若更关注非独立同分布下的客户端漂移，再加入 [SCAFFOLD，Karimireddy 等，2020](https://proceedings.mlr.press/v119/karimireddy20a.html)。两项均未列入本批实测。
