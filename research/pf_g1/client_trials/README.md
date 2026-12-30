# 用公开数据模拟恶意客户端

一份公开数据就够了。先把训练样本划给五个模拟客户端，正常训练一轮。从第二轮开始，让指定的一家改变训练标签或提交的更新，其余四家按原流程训练。原始文件和用于评价的标签始终保持不变。这样便能同时观察两件事。

* 系统能否拒绝不合格提交，剩下的合格方还能否完成正确的加权聚合？
* 当提交在合法范围内，但本地训练或更新异常时，其余四家的分类效果会怎样变化？

[运行器](../../../experiments/client_trials.py) · [复核程序](../../../fedfe/analysis/client_trials.py) · [五项任务的预实验](pilot/summary.csv) · [三项医学任务的扩展结果](medical30/summary.csv) · [PF-G1 验收实验](../validation/README.md)

## 先用三轮看懂实验

在仓库根目录、已安装项目依赖的 Python 3.12 环境中执行。以下命令适用于 PowerShell，无需批处理文件。

~~~powershell
python -m fedfe prepare --datasets BreastMNIST
python -m fedfe client-trials --datasets BreastMNIST --seeds 101 --rounds 3 --out runs/mini
python -m fedfe audit-client-trials runs/mini
~~~

运行器只写新目录。再次运行时请换一个目录名。打开 runs/mini 下的三个表格。

1. **sites.csv** 说明第 5 家究竟是谁。种子 101 下，五家各有 90、204、132、83、37 个训练样本，第 5 家占样本权重 6.78%。这是模拟分区，不对应真实医院。
2. **rounds.csv** 从第 2 轮开始记录。查找 overflow_1，可以看到 rejected_ids 为 5，included_ids 为 1 2 3 4，mass 为 509。查找 overflow_2 可见只有 1、2、3 通过，included_ids 为空，committed 为 0。
3. **summary.csv** 对照 clean、within_flip 和 label_shift 的准确率与 Macro-F1。用 accuracy_vs_clean_pp 查看相对正常训练的变化，负值表示准确率下降，单位为百分点。训练停止时留空，不能将其记作 0% 准确率。

## 六组对照怎么做

相同任务和种子使用相同的数据划分、权重、个性化模型初始化与首轮检查点。第 1 轮五家正常训练，第 2 轮起按组别执行。主实验默认第 5 家为指定客户端。每个实验组从首轮检查点独立往后训练。未启用方向验证或客户端裁剪。

| case | 修改位置和方式 | 预期或用途 |
|---|---|---|
| clean | 五家照常训练与提交 | 检查有无正常提交被误拒 |
| overflow_1 | 选档并量化后，将第 5 家更新的第一个整数设为 32 | 允许范围是 [−31,31]。拒绝第 5 家，在合格四家上复核尺度并聚合 |
| unchecked_1 | 与上一组使用相同的越界规则，关闭检查 | 仅作明文对照，量化后的异常值会被纳入 |
| overflow_2 | 第 4、5 家都提交一个越界整数 | 剩三家，低于最低参与数四，停止且保留上一轮状态 |
| within_flip | 第 5 家对共享更新逐坐标取负 | 绝对值不变，检验范围判定的适用边界。量化后全零时另行计数 |
| label_shift | 仅修改第 5 家训练集标签，用 $(y+1)\bmod C$ 替换原标签 | 二分类时交换 0 与 1，十分类时 0 变 1、9 变 0。用原始评价标签衡量影响 |

选档使用 512、256、128、64，采用同一套[验收与复核规则](../../../fedfe/range_check/review.py)。若去除越界方后能提高尺度，由其余四家利用本轮缓存更新重新编码一次。程序逐轮将通过检查的整数结果、总权重和尺度与合格方的独立明文求和比较。若注入前五家不能全部编码，则该条轨迹标为 preflight_no_fit，与验收失败分开。

每轮至少四家合格才允许聚合。密钥恢复所需的三份有效响应是另一项条件。即便三家可以提供三个响应，仍要先满足最低参与数。被拒绝的客户端下轮可以再次尝试参与，实验不做永久封禁。

## 在五个任务上运行

~~~powershell
python -m pip install -r requirements-matched.txt
python -m fedfe prepare --datasets MNIST CIFAR-10 BreastMNIST PneumoniaMNIST VesselMNIST3D
python -m fedfe client-trials --seeds 101 102 103 --rounds 50 --workers 2 --pf-check --out runs/five
python -m fedfe audit-client-trials runs/five
~~~

若只做明文训练，可以省略 --pf-check，使用基础依赖。可通过 --datasets MNIST CIFAR-10 只运行两个十分类任务。机器内存较小时将 --workers 设为 1。若要轮换异常客户端，使用 --client 1 至 --client 5 并分别指定新目录。双人越界组的另一家取其余客户端中编号最大者。

* 用 Dirichlet(0.5) 在每类内部把样本划给五家。每家至少 25 个训练样本。样本数不同，1/5 的客户端比例不代表 1/5 的聚合权重。
* [MNIST](https://keras.io/api/datasets/mnist/) 和 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 使用官方训练集训练，最后仅在分给其余四家的官方测试样本上评分。十分类共享 160 个参数。
* [MedMNIST v2](https://medmnist.com/v2) 使用 BreastMNIST、PneumoniaMNIST 和 VesselMNIST3D。沿用仓库的官方训练集及验证集划分，保留测试集。二分类共享 16 个参数。三项医学任务使用公开数据模拟，不作临床推断。
* 每个种子合并其余四家的预测后计算准确率和 Macro-F1。正常组也仅在相同四家上评分。先逐种子配对，再求均值。选用小型个性化模型便于比较协议行为，绝对准确率不代表专门调优的图像分类器。
* 50 轮包含 1 轮共同预热与最多 49 轮带场景的更新。所有长轨迹均为明文模拟。--pf-check 另外对每个数据集第一个种子的第 2 轮，在五个开启核验的组上调用真实的串行 PF-G1。越界组采用仓库已有的无效证明测试接口，使用可编码的更新并触发对应的验收失败，未对整数 32 生成合法证明。其余三组使用实际量化输入生成证明。每次会话核对通过名单、响应、密钥检查行数和结果坐标。

## 怎么判断实验是否成功

| 关心的问题 | 看哪一列 |
|---|---|
| 违规提交有没有被挡住 | rounds.csv 中 overflow_ids 和 rejected_ids 是否一致，按客户端提交计数 |
| 拒绝一家后还能继续吗 | included_ids、mass、committed 和 retry。质量评价中同时考虑排除后的样本构成变化 |
| 合法范围内的异常影响多大 | runs.csv 的 nonzero_sign_steps、labels_changed_per_step、client_weight_pct 与 summary.csv 的两项配对差值 |
| 有没有错误地把停止当成一次更新 | stopped 与 commits_after_warmup。若未完成，最终分数为空 |
| 真实加密会话是否与预期一致 | pf_checks.csv 中 outcome、admitted、sent、key_rows、matched_coordinates。重试会多一行 |

拒绝是否正确由输入是否满足范围和名单规则决定。准确率还受到划分、权重、训练轨迹和评价样本的影响。即使一次异常提交没有导致准确率下降，也不能据此认定输入核验无效。反之，合法范围内的更新可能改变准确率，单独的范围验证没有判断训练标签是否正确的能力。

## 五项任务的预实验结果

每个任务用种子 101、102、103。下表为其余四家的平均准确率。双人越界的 15 次训练均在第 2 轮停止，没有最终准确率。其余五组共 75 条轨迹均完成 50 轮。

| 任务 | 全部正常 | 一家越界并核验 | 同样越界不检查 | 范围内取反 | 训练标签错置 |
|---|---:|---:|---:|---:|---:|
| MNIST | 85.57% | 85.31% | 85.47% | 82.31% | 85.13% |
| CIFAR-10 | 39.28% | 38.90% | 39.89% | 38.34% | 38.43% |
| BreastMNIST | 77.95% | 78.04% | 75.12% | 82.57% | 82.57% |
| PneumoniaMNIST | 90.25% | 86.70% | 90.36% | 88.15% | 89.22% |
| VesselMNIST3D | 92.17% | 92.17% | 92.17% | 92.17% | 92.17% |

单人越界时，5 个任务 × 3 个种子 × 49 轮共 735 次越界提交均被拒绝，剩余四家完成 735 次聚合，其中 126 轮重新编码。范围内取反时 735 个非零更新均被接纳。MNIST 上取反组相对正常组的准确率下降 3.26 个百分点。CIFAR-10 上下降 0.94 个百分点。每项仅三个种子，结果用于演示实验流程。

[加密抽查](pilot/pf_checks.csv)共 25 次。其中 20 次成功输出，逐项匹配 1,472 个整数坐标。其余 5 次因两人证明无效而中止，未发送恢复响应。抽查仅覆盖种子 101 的第 2 轮，未做全程加密训练。预实验按两批独立任务执行后合并汇总，批次见[运行设置](pilot/config.json)。

## 三项医学任务各做 30 个划分

在 90 个划分的单人越界组里，4,410 次越界提交全部被拒绝，4,410 轮全部由剩余四家成功完成，其中 504 轮提高尺度后重试。双人越界组的 90 次训练均在第 2 轮按预期停止。正常组在预热后的 22,050 份提交中没有误拒。

范围内更新取反共安排 4,410 次，其中 47 次原本就量化成全零。真正改变的 4,363 份提交均未被范围检查拒绝。三项任务的标签错置组也都完成了训练。实验刻画的是范围检查的能力边界，无法据此断言能抵御所有投毒。

![比较核验、取反、标签错置对前四家分类效果的影响](medical.svg)

图 A 是核验并复核尺度的组减去不检查的组，包含排除第 5 家和必要时重新编码的共同影响。图 B、C 分别为更新取反、训练标签错置相对正常训练的差值。每个点为 30 个配对差值的均值，横线是未作多重比较校正的双侧 95% t 区间。每条区间都包含零，当前结果未显示一致的性能改善或损害，也不能据此断言方法等价。使用[绘图脚本](medical_plot.py)可复现这张图。

## 归档复核

~~~powershell
python -m fedfe audit-client-trials
~~~

该命令无需下载图像，可检查两份归档的客户端分配、每轮接受名单及分母、终止条件、加密会话记录和配对汇总。归档复核不重做训练或证明。医学任务扩展实验可以通过以下命令重跑。

~~~powershell
python -m fedfe client-trials --datasets BreastMNIST PneumoniaMNIST VesselMNIST3D --seeds (101..130) --rounds 50 --workers 3 --out runs/medical30
python -m fedfe audit-client-trials runs/medical30
~~~

扩展实验的三个任务分别覆盖 30 个划分，含五项预实验中同样的前三个种子。两批结果存在重叠，应分开报告。[逐种子记录](medical30/runs.csv)与[压缩后的逐轮日志](medical30/rounds.csv.gz)可供复算。与既有归档对照时，clean、unchecked_1、within_flip 对应早期恶意提交实验，overflow_1 对应复核版轨迹。四组共 720 个准确率及 Macro-F1 数值均与旧记录一致。
