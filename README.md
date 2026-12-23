# 联邦学习实验 · 分块范围验证版

保留上一版项目的个性化训练、FedAvg 和 FedProx 对照、分块范围证明、密钥份额校验、双行验钥以及门限恢复。独立运行此工程，所有轮次都不计算参考方向，不生成或验证方向证明。上一轮签名记录只用于核对轮次、模型及签名连续性。

## 先看结果

打开 results/report.html 即可查看本次实验。两个数据集采用各自相同的 30 组数据划分，目录中的 8 种正常训练和 5 种越界实验包含重复的对照，不把它们相加当成独立样本数。

| 想了解什么 | 文件 | 观察指标 |
|---|---|---|
| 正常训练效果 | 末尾为 compare 的目录中 summary.csv | accuracy_mean、macro_f1_mean、completed。结果数值 0.96 表示 96% |
| 越界者是否仍参与 | 末尾为 robust 的目录中 rounds.csv | range_reject_ids 为被拒编号，included_ids 为实际纳入编号，committed_weight 为本轮分母 |
| 验收本身的影响 | results/analysis/paired_range.csv | 同一随机种子下，有验收减无验收。delta_pp 的单位是百分点。final_control_sites_accuracy 只计算前四家的测试样本 |
| 证明开销 | 末尾为 blocks 的目录中 block_summary.csv | proof_bytes 和 ciphertext_bytes 分开记录，只比较本实现 |
| 两轮解密正确性 | 末尾为 crypto 的目录中 crypto_rounds.csv 和 crypto_coordinates.csv | effective_weights、responders、abs_error |
| 报告取自哪些运行 | results/analysis/audit.json | 对应原始目录和数据核对项 |

personal_q 是当前主方案，personal_unchecked 是完全相同的量化模型关闭接收端范围检查的对照。后者仅用于明文模拟。两者的诚实客户端都先执行量化与裁剪。global_q 做全局量化训练，越界实验中只向共享分类矩阵 H 注入异常，并对 H 做范围检查。

## 本地运行

解压后在 PyCharm 打开含 run.py 的文件夹，选择原有 Python 3.12 环境。依赖与上一版一致。需要重新安装时运行 `python -m pip install -r requirements.txt`。不依赖显卡或额外数据下载。命令直接在 PyCharm 终端运行。

| 目标 | 命令 |
|---|---|
| 快速跑 1 组正常与越界训练 | `python run.py robust --dataset WDBC --rounds 5 --seeds 11` |
| 正常训练的 8 组对照 | `python run.py compare --seeds extra` |
| 只测越界和正常对照 | `python run.py robust --seeds extra` |
| 验证两家越界时按人数门槛停止 | `python run.py robust --dataset WDBC --seeds 11 --rounds 5 --bad-clients 4,5` |
| 分块证明检查 | `python run.py check` |
| 运行两轮加密演示 | `python run.py crypto` |
| 训练单元测试 | `python -m unittest -v test_training` |
| 只重跑训练 | `python reproduce.py --part training` |
| 只重跑密码实验 | `python reproduce.py --part proofs` |
| 从头复现四项实验并生成新报告 | `python reproduce.py --part all` |
| 用已有四项结果再次生成报告 | `python report.py` |

run.py 在 results 目录生成新子目录。report.py 从其中选择符合固定参数且有 FINISHED.txt 的各项最新结果。reproduce.py 会在 local_runs 另建独立目录，选择 all 会在新目录生成可独立阅读的报告。密码实验需要较多时间。随机会话、密钥、摘要和计时会变化。若表格程序锁定输出 CSV，请先关闭对应表格。

## 实验口径

- 训练使用 scikit-learn 自带 WDBC 和 8×8 Digits。20% 分层测试，剩余样本保留 10% 以复现旧划分，参与训练的样本总数分别为 409 和 1,293。按类别采用 Dirichlet 浓度 0.5 分为 5 家，每家至少 25 条训练样本。WDBC 由各家独立拟合标准化器，Digits 除以 16。
- 随机种子 101 到 130，目标 50 轮。16 单元 tanh 隐层，个性化组只共享分类权重 H。每轮以 0.15 更新分类层 3 步，以 0.10 更新特征层 1 步。FedAvg 和 FedProx 聚合全部参数，本地全批量 SGD 跑 3 轮，学习率 0.1，FedProx 系数 0.1。各方法的准确率差异不能都归因于范围验证。
- 量化系数 512，整数闭区间 [−31,31]。robust 默认只测试正常和单家越界。从第 2 轮起第 5 家把第一个量化坐标改为 32。全员正常时也从第 2 轮开始统计拒绝率。诚实客户端在提交前裁剪，故正常误拒为零属于预期。检查组仅聚合通过者，权重取训练样本数，合格者少于 4 家则停止。范围内的取反和标签扰动不能依靠范围检查识别。
- 明文训练模拟按数值执行检查。密码实验单独使用 WDBC、IID、种子 11，模拟五客户端和一台服务器。第 2 轮第 5 家在签名前更改分块证明的一位，验证其签名和密钥份额仍合法，分块证明失败。第 4 家在入选后离线，已登记的加密恢复份额发生一次补发。1 至 3 号响应者恢复聚合所需的材料。对照包含 4 号、排除 5 号的明文加权和逐坐标核对。验收门槛 4 和恢复门限 3 用途不同。
- 分块表选择第 2 轮第 1 家 16 维共享更新，每组 3 次，轮换顺序。计量不含密钥份额、签名及传输开销。共享环境中有任务并行，时间只供调试。此项目用于单进程功能验证，不提供网络实测、完整形式化安全证明或生产部署保证。

## 论文中的表述

建议把核心实验问题写成“当部分提交未通过范围或一致性检查时，能否对其余合格客户端完成正确的加权聚合”。将数值越界、证明不合法、验收后离线分开描述。沿用的模型、密码构造和证明思想仍按原论文引用。分块的节省量来自本工程内部三种编码的同条件测量。
