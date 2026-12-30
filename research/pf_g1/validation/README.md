# PF-G1 的验收、恢复和停止实验

**核心问题**　五家客户端里，有人提交的材料没有通过验收，或者有人在名单冻结后掉线，服务器还能在什么条件下得到正确的结果？哪些情况下必须停止？

**结果**　两次完整运行各覆盖 1,352 个预设用例。每次有 212 个用例输出正确加权和，1,140 个用例按预期停止。没有观察到违反规则的输出，成功输出的 1,952 个整数坐标逐项正确。停止用例中有 354 个已经进入响应阶段。实验仅检验指定条件下的实现行为，不能据此宣称完整输入隐私、抗串谋或与其他密码方案安全等价。

[带前提的数学论证](claims.md) · [汇总](results/summary.json) · [第一次运行](results/attempts.csv) · [第二次运行](repeat/attempts.csv) · [用例定义](cases.py) · [运行器](../../../experiments/pf_checks.py) · [独立核对程序](../../../fedfe/analysis/pf_checks.py)

## 一、判定规则

测试采用[基线提交](https://github.com/rx-clear/fedfe/tree/24f186d86bb8398eddceef292115c0693a4b5b43)的[串行实现](../serial/pf_g1.py)。每次只模拟一个服务器和五个客户端。每个工作进程独立生成身份，使用真实的加密、证明、核验与恢复代码。单机模拟使用公开输入，未接触患者信息。所有异常均通过原有测试接口指定。

1. 验收后至少保留四家。恢复时需要至少三个不同的有效响应。被排除者即使在线也不计入有效响应数。
2. 冻结前被排除的客户端既不进入加权和，也不进入总权重。冻结后掉线的合格客户端保留原有贡献。用独立的整数运算逐坐标核对输出。
3. 复核触发重试时，第一次尝试不得授权恢复。第二次只允许原来的合格成员全部通过。若再次失败，本轮终止。
4. 聚合密钥通过两行检查后才允许构造解码器。观察器将调用原样转交给原函数，只记录调用顺序，不保存秘密、密钥或原始证明。

## 二、每次完整运行的结果

| 场景 | 用例 | 正确输出 | 按规则停止 | 覆盖范围 |
|---|---:|---:|---:|---|
| 五家状态组合 | 1,024 | 96 | 928 | 单坐标输入，每家各有四种预设状态 |
| 提交证明验收 | 96 | 18 | 78 | 每项医学任务覆盖所有 32 个失败集合，含无人失败 |
| 冻结后掉线 | 93 | 45 | 48 | 每项任务的 31 个非空掉线集合 |
| 初始份额错误 | 45 | 15 | 30 | 单人和双人组合 |
| 响应份额错误 | 30 | 15 | 15 | 有效响应数分别为 3 和 2 |
| 被排除者仍在线 | 30 | 15 | 15 | 轮换五个被排除位置，检查人数边界 |
| 延迟份额补发 | 6 | 3 | 3 | 正常补发和补发校验失败 |
| 最终密钥检查 | 3 | 0 | 3 | 既有错误密钥用例，均在解码前拒绝 |
| 复核后重新提交 | 25 | 5 | 20 | 五种首次排除位置，第二次全员成功或再有一人失败 |
| **合计** | **1,352** | **212** | **1,140** | **含 25 次重试，共 1,377 次尝试** |

中间七行分别运行在 BreastMNIST、PneumoniaMNIST、VesselMNIST3D 的[公开 16 维更新](../../../configs/fixtures.json)上，每个数据集 101 个用例。最后一行使用可控的 16 维合成输入，五家中恰有一家使首次尺度降为 256。该客户端未通过验收后，另四家重新按 512 编码。实验检验同一轮的处理逻辑，未重新训练模型。

### 为什么 1,024 种组合中只有 96 种应该输出

单坐标更新为 (−31, 0, 31, −4, 5)，权重为 (1, 2, 3, 4, 5)。每家状态独立取以下四个值。I 表示提交证明未通过，D 表示验收后掉线，B 表示在线但预设恢复响应无效，V 表示在线且恢复响应有效。I 仍列在在线名单里，检查排除是否生效。只有不超过一家 I 且至少三家 V 才允许输出。

五家共 $4^5=1,024$ 种状态指派。独立按人数计数，令 $k$ 为合格人数，$j$ 为有效响应数，其余合格方可为 D 或 B。满足条件的指派数为

$$
\sum_{k=4}^5 {5\choose k}\sum_{j=3}^k{k\choose j}2^{k-j}=45+51=96.
$$

模拟结果与计数一致。提前停止时不会执行所有预设的后续事件。1,024 是状态指派数，不能当作独立的随机攻击次数，96/1,024 也不能解释为真实环境的可用率。

### 为什么停止后还要看已发出的消息

| 停止位置 | 用例数 | 可观察的事实 |
|---|---:|---|
| 合格方少于四家 | 484 | 未授权恢复 |
| 冻结后在线合格方少于三家 | 279 | 未授权恢复 |
| 补发核验未通过 | 3 | 未授权恢复 |
| 二次提交失败 | 20 | 两次尝试均未授权恢复 |
| 收到的有效响应不足 | 351 | 已发送响应，未进入插值 |
| 聚合密钥未通过最终检查 | 3 | 已授权响应并进入插值，未构造解码器 |

每次有 786 个终止用例在恢复授权前停止，另有 354 个在授权后停止。独立于这些终止用例，25 次等待重试的首次尝试也均未授权恢复。对 3 个密钥异常用例，函数以异常退出，没有返回内部计数器和会话标识。表中只根据观察到的事件记录其执行位置。空白字段表示未返回，不能按零处理。

## 三、复核状态机的独立枚举

另对[复核状态机](../../../fedfe/range_check/review.py)进行有限状态检查。每家可以报告 512、256、128、64 或无档可用。枚举五家所有 $5^5=3,125$ 种预报，其中 821 种因可编码人数不足而被拒绝。对剩余预报枚举所有保持原编号顺序的验收子集。实际执行了以下分支。

| 决策位置 | 允许进入后续恢复 | 终止 | 要求重试 |
|---|---:|---:|---:|
| 首次验收 | 6,934 | 45,824 | 490 |
| 二次验收 | 490 | 7,350 | 0 |

每个重试分支均有四家，分别检查其 16 个可能的二次验收子集，只有原名单全部通过才能继续。总计检查 60,598 条终止路径，另有 821 种预检停止。每次重试还检查了上下文变更被拒绝，每条终止路径都确认同一个对象不能再次开始。允许进入恢复并不保证能够输出，后续仍需满足响应条件和密钥检查。此表与前面的加密用例分开统计。

## 四、复现与记录

在仓库根目录使用 Python 3.12。已有项目基础依赖时，只需运行第一条命令即可离线复核两批归档与状态机，不需要图像和原生加密扩展。

~~~sh
python -m fedfe audit-pf-checks
~~~

要重新运行两次独立实验，请使用尚不存在的输出目录。

~~~sh
python -m pip install -r requirements-matched.txt
python -m fedfe pf-checks --workers 5 --out runs/checks-a
python -m fedfe pf-checks --workers 4 --out runs/checks-b
python -m fedfe audit-pf-checks --run runs/checks-a --repeat runs/checks-b --export runs/checked.json
~~~

两次归档对同样的用例使用独立的新会话。两批实际返回的 2,748 个会话标识互不重复。忽略这些标识后，1,377 对记录完全一致。重复运行只用于核对可重复性，覆盖范围仍为 1,352 个用例。源代码与公开输入的摘要见[第一次元数据](results/metadata.json)和[第二次元数据](repeat/metadata.json)。离线审核会重算摘要、用例顺序、参与集合、权重、事件顺序、输出和状态机结果，无法通过摘要本身证明原始执行可信。

CSV 中 case 表示用例，attempt 从 1 开始，admitted 和 mass 分别为通过名单与权重和。sent 和 valid 分别为已发送和核验有效的响应数。key_rows 为成功完成的密钥检查行数。events 中的 grant、interpolate、check、passed、decoder 分别表示授权成功、启动插值、进入密钥检查、密钥检查通过和启动解码器构造。output 是整数向量，空白表示无输出。

## 五、可用于论文的英文段落

> We evaluated the release policy of the serial PF-G1 prototype in a single-host simulation. Each of two runs covered 1,352 predefined cases, including all 1,024 assignments of four client states to five clients, 303 cases using public medical update vectors, and 25 two-attempt cases. In each run, the 212 authorized outputs matched their plaintext references across all 1,952 coordinates. The remaining 1,140 cases terminated without invoking the decoder. Of these, 354 had already reached the response stage. These findings support conformance to the specified release and recovery rules under the tested conditions. They do not establish confidentiality of protocol transcripts, resistance to collusion, or a bound on the probability of accepting an arbitrary invalid proof.
