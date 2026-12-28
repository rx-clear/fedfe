# 目录迁移和旧命令

本次整理基于 [3f97ca0](https://github.com/rx-clear/fedfe/tree/3f97ca02780f4f37c46f04cbd98623a93c97d191)。以下命令都在仓库根目录运行。首次使用先按 [总览](../README.md) 安装依赖。

## 命令映射

| 原先的脚本 | 现在的命令 |
|---|---|
| `prepare.py`、`source.py` | `python -m fedfe prepare`、`python -m fedfe source` |
| `train_dynamic.py`、`train_fixed.py` | `python -m fedfe dynamic`、`python -m fedfe fixed` |
| `compare.py`、`analysis_compare.py` | `python -m fedfe baselines`、`python -m fedfe audit-baselines` |
| `droptrain.py`、`dropaudit.py` | `python -m fedfe dropout`、`python -m fedfe audit-dropout` |
| `drop_retry.py`、`retryaudit.py` | `python -m fedfe retry`、`python -m fedfe audit-retry` |
| `fixture.py`、`bench.py` | `python -m fedfe fixtures`、`python -m fedfe recovery` |
| `verify.py`、`analyse.py` | `python -m fedfe verify`、`python -m fedfe analyse` |
| `run.py`、`reproduce.py`、`report.py` | `python -m fedfe legacy`、`python -m fedfe reproduce`、`python -m fedfe report` |
| `block_proof.py` | `python -m fedfe.crypto.block_proof` |
| `python -m unittest test_model` | `python -m unittest tests.test_model` |

`python run.py compare` 和 `python -m fedfe legacy compare` 都运行 WDBC 和 Digits 对照。`legacy` 作为子命令只选择这一组实验，新运行的量化方法默认动态选档、关闭裁剪。复现历史裁剪时显式追加 `--quantization legacy`。`python -m fedfe reproduce` 已锁定历史设置。详见 [量化实验模式](RANGE.md#量化实验模式)。六数据集的基线对照使用 `python -m fedfe baselines`。

需要继续调用原脚本名时，运行一次 `python -m fedfe compat`。它在本地生成启动脚本和测试入口，遇到同名自定义文件会停止，生成的文件已列入忽略规则。兼容范围为命令行。Python 调用方请改用包导入，例如 `from fedfe.range_check.policy import encode`。旧命令中显式传入的相对路径仍以当前工作目录为准。

## 已发布的结果

| 原位置 | 新位置 |
|---|---|
| 原六数据集实验包中的 `results/` | [results/dynamic](../results/dynamic/) |
| `fixed_results/`、`reference/` | [results/fixed](../results/fixed/) · [results/reference](../results/reference/) |
| `benchmark/` | [results/baselines](../results/baselines/) |
| `dropping/`、`retry/` | [results/dropout](../results/dropout/) · [results/retry](../results/retry/) |
| `measured/` | [results/recovery](../results/recovery/) |
| 原仓库的 `results/`、`local_runs/` | [results/legacy](../results/legacy/) · [results/local_runs](../results/local_runs/) |

历史记录里的输出参数保留运行当时的值。六数据集动态实验记录包含 360 次训练、18,000 轮统计和客户端样本计数。原始图片仍需单独准备。

`python -m fedfe audit` 依次运行范围、基线、掉线、重试、恢复、[并行验收](VERIFICATION.md)、[验证可扩展性](SCALING.md)、[多客户端加密训练](MULTICLIENT.md)、[目录通信对照](DIRECTORY.md)、[计算耗时对照](COMPUTE.md)、[客户端规模与验证进程数](WORKER_GRID.md)、[验收后掉线恢复](DROPOUT_GRID.md)、[随机掉线收敛](CONVERGENCE.md)和[固定成功更新次数](FIXED_UPDATES.md)复核。涉及写入的历史分析命令默认使用临时副本。显式传入自建运行目录时，部分分析命令会在该目录更新统计文件。原始实验的 HTML 报告可用 `python -m fedfe report` 重新生成，默认写在 `runs/report/`。

## 后端与配置

默认直接使用仓库中的包。训练和 TLS 入口按 [backend.json](../configs/backend.json) 核对源码。其上游版本为 [aca08a3](https://github.com/rx-clear/fedfe/tree/aca08a3214123863c5922bbf8f9728924c8b81e5)。包内版本调整了导入路径和量化流程，分别保存包内代码与上游原始文件的 SHA-256。修改受检查模块时，应先审查改动并验证实验，再同步清单中的包内摘要。摘要按 LF 换行计算。

只有需要复现原始平铺版本时才设置 `FEDFE_ROOT` 指向该版本目录。可先运行 `python -m fedfe source` 核验或补齐外部文件。不要把它设置为数据或输出目录。若指向当前仓库根目录，仍使用包内模块。
