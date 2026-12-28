# 训练前掉线与重试

[返回实验总览](../README.md)

**FedFE (Ours)** 在原始记录中标为 `Dynamic5`。本页的掉线与重试实验采用明文模拟，FedFE 使用动态范围检查，关闭客户端裁剪。

每个种子生成一张 5 客户端的可用性表，FedAvg、FedProx、FedRep 和 FedFE (Ours) 共用。默认测试每家独立掉线概率 0%、10%、20%、30%、40% 和 50%。一次联系中，至少 4 家在线才更新。这里的 50 次联系机会包含未更新的轮次。

提交已通过验收、冻结名单后再掉线的情况见[真实 TLS 加密恢复实验](DROPOUT_GRID.md)。

## 训练前掉线

在仓库根目录试跑一个数据集。对照组需要保留 0% 设置。

```sh
python -m fedfe prepare --datasets BreastMNIST
python -m fedfe dropout --datasets BreastMNIST --seeds 101 102 --rates 0 20 --workers 1 --out runs/dropout-demo
python -m fedfe audit-dropout runs/dropout-demo --datasets BreastMNIST
```

查看 [方法对照表](../results/paper/dropout.csv)（[原始汇总](../results/dropout/summary.csv)）、[配对差值](../results/dropout/paired.csv) 和 [不同最低人数下的通信预算](../results/dropout/schedule.csv)。预算表中的最低人数为分析用的假设值，默认训练使用 4 家。

每次联系后的准确率、首次达标以及上下行模型载荷见[随机掉线下的收敛实验](CONVERGENCE.md)。该实验复用 0% 到 50% 的在线名单，并增加 60% 一档。

要比较四种方法各自成功更新 50 次后的表现，见[固定成功更新次数的公平性实验](FIXED_UPDATES.md)。该实验在 20% 和 40% 掉线率下逐种子配对，沿用上面的在线名单。

## 重试实验

[重试结果](../results/retry/summary.csv)仅包含 FedFE (Ours)。固定每家掉线概率为 20%，对同一轨迹分别记录第 50 次联系和第 50 次成功更新的指标。以下命令复用上面的掉线对照。

```sh
python -m fedfe retry --datasets BreastMNIST --seeds 101 102 --workers 1 --out runs/retry-demo
python -m fedfe audit-retry runs/retry-demo --main runs/dropout-demo
```

重跑已发布的六数据集实验时先执行 `python -m fedfe prepare --all`。训练和重试均使用默认种子 101 至 110。

```sh
python -m fedfe dropout --out runs/dropout
python -m fedfe audit-dropout runs/dropout
python -m fedfe retry --out runs/retry
python -m fedfe audit-retry runs/retry --main runs/dropout
```

若研究验收之后的断线、静默或缓存丢失，请使用 [TLS 恢复实验](RECOVERY.md)。
