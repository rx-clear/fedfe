# PF-G1 证明生成和验收并行实验

这是 [PF-G1 研究方案](../README.md) 的并行实验。以下命令从仓库根目录运行，原始计时程序的文件摘要保持不变。

## 读结果

| 文件 | 用途 |
|---|---|
| results/summary.csv | 以维度和调度方式分组的 8 行汇总 |
| results/paired.csv | 同一数据集、同一重复序号相对串行基准的逐场比较 |
| results/server_increment.csv | 五个客户端已并行时，服务端也改为并行后的逐场差异 |
| results/latency-zh.svg 与 latency-en.svg | 可供论文排版的中英文矢量图 |
| results/measures/raw.csv | 48 场独立会话的各阶段墙钟时间、CPU 时间与载荷 |
| results/measures/metadata.json 与 warm.csv | 软件环境、脚本摘要、进程池初始化与预热记录 |
| results/checks/cross.csv | 相同字节送入两种验证调度的 10 份判定 |
| results/checks/faults.csv 与 review.csv | 两端并行的 24 场异常处理和 4 个验收后重编码场景 |
| results/checks/training.csv | 三项医学任务各 50 轮，逐轮对比独立明文轨迹 |
| reference/ | 从首轮公开向量独立计算的参考和摘要，以及上一版 PF-G1 串行实验的关键列 |
| results/audit.json | 离线复核结果 |

Python 3.12 只用标准库即可复核。已有文件不会被覆盖。

```sh
python -S research/pf_g1/parallel/check_parallel.py
python -S -m unittest discover -s research/pf_g1/parallel -v
```

复核器按配置、任务、重复编号匹配原始记录，检查程序摘要、反转顺序、会话唯一性、入选人数、结果与载荷、训练和故障处理。根目录的复核命令 python -S research/pf_g1/audit.py 也会逐项核对 SHA256SUMS。归档不含临时会话秘密，也未保存原始加密报文。离线脚本无法重验签名和证明，需重新执行下文实验。

## 从源码复跑

使用 Linux、Python 3.12 和 requirements-matched.txt 中的依赖。为保留计时程序的原始目录结构和源码摘要，在 runs 下新建工作目录，复制三个小脚本并链接仓库配置与后端。命令不会覆盖归档。只测首轮时运行至 `--bench-only` 即可。训练和重编码使用三份公开 NPZ，已有数据可指定 MEDMNIST_ROOT。

~~~sh
set -e
export PYTHONPATH="$PWD"
lab="$PWD/research/pf_g1/parallel"
mkdir -p runs
out=$(mktemp -d "$PWD/runs/pf-g1.XXXXXXXX")
cp "$lab/bench_parallel.py" "$lab/pf_parallel.py" "$lab/pf_workers.py" "$out/"
ln -s "$PWD/configs" "$PWD/fedfe" "$out/"
(cd "$out" && python bench_parallel.py measures)
python "$lab/check_parallel.py" "$out" --bench-only
python -m fedfe prepare --datasets BreastMNIST PneumoniaMNIST VesselMNIST3D
python "$lab/regression_parallel.py" "$out/checks"
python "$lab/check_parallel.py" "$out" --export
python "$lab/compare_server.py" "$out"
python "$lab/plot_parallel.py" "$out"
echo "$out"
~~~

每次生成独立会话，标识和耗时会变化。请保留源文件的换行符。

## 实验设计

五家客户端，分块宽度 32，闭区间 [−31, 31]，至少四家通过验收后冻结，至少三份有效响应才能恢复。每次聚合使用独立的秘密和尝试标识。脚本复用仓库的 block_proof.prove、block_proof.verify、NativePublic 和聚合输出解码接口。验签和恢复均由本地协调程序执行，判定的汇总保持客户端编号顺序。验收完成后才进入重编码决策、冻结、响应和两行密钥校验。

| schedule | 证明生成 | 证明验收 |
|---|---|---|
| serial | 主进程顺序生成 | 主进程顺序验证 |
| clients | 五个模拟客户端分别生成 | 主进程顺序验证 |
| server | 主进程顺序生成 | 五个验证进程分别验证 |
| both | 五个模拟客户端分别生成 | 五个验证进程分别验证 |

四种方式按数据集分组，每项重复两次，第二次的组内顺序为第一次的逆序。组间没有并行计时。十个进程启动一次，五个专用客户端进程与五个专用验证进程分开。两个阶段按次序执行，同一阶段最多五个工作进程处理证明。串行组不向进程池提交任务。两个预热样本单列。测量包括工作分发、公开语句的序列化与解码、跨进程通信、每次尝试的签名、证明、密封份额、恢复与聚合解码。排除进程初始化、长期身份准备、训练、网络、预热与参考值核对。

pf_parallel.py 保留串行原型作为默认执行路径。传入 pf_workers.Workers 上下文和 schedule 后启用并行。验证进程只接收本地登记的公开语句、密文和证明。客户端工作进程只处理各自输入。协调程序仍持有模拟参与方的全部状态，进程拆分不构成安全隔离。故障注入接口只用于本地回归测试。

## 如何解释数值

- median_ms 是每组六次观测的中位数，low_ms 和 high_ms 是观测范围。各阶段分别取中位数，和可能不等于整轮中位数。
- paired_median_speedup 是先按数据集和重复序号计算串行耗时除以目标耗时，再取六个比值的中位数。paired_median_reduction_pct 同样先逐对计算降幅。两个中位时间的商一般不同。
- estimated_startup_rounds 只适用于两端并行。用本机一次启动时间除以每对节省毫秒数的中位数，再向上取整。预热轮不计入该估算。实际部署由每台机器的初始化、队列和网络决定。
- cpu_ms 只计主进程。worker_task_cpu_ms 是各子任务内计时的总和，不含完整的工作进程管理和序列化。approx_cpu_ms 为两者相加后取中位数，只能辅助判断并行带来的 CPU 成本。
- vector_B、proof_B、sealed_B 分别是五份密文、证明和首次密封份额的合计。未计签名、控制消息、转发或 TLS。五家并行没有压缩证明。
- 单一主机和同一组公开输入的重复测量不足以推断跨机性能、一般化收益或密码学安全等价。实验没有提前释放聚合结果，也没有跳过验证。四个场景里的无效证明在签名前构造，仅限测试。

## 相关研究

- [RoFL](https://arxiv.org/abs/2107.03311) 讨论加密更新上的范数检查和验证开销。这里按客户端分发同轮任务，保留本轮验收后再释放的次序。
- [ACORN，USENIX Security 2023](https://www.usenix.org/conference/usenixsecurity23/presentation/bell) 讨论安全聚合的输入有效性约束。实验没有复现其协议或使用其论文数据作为性能对照。
