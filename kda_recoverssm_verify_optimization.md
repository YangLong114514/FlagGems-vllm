# KDA RecoverSSM Verify 优化记录

第 1–7 节记录 NVIDIA H800 上的历史实验，基线为 vLLM 0.34.0 Triton kernel，输入为 BF16 activation 和 FP32 checkpoint state。第 3 节的生产性能表最后更新于原分支 `feat/kda-recoverssm-verify` 的 `d6c8e1a`，对应当前分支 rebase 后的 `209e5c7`。第 8 节记录多平台测试基线。第 9 节记录昇腾独立后端（`6cfd3f5`）、切换到昇腾 native 基线（`99d8b5b`）和 Ascend910B4-1 上的 persistent kernel 实测（`f188929`）。

## 1. 算子特征与优化约束

kernel 按 `(V tile, request, head)` 并行，在每个 program 内沿 speculative window 串行更新 `[BV, K]` state。生产 Shape 固定 `K=V=128`，窗口长度分别为：

- Q2：`SPEC_QUERY_LEN=2`，对应 MTP-1。
- Q4：`SPEC_QUERY_LEN=4`，对应 spec-3。
- Q8：`SPEC_QUERY_LEN=8`，对应最大 8 token 验证窗口。

每个 token 需要完成 state decay、`state @ k`、rank-1 state update 和 `state @ q`。Q8 的串行依赖最明显，因此减少窗口循环内的冗余工作更容易产生收益。

优化时必须同时检查寄存器、spill 和目标执行模式。降低指令数不一定降低延迟：寄存器增加可能降低 occupancy，而 eager autotune 选出的配置不一定适合 CUDA Graph。

## 2. 已保留的优化

### 2.1 Q8 的 `dt_bias` 循环外提

原实现为每个 `(request, head, V tile)` program 在每个 token 上重复加载相同的 `dt_bias[K]`。Q8 路径现在只在进入 token 循环前加载一次，Q2/Q4 保留原路径。

代码位置：`src/flaggems_vllm/ops/kda_recoverssm_verify.py` 中 `SPEC_QUERY_LEN == 8` 的编译期分支。

固定候选配置并经过完整生产 benchmark 验证后的效果：

| 模式 | 修改前 Gems 延迟 | 修改后 Gems 延迟 | 延迟改善 | SpeedUp 变化 |
| --- | ---: | ---: | ---: | ---: |
| Kernel | 124.576 µs | 122.688 µs | 1.5% | 0.900 → 0.915 |
| CUDA Graph | 57.963 µs | 56.463 µs | 2.6% | 1.021 → 1.048 |

该改动的 Q8 编译结果没有 register spill。功能测试 92 项全部通过，包括 ragged window、NULL checkpoint、BF16/FP16 activation 和 FP32/BF16 state 组合。

没有全局外提的原因：

- Q4 固定配置下寄存器从 64 增至 79，延迟回退约 4%。
- Q2 固定配置下虽有约 2%–3% 收益，但完整 eager autotune 会误选 BV16，导致 CUDA Graph 性能回退。因此最终只保留收益稳定的 Q8 路径。

### 2.2 token 有效性改用标量控制流

原实现为窗口内每个 token 执行 masked load、完整 recurrent 计算、masked store 和 `tl.where`，即使 `token_offset >= query_len` 也不会跳过计算。现在保留 `tl.static_range` 静态展开，但用 `if token_offset < query_len` 包围整个 token body：

- 满窗口生产路径不再需要 `token_valid` 对每次加载和存储进行谓词控制，也不再执行 state 选择。
- ragged window 直接跳过剩余 token，不再执行无效 recurrent 计算。
- 不使用已经验证会变慢的动态 token 循环。

固定配置的 CUDA Graph 对照结果：

| Shape | 修改前 | 修改后 | 延迟改善 |
| --- | ---: | ---: | ---: |
| Q2, B32 | 15.436 µs | 14.432 µs | 6.5% |
| Q2, B256 | 113.035 µs | 104.701 µs | 7.4% |
| Q4, B128 | 123.734 µs | 122.148 µs | 1.3% |
| Q8, B32 | 56.009 µs | 49.787 µs | 11.1% |

完整 autotune 和生产 benchmark 中，CUDA Graph 的 10 组生产 Shape 全部提升 5.8%–19.6%，Kernel 模式也全部提升。Q8 固定配置的编译结果从 116 降至 104 registers/thread，无 spill。92 项功能测试全部通过，覆盖 ragged window 和 NULL checkpoint。

### 2.3 Q4/Q8 精确 tile 消除边界掩码

生产 Shape 满足 `K=BK=128`、`V=128`，并且所有 BV 候选都整除 V，因此 K/V 边界掩码恒为真。Q4/Q8 在该条件下将 `mask_k`、`mask_v` 和 `mask_state` 折叠为常量 `True`，删除实际加载和存储的边界判断。Q2 以及非规则维度仍保留 masked general path。

完整 autotune 和生产 benchmark 的 CUDA Graph 效果：

| Shape | 修改前 | 修改后 | 延迟改善 |
| --- | ---: | ---: | ---: |
| Q4, B32 | 26.066 µs | 24.955 µs | 4.3% |
| Q4, B128 | 102.060 µs | 97.507 µs | 4.5% |
| Q4, TP1 B16 | 102.108 µs | 97.621 µs | 4.4% |
| Q8, B32 | 50.123 µs | 48.651 µs | 2.9% |

Q2 的临时无掩码变体回退约 3%–5%，因此没有启用。除 92 项功能测试外，还使用 Q4、`head_dim=96` 的 ragged 输入验证了 masked fallback，结果与 vLLM 一致。

### 2.4 V 方向 tiling 与 autotune

当前 kernel 通过 `BV`、`num_warps`、`num_stages` 调节 state tile、并行度和寄存器占用，配置位于 `src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml`。vLLM 基线固定 `BV=32, num_warps=4, num_stages=2`，FlagGems 按 `(K, V, SPEC_QUERY_LEN, WORKLOAD_BUCKET)` 及输入 dtype 选择配置。`WORKLOAD_BUCKET=next_power_of_2(batch × heads)`，用于避免同一窗口的不同并行规模被迫复用首个 Shape 的配置。

更大的 BV 可以减少不同 V tile 对 `q/k/raw_g` 的重复加载和归一化计算，但并非越大越好。guarded token 改动前的 BV128 编译结果曾达到 255 registers/thread，occupancy 和性能明显下降；改动后的最优配置会随 kernel 和并行规模改变，不能为同一 window 类别假定永久固定的配置。调优的目标应是目标执行模式的实际延迟，而不是单纯减少 CTA 或重复指令。

### 2.5 真实布局、启动开销与配置稳定性

已按 vLLM 0.34.0 的实际调用补齐 packed QKV view、二维状态索引表的第一列和预分配 `out`，并在 B256 额外测试打散的 checkpoint slot。测量结果：

| Shape/布局 | Native eager | Gems eager | Eager SpeedUp | Native Graph | Gems Graph |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q2/B32，原布局 | 66.69 µs | 80.32 µs | 0.830 | 15.01 µs | 14.47 µs |
| Q2/B32，完整真实布局 | 63.71 µs | 75.94 µs | 0.839 | 15.42 µs | 14.54 µs |
| Q2/B256，完整真实布局 | 165.22 µs | 168.42 µs | 0.981 | 115.83 µs | 104.93 µs |
| Q2/B256，真实布局并打散 slot | 164.45 µs | 166.85 µs | 0.986 | 115.59 µs | 104.35 µs |
| Q8/B32，完整真实布局 | 106.30 µs | 103.14 µs | 1.031 | 58.03 µs | 41.45 µs |

packed QKV、列索引和 slot 顺序对 Graph 设备延迟没有明显负面影响。预分配 `out` 使 Q2/B32 的 Gems eager 延迟下降约 4.4 µs，但仍未达到 0.9。真实布局下 native/Gems 主机提交中位数约为 45.69/59.10 µs，Gems 仍多约 13.4 µs，因此剩余 eager 差距主要在公共 `LibEntry` 路径。按当前设计要求，没有恢复已经移除的 fast-launch。

Q8 同轮比较全部 9 组候选后，BV32/2 warps/1 stage 以约 41.5 µs 明确优于其他候选；三个独立空缓存进程均选择该配置，Graph 延迟为 41.135、41.140、41.133 µs，不需要额外的 Q8 配置分桶。

Q2 分桶前的首次调优顺序实验：

| 首次调优 Shape | 选中配置 | B32 Graph | B128 Graph | B256 Graph |
| --- | --- | ---: | ---: | ---: |
| B32 | BV64/8 warps/2 stages | 14.110 µs | 55.840 µs | 104.985 µs |
| B256 | BV128/8 warps/1 stage | 14.624 µs | 55.524 µs | 101.392 µs |

不同规模确实需要不同配置，因此保留 workload 分桶，使各桶独立调优，避免 B256 的收益以 B32 回退为代价。完整生产 benchmark 中，分桶后的 Graph 延迟变化为：

- Q2/B256：104.888 → 101.551 µs，改善 3.2%。
- Q4/B128：97.507 → 91.930 µs，改善 5.7%。
- Q4/TP1/B16：97.621 → 91.806 µs，改善 6.0%。
- Q8/B32：48.651 → 41.500 µs，改善 14.7%，与固定最佳配置及三轮稳定性结果一致。
- Q2/B32 和 Q4/B32：分别为 14.108、24.843 µs，基本持平。

92 项功能测试通过。仅应用分桶时，Kernel 模式两轮复测中 Q2/B256 SpeedUp 为 0.999/1.000，Q8 为 1.017/1.000；小 batch eager 仍有波动，Q2/B32 为 0.820/0.825，Q4/B32 为 0.890/0.883。对应 Graph 没有回退，该现象促成了第 2.6 节的主机提交优化。

### 2.6 已回退的主机启动试验

针对 Q2/Q4 小 batch 的 eager 门槛，NCU 显示设备端已经领先：Q2/B32 的 native/Gems kernel 为 24.67/22.14 µs，Q4/B32 为 43.07/34.98 µs，均无 spill。cProfile 确认额外开销集中在 `LibEntry` 的参数归类、特化键和启动封装。

曾试验公共 `LibEntry` Python 优化以及算子内 `_TUNED_CONFIGS + JITFunction` 配置复用，均能降低 eager 延迟；但每次直接经过 `LibTuner + JITFunction` 的方案会因重复查询配置而超过 1.5 ms。考虑公共组件审核和算子启动路径的设计要求，这些启动改动均未保留：

- `src/flaggems_vllm/utils/libentry.py` 恢复原实现。
- `kda_recoverssm_verify.py` 删除 `_TUNED_CONFIGS` 和 JIT 绕行，每次调用统一经过原有 `libentry/libtuner`。
- 删除仅为 JIT 配置复用增加的 stream/lower_bound 回归测试，恢复原有 92 项测试。

当前交付不包含 fast-launch、直接 `CudaLauncher`、调优配置缓存或标准 JIT 绕行。上述启动试验的性能仅作为历史记录，不计入第 3 节的当前性能。

回退后曾用旧固定 5/25 口径验证：92 项功能测试通过；Graph 保持设备端收益，而 Q2/B32、Q4/B32 的 eager wrapper 重新低于 0.9。这确认启动试验的收益来自主机路径。当前 benchmark 已删除该自定义计时，统一使用仓库基类；通用 Kernel/Graph 结果见第 3 节，不能与旧 eager wrapper 数值直接比较。

## 3. H800 生产 Shape 性能（`209e5c7`）

SpeedUp 定义为 `vLLM latency / FlagGems latency`，数值越大越好。当前 benchmark 不再自定义统计口径：Kernel 由通用 `Benchmark.get_latency()` 调用 `triton.testing.do_bench`，使用 `Config.warm_up/Config.repetition` 并返回 median；CUDA Graph 由同一基类调用 `do_bench_cudagraph`。下表命令分别为 `--iter 1 --warmup 1` 和 `--iter 100 --warmup 1`，延迟单位为 ms。旧固定 5 warmup/25 device-event 的数据仅作历史记录，不与本表直接比较。

| Case | Kernel vLLM | Kernel Gems | Kernel SpeedUp | Graph vLLM | Graph Gems | Graph SpeedUp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| k3_tp8_mtp1_bs32 | 0.027904 | 0.024896 | 1.121 | 0.015030 | 0.014345 | 1.048 |
| k3_tp8_mtp1_bs128 | 0.071152 | 0.063808 | 1.115 | 0.063542 | 0.055640 | 1.142 |
| k3_tp8_mtp1_bs256 | 0.125600 | 0.109152 | 1.151 | 0.116621 | 0.100240 | 1.163 |
| k3_tp8_spec3_bs32 | 0.044224 | 0.035680 | 1.239 | 0.029132 | 0.024699 | 1.179 |
| k3_tp8_spec3_bs128 | 0.138496 | 0.100512 | 1.378 | 0.128520 | 0.091408 | 1.406 |
| k3_tp8_win8_bs32 | 0.076624 | 0.061248 | 1.251 | 0.057600 | 0.041139 | 1.400 |
| k3_tp4_mtp1_bs64 | 0.073008 | 0.064000 | 1.141 | 0.064611 | 0.055763 | 1.159 |
| k3_tp2_mtp1_bs64 | 0.126608 | 0.110144 | 1.149 | 0.117333 | 0.101465 | 1.156 |
| k3_tp1_mtp1_bs8 | 0.046464 | 0.039504 | 1.176 | 0.038134 | 0.031301 | 1.218 |
| k3_tp1_spec3_bs16 | 0.137488 | 0.100288 | 1.371 | 0.129336 | 0.091429 | 1.415 |

这张表是该提交在 H800 上相对同机 vLLM 的实测结果。Q8 外提、guarded token、精确 tile 和 workload 分桶的增量分别见第 2.1、2.2、2.3 和 2.5 节。

## 4. NCU profile 与瓶颈评估

使用 NCU 2025.4.1 对十组生产用例分别采集 native 和 Gems 的 full profile。每次只采集一个目标 kernel，排除 autotune、参考实现和其他框架 kernel。NCU 默认 flush cache 并通过多 pass replay 收集指标，因此下表延迟用于硬件瓶颈分析，不与 CUDA Graph 延迟直接混用。数据采集于 workload 分桶和算子内启动优化之前；其中 Q2/B32、Q4/B32 的设备配置与后续 eager 分析一致，其他 Shape 的最终性能以第 3 节为准。

NCU SpeedUp 为 `native NCU duration / Gems NCU duration`。Occupancy 为 achieved occupancy，Registers 单位为 register/thread。

| Case | Native | Gems | NCU SpeedUp | Gems SM | Gems DRAM | Occupancy | Registers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| k3_tp8_mtp1_bs32 | 24.67 µs | 22.14 µs | 1.114 | 48.1% | 35.6% | 33.5% | 80 |
| k3_tp8_mtp1_bs128 | 73.38 µs | 67.04 µs | 1.095 | 62.6% | 48.4% | 35.6% | 80 |
| k3_tp8_mtp1_bs256 | 134.27 µs | 127.49 µs | 1.053 | 67.5% | 50.6% | 36.0% | 80 |
| k3_tp8_spec3_bs32 | 43.07 µs | 34.98 µs | 1.231 | 53.3% | 23.5% | 33.8% | 80 |
| k3_tp8_spec3_bs128 | 150.05 µs | 116.96 µs | 1.283 | 63.6% | 29.3% | 36.0% | 80 |
| k3_tp8_win8_bs32 | 83.01 µs | 73.50 µs | 1.129 | 38.2% | 12.0% | 18.1% | 168 |
| k3_tp4_mtp1_bs64 | 74.08 µs | 67.42 µs | 1.099 | 63.0% | 48.1% | 35.6% | 80 |
| k3_tp2_mtp1_bs64 | 136.00 µs | 126.02 µs | 1.079 | 67.6% | 51.2% | 36.0% | 80 |
| k3_tp1_mtp1_bs8 | 43.46 µs | 37.73 µs | 1.152 | 56.5% | 43.3% | 34.8% | 80 |
| k3_tp1_spec3_bs16 | 149.79 µs | 116.61 µs | 1.285 | 63.7% | 29.3% | 36.0% | 80 |

瓶颈分类：

- Q2：global load 的 long-scoreboard stall 约占 14%–27%，warp reduction 相关的 short-scoreboard stall 约占 14%–17%。大 batch 的 SM、DRAM 和 L2 利用率同时较高，不再是单一资源瓶颈。
- Q4：DRAM 仅约 23%–29%，short-scoreboard stall 约 18%–20%，主要空间在归约和指令调度。当前 80 registers/thread 对应 37.5% 理论 occupancy，没有 spill。
- Q8：当前 NCU 配置为 BV32、2 warps、168 registers/thread，理论/实际 occupancy 仅 18.75%/18.1%。每个 scheduler 平均只有 0.66 个 eligible warp，约 61% 周期没有可发射 warp，no-instruction stall 约 18.5%。DRAM 仅 12%，主要矛盾是低 occupancy、串行 recurrent 依赖和归约延迟。

基于上述数据执行的后续试验结果如下。延迟均为固定配置的 CUDA Graph 延迟，与 NCU replay 延迟口径不同。

| 试验 | 当前延迟 | 试验延迟 | 编译结果 | 结论 |
| --- | ---: | ---: | --- | --- |
| Q8：BV32/2 warps 改 4 warps | 41.06 µs | 48.33 µs | 168 → 95 registers，无 spill | 回退 |
| Q8：`maxnreg=128` | 41.06 µs | 48.39 µs | 168 → 128 registers，无 spill | 回退 |
| Q8：BV64/8 warps | 41.06 µs | 48.57 µs | 80 registers，无 spill | 回退 |
| Q2 B32：`maxnreg=64` | 14.10 µs | 15.22 µs | 64 registers，2 次 spill | 回退 |
| Q2 B256：`maxnreg=64` | 104.81 µs | 105.42 µs | 64 registers，2 次 spill | 回退 |
| Q4 B32：`maxnreg=64` | 24.86 µs | 28.47 µs | 64 registers，14 次 spill | 回退 |
| Q4 B128：`maxnreg=64` | 97.40 µs | 102.97 µs | 64 registers，14 次 spill | 回退 |

提高理论 occupancy 并不等于降低延迟。Q8 的当前 2-warp 实现虽然 occupancy 低，但归约和指令调度更高效；Q2/Q4 的寄存器限制则直接引入 spill，抵消了 occupancy 收益。

随后实现了 Q8 窗口级公式原型：一次求出窗口内所有 correction，再由初始 state 和 correction 组合计算输出，避免逐 token 物化完整中间 state。最佳原型使用 BV32/2 warps，延迟 104.90 µs，而当前为 40.89 µs；需要 16KB shared memory，达到 255 registers/thread 并出现 40 次 spill。TF32 路径的 correction 最大绝对误差约 4.08e-5，也还需要进一步验证。该原型不保留，现有逐 token kernel 继续作为当前最优实现。

原始报告和汇总数据保存在开发机的 `/workspace/kda_ncu_reports/`，包括 20 份 `.ncu-rep`、`summary.csv` 和 `summary.json`。

## 5. 已验证无效并回退的方案

| 方案 | 结果 | 处理 |
| --- | --- | --- |
| 扩容到 36 组 autotune 候选 | 完整生产集没有稳定收益，Graph 多数变化不足约 1% | 回退到 9 组候选 |
| 全局外提 `dt_bias` | Q4 因寄存器增加回退；Q2 受 autotune 配置切换影响出现 Graph 回退 | 仅保留 Q8 |
| `static_range` 改动态 token 循环 | 慢约 6%–22% | 回退 |
| 交换 batch/head 的 CTA 调度顺序 | 基本无收益，部分 Shape 略慢 | 回退 |
| 将两次 state-vector 归约直接替换为 `tl.dot` | 慢约 3–50 倍；IEEE 路径出现大量 spill | 回退 |
| 改写输出代数关系以打破更新后 state 的依赖 | 增加额外归约，慢约 3%–12% | 回退 |
| state 使用 `.cg` 或 activation 使用 `evict_last` | 基本无收益或略慢 | 回退 |
| 使用 BV128 消除跨 V tile 的重复计算 | 原 kernel 达到 255 registers/thread，occupancy 受限，性能下降 | 不作为固定默认配置 |

这些结果说明，后续优化不应只做局部指令替换或盲目扩大 tile。每次试验都应固定一个主要变量，并分别验证 Kernel 和 CUDA Graph。

## 6. 后续优化方向

本轮 NCU 导向的 occupancy 调整和窗口级公式原型均未通过性能验收。后续不应直接重复这些配置；若重新启动 Q8 深度优化，需要能显著降低窗口内 pairwise 计算、布局转换、shared memory 和寄存器开销的新实现，并先解决 TF32 correction 精度，而不是继续扩大现有原型的 tile 或 warps。

在 workload 分桶和公共启动优化达标后，继续实施了建议文档中的剩余 kernel 实验。满窗口特化使用设备端 `query_len == SPEC_QUERY_LEN` 分支，满窗路径去掉逐 token 判断，ragged 沿用原路径。固定配置 Graph 结果：

| Shape | 当前 | 满窗特化 | 寄存器/spill | 结论 |
| --- | ---: | ---: | --- | --- |
| Q4/B32 | 24.291 µs | 25.051 µs | 80 / 0 | 回退 |
| Q4/B128 | 91.452 µs | 97.467 µs | 128 / 0 | 回退 |
| Q8/B32 | 41.450 µs | 41.575 µs | 168 / 0 | 回退 |

双路径静态展开增加了代码开销，去掉逐 token 判断没有形成收益。归约布局检查显示，Q4/Q8 的 state tile 均为 `threadsPerWarp=[1,32]`、`warpsPerCTA=[N,1]`，已经是一条 warp 完成一行 K 维归约。TTGIR 中剩余的 layout conversion 主要服务于输出和 records 存储，不存在需要强制单 warp 行归约来消除的额外通信，因此不再实施该改写。本轮没有新增生产代码改动，第 3 节性能表保持有效。

针对 Q2/B32 eager 偶尔接近 0.89 的边界波动，补充 12 轮配对复测：默认 `out` 的 SpeedUp 为 0.911–0.939，中位数 0.924；预分配 `out` 为 0.907–0.931，中位数 0.919。两种方式的绝对延迟均下降，但预分配没有显著扩大相对余量。默认 `out` 时 native/Gems 主机提交中位数为 48.72/56.43 µs，Gems 仍多约 7.7 µs，而 NCU 设备 kernel 已领先约 2.5 µs，因此波动主要来自主机路径。

分别重试了设备和主机优化：

| 方向 | 当前 | 试验 | 结论 |
| --- | --- | --- | --- |
| Q2/B32，固定 BV64 外提 `dt_bias` | Graph 14.161 µs，eager 69.056 µs | Graph 14.967 µs，eager 69.856 µs | 回退 |
| Q2/B256，固定 BV64 外提 `dt_bias` | Graph 104.818 µs，eager 162.128 µs | Graph 108.869 µs，eager 166.352 µs | 回退 |
| Q2/B32，批量构造 LibEntry 参数字典 | 主机 56.4 µs，eager 72.5 µs | 主机 57.1 µs，eager 72.6 µs | 无稳定收益，回退 |

这些试验均未修改生产代码。在不引入 fast-launch 的前提下，当前公共主机路径已接近本轮可安全兑现的收益上限；第 3 节性能表继续保持有效。

## 7. H800 原实验复现命令

原 H800 实验容器需要把 CUDA compat library 放在 `LD_LIBRARY_PATH` 前面。以下命令使用 GPU 4，并用内存 SQLite 避免持久化调优缓存影响结果。

```bash
export CUDA_VISIBLE_DEVICES=4
export LD_LIBRARY_PATH=/usr/local/cuda/compat:$LD_LIBRARY_PATH

python -m pytest -q tests/test_kda_recoverssm_verify.py

export FLAGGEMS_DB_URL=sqlite:///:memory:
python -m pytest -q -s benchmark/test_kda_recoverssm_verify.py \
  --level core --mode kernel --iter 1 --warmup 1
python -m pytest -q -s benchmark/test_kda_recoverssm_verify.py \
  --level core --mode cudagraph --iter 100 --warmup 1
```

NCU 2025.4.1 已在开发机的工作区本地解压使用，没有修改系统 CUDA 包。现有结论来自功能对拍、编译后的 register/spill 数据、固定配置对照、完整生产 benchmark 和第 4 节的 NCU full profile。

## 8. 多平台精度和性能基线（2026-11-25）

### 8.1 原生实现与缓存布局

沐曦和摩尔曾在测试中使用仓库内复制的 vLLM 0.34.0 kernel（`df10933`、`6cb47ba`、`fa67218`）。`de9b4c9` 移除了这份副本。精度用例和同机 benchmark 共用一个 native 入口。昇腾使用已安装的 `vllm_ascend.ops.triton.kda.recoverssm.kda_recoverssm_verify`，其他平台使用 `vllm.models.kimi_k3.nvidia.ops.recoverssm.kda_recoverssm_verify`。测试按实际函数签名构造输入。[基线实现](baseline/kda_recoverssm_verify.py)

| 已核对的版本 | verify 写入位置及测试处理 |
| --- | --- |
| vLLM Ascend v0.32.0rc1 | 昇腾 Triton kernel 接收 `correction_cache` 和 `kg_cache`，精度用例按 `state_indices` 取回各请求的有效记录。 |
| 沐曦 0.29、摩尔 0.32、海光 0.28.1+dtk2604 | native 接收 `correction_cache` 和 `kg_cache`，请求 `b` 写入物理块 `state_indices[b]`；断言前按请求顺序取回有效记录。海光文件与官方 v0.28.1rc0、v0.29.0 及沐曦样本逐字节一致。摩尔样本的差异在 commit 阶段的块边界计算，verify 相同（`afdf148`）。 |
| 官方 v0.33.0、v0.34.0 | native 接收 `records`，请求 `b` 写入第 `b` 行，与 FlagGems 的接口一致。官方 0.33.0 兼容性记录于 `eb9a7fa`。 |

精度测试分别对比 native 与 Torch 参考、FlagGems 与 native，检查输出、有效 token 的 correction 和 key/gate 记录，以及 checkpoint 保持原值。摩尔的 FP64 Torch 参考在 CPU 上计算。海光镜像的 Kimi K3 模型类解析到 AMD 路径，其 speculative 分支调用 `fused_recurrent_kda`；直接测试镜像自带 verify 的结果仅代表这条独立算子路径。[精度用例](tests/test_kda_recoverssm_verify.py)

### 8.2 厂商导入与计时

- **沐曦**（`154320a`）。精度和性能用例使用同一套进程隔离逻辑，在通过 `spawn` 启动的子进程中先导入 native，让 mcoplib 先注册，再加载 FlagGems 测试代码。导入顺序由 KDA 用例控制。[KDA fixture](tests/test_kda_recoverssm_verify.py) · [子进程初始化](baseline/kda_recoverssm_verify.py)
- **平头哥**（`3f61b93`、`d2b5dca`）。首次导入 Kimi K3 触发 CUTLASS 能力探测，SAIL 继承的 NVML 查询因缺少 `libnvidia-ml.so.1` 失败。最终实现仅在 PPU 导入 native 期间，用 `torch.cuda.get_device_capability(device_id)` 构造 vLLM 的 `DeviceCapability`，退出后恢复平台方法。已做模拟导入验证，仍待在原 PPU 容器的新进程里单跑首例确认。[导入实现](baseline/kda_recoverssm_verify.py)
- **摩尔**。排查时 MUSA stream、Graph capture 和 replay 均通过，报错发生在该镜像的 Triton Graph timer 调用 `torch.cuda.current_stream()`。KDA benchmark 使用仓库通用计时；该分支没有算子专用的 MUSA timer。复核性能时应记录镜像版本及实际计时模式。[性能用例](benchmark/test_kda_recoverssm_verify.py)

### 8.3 同机 SpeedUp 与跨芯片 vs Base

`d99f996` 将采集用例编码为 NCU 子进程可重建的普通 Python 元组，并将 NV native 和目标平台的 `out` 都移到计时前分配。benchmark 通过同一个用例键和 dtype 精确匹配离线 JSON。NV 采集覆盖 10 个生产形状和 3 个边界用例，FP16/BF16 共 26 条；目标平台 benchmark 默认测 10 个 BF16 生产形状。[采集输入与形状键](baseline/kda_recoverssm_verify.py) · [benchmark](benchmark/test_kda_recoverssm_verify.py)

```bash
# 在 NV 参考机采集。默认参考卡为 H800。
python tools/collect_baseline_nvidia.py --ops kda_recoverssm_verify --output tools/kda_nv.json

# 将该 JSON 复制到目标机后，在同一份代码上运行。
python -m pytest -q -s benchmark/test_kda_recoverssm_verify.py --base-data tools/kda_nv.json
```

`SpeedUp` 是目标机 native 延迟除以同机 FlagGems 延迟。`vs Base` 是 NV native 延迟除以目标机 FlagGems 延迟，再除以硬件系数。该系数按 NV 记录的瓶颈资源选择，为目标芯片与参考芯片对应带宽或计算能力的比值。检查日志中的 `factor=`；值为 `None` 时，显示的是未经折算的延迟比。[折算实现](benchmark/base.py) · [采集器](tools/collect_baseline_nvidia.py)

截至 `d99f996`，两套 native 接口各 26 组已用 CPU 和 meta 张量验证 NCU 脚本的输入重建、输出预分配和 JSON 匹配。`1c4d55c` 随后提交了 H800 上 vLLM 0.34.0 的 26 条实测记录，包含延迟和 NCU 瓶颈分类。第 9.5 节给出了其中 10 个 BF16 生产形状在 Ascend910B4-1 上的折算结果。[H800 采集数据及环境](tools/kda_recoverssm_verify_base.json)


## 9. Ascend 独立后端与 persistent Vector 优化（2026-11-26）

### 9.1 接入范围和计时口径

本次在 `feat/ascend-kda-recoverssm-verify` 上新增了独立实现 `src/flaggems_vllm/runtime/backend/_ascend/ops/kda_recoverssm_verify.py` 和配置项 `kda_recoverssm_verify_ascend`。Ascend 顶层调用由后端注册表覆盖，通用/NVIDIA kernel 及其配置不变。分支同时保留第 8 节的 native 签名适配：NPU 直接使用安装版 `vllm_ascend.ops.triton.kda.recoverssm`，沐曦继续通过独立 worker 处理厂商库的导入顺序。

以下 Ascend 数据均来自 Ascend910B4-1、BF16 activation、FP32 checkpoint state，采用仓库 `do_bench_npu` 纯设备 kernel 口径。H800 离线数据仍使用 `tools/kda_recoverssm_verify_base.json`，因此 `vs Base` 的定义和硬件折算系数与第 8.3 节相同，不与独立 NPU event 脚本混用。

### 9.2 全局 auto-blockify 开关问题

rebase 后的 `main` 引入 `_ascend/ops/deep_gemm_fp8_o_proj.py`。该模块在导入和自身调用期间清除 `TRITON_ALL_BLOCKS_PARALLEL`，以避免 deep_gemm 在该模式下错算。旧 MetaX 分支由 `flag_gems` 设置为 1；变量被清除后，KDA 三维 grid 进入低效调度路径。主机提交仍只有约 0.4 ms，慢速来自设备执行/调度，而不是 Python 或重复 autotune。

交叉验证结果（Q2/TP8）：

| 运行条件 | B32 | B128 |
| --- | ---: | ---: |
| 新分支，变量被清除 | 0.907 ms | 13.500 ms |
| 新分支，恢复为 1 | 0.330 ms | 0.380 ms |
| 旧分支，原始变量为 1 | 0.354 ms | 0.377 ms |
| 旧分支，手动清除变量 | 0.908 ms | 13.484 ms |

这解释了“仅切换分支时 `vs Base` 与 Gems SpeedUp 方向相反”：两个分支的全局调度模式、native 实现和 Gems 绝对延迟都不同，不能只归因于后端注册。

本次**没有恢复或重新开启全局宏**。KDA 显式传入 `enable_auto_blockify=False`，并在算子内部实现等价的持久并行调度，避免继承 deep_gemm 的计算污染风险。deep_gemm 自身的全局环境处理不属于本次 KDA 修改范围。

### 9.3 persistent Vector 实现

通过 `get_device_core_counts(device)` 查询并按设备缓存物理核数，当前机器为 40 个 Vector 核和 20 个 Cube 核。实现参考 `_ascend/ops/pack_seq.py` 和 `_ascend/ops/mhc_post.py` 的 persistent 模式：

- 一维 grid 启动 `min(vector_core_num, total_work)` 个 program，不再启动 `(V tile, request, head)` 三维 grid。
- 通用路径使用 `for work_id in range(pid, total_work, tl.num_programs(0))`，每个 program 处理多个独立 tile，原递推和 records 写入逻辑封装在 tile helper 中。
- `Q2 + WORKLOAD_BUCKET=512` 使用连续工作区间及编译期可确定的 `work_per_core`，降低小 workload 的动态步长和标量管理开销；其他 workload 保留 strided 循环，因为全局套用连续区间会回退约 5%。
- NULL 请求不提前从 JIT 子函数返回，而是安全读取槽位 0 并把 `query_len` 置零，绕开 Ascend 对带指针参数子函数提前返回的转换限制，同时保持输出和 records 语义。
- 当前固定 `BV=64, num_warps=8, num_stages=2`。BV128 在 910B4 上因 UB 需求 1,857,536 bits 超过可用 1,572,864 bits，未采用。

最终配置只需一个候选，避免 Q2/B32 在不同源码和调优缓存状态下误选 BV32。`WORKLOAD_BUCKET` 仍参与 dispatch key，Q2/B32 的连续调度也按该桶启用。

### 9.4 B32 profiler 与专项调整

首版 persistent Q2/B32 为 132.572 µs，旧宏路径为 96.693 µs。Profiler 对比显示：

| 指标 | 旧宏路径 | 首版 persistent | 变化 |
| --- | ---: | ---: | ---: |
| Duration | 96.935 µs | 132.565 µs | +36.8% |
| AIV total cycles | 6.059 M | 8.492 M | +40.2% |
| AIV scalar time | 24.187 µs | 41.807 µs | +72.8% |
| Cube utilization | 0 | 0 | 无差异 |

因此瓶颈主要是 persistent 循环的标量、地址计算和调度管理，而不是 Cube 或单纯内存带宽。连续工作区间将该 shape 降到约 102 µs；随后仅在目标分桶和原有 Q8 路径外提 `dt_bias`，进一步降到约 101 µs。其他 Q2 恢复逐 token 加载，消除全局外提造成的约 2% 回退。

program 数对照（目标 shape，BV64）：

| Programs | Latency |
| ---: | ---: |
| 32 | 120.321 µs |
| **40** | **100.648 µs** |
| 48 | 157.525 µs |
| 64 | 122.984 µs |

这组实测中，40 个 program 的延迟最低。按最终代码，Q2/TP8/B32 有 32 个请求、每个请求 12 个 head，每个 head 沿 V 切为 128 / 64 = 2 个 tile，共 768 个。连续分块的步长为 `ceil(768 / 40) = 20`：program 0–37 各处理 20 个 tile，38 号处理 8 个，39 号分到 0 个。与旧宏路径相比，100.656 µs 对 96.693 µs 的差距约为 4.1%。要量化分块对这段差距的贡献，可以固定 BV64 和 40 个 program，对照按商和余数均分的方案（8 个各 20 tile，32 个各 19 tile），复测设备延迟和 AIV scalar time。[昇腾调度实现](src/flaggems_vllm/runtime/backend/_ascend/ops/kda_recoverssm_verify.py)

### 9.5 当前生产 Shape 性能

下表使用最终代码和最终调优配置。`旧宏 Gems` 仅用于比较绝对 kernel 延迟；旧分支使用另一套 native，不能用两个 SpeedUp 的比值判断优化收益。

| Case | Ascend native (ms) | 当前 Gems (ms) | Gems SpeedUp | vs Base | 旧宏 Gems (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| k3_tp8_mtp1_bs32 | 0.951139 | 0.100656 | 9.449 | 0.712 | 0.096693 |
| k3_tp8_mtp1_bs128 | 14.305375 | 0.355689 | 40.219 | 0.527 | 0.353485 |
| k3_tp8_mtp1_bs256 | 57.392500 | 0.714459 | 80.330 | 0.452 | 0.704790 |
| k3_tp8_spec3_bs32 | 1.798503 | 0.186843 | 9.626 | 0.610 | 0.193517 |
| k3_tp8_spec3_bs128 | 27.325688 | 0.704153 | 38.806 | 0.506 | 0.696283 |
| k3_tp8_win8_bs32 | 3.492046 | 0.371555 | 9.398 | 8.268 | 0.372113 |
| k3_tp4_mtp1_bs64 | 14.328733 | 0.354241 | 40.449 | 0.532 | 0.354147 |
| k3_tp2_mtp1_bs64 | 57.163014 | 0.712505 | 80.228 | 0.457 | 0.704675 |
| k3_tp1_mtp1_bs8 | 3.646031 | 0.182269 | 20.004 | 0.658 | 0.181677 |
| k3_tp1_spec3_bs16 | 27.374763 | 0.704579 | 38.853 | 0.507 | 0.697657 |

除目标 Q2/B32 与旧宏路径仍有约 4% 差距外，其余形状延迟差大多在约 1% 内，Q4/B32 和 Q8/B32 已略快于旧宏路径。首版 persistent Q2/B32 为 132.572 µs，最终为 100.656 µs，下降约 24.1%。

Q8/TP8/B32 的两列比值可分别复算。同机 `SpeedUp = 3.492046 / 0.371555 = 9.398`。该形状在 H800 的 BF16 记录中耗时 0.076416 ms，NCU 瓶颈标为 `cuda`，仓库按 benchmark 的 BF16 输入类型取 Ascend910B4 的 vector 系数 0.024876，得到 `vs Base = 0.076416 / 0.371555 / 0.024876 = 8.268`。其余 9 个生产形状在 H800 上均标为 `mem`，对应带宽系数 0.389412。这解释了为何 Q8 的折算值明显高于表中其他行。[H800 逐形状记录与芯片系数](tools/kda_recoverssm_verify_base.json) · [benchmark 折算逻辑](benchmark/base.py)

### 9.6 验证、限制和后续方向

最终验证命令及结果：

```bash
PYTHONPATH=src python -m pytest -q tests/test_kda_recoverssm_verify.py
# 92 passed

PYTHONPATH=src python -m pytest -q -s benchmark/test_kda_recoverssm_verify.py \
  --level core --base-data tools/kda_recoverssm_verify_base.json
# 1 passed，结果见第 9.5 节
```

生产路径 `no_torch_fallback` 检查为 0 violations，`py_compile` 和 `git diff --check` 通过。功能覆盖 BF16/FP16 activation、FP32/BF16 state、Q2/Q4/Q8、ragged、NULL checkpoint、预分配 `out` 和接口异常路径；性能表只覆盖 Ascend910B4-1 的 BF16 生产形状，未验证 A5。

当前 kernel 仍以 FP32 逐元素运算、归一化、指数/sigmoid 和矩阵-向量归约为主，编译模式为 `mix_mode='aiv'`。虽然已确认存在 20 个 Cube 核，但简单改成 20 个 program 或一次 `tl.dot` 并不能有效利用它们；后续若继续优化，需要单独设计适合 GEMM 的数据布局，不能与 persistent 修复混为一轮。Q2/B32 的剩余约 4% 差距可从尾波负载均衡和 host/设备调度进一步分析，但不建议重新启用全局宏。


## 10. Ascend Skills、满 tile 去 mask 与 `tl.parallel`（2026-11-26）

### 10.1 可复用的优化方法

参考 Ascend `agent-skills` 中的 `triton-operator-performance-optim`、`vector-triton-ascend-ops-optimizer` 和 `triton-operator-performance-eval`。第 9 节的 persistent Vector、核内多 tile、连续工作区间、编译期常量和 profiler 驱动与这些技能的建议一致。本次进一步落实：

- 目标 Q2 小桶及全部 Q4/Q8 在满 tile 时使用 `mask=None`，并删除对应的 `tl.load(other=...)`，减少谓词和标量操作。
- 其他 Q2 继续使用 masked path，避免大 batch 回退；`head_dim=96` 等非规则输入仍走 masked fallback。
- persistent 工作循环由 `range` 改为 `tl.parallel(..., bind_sub_block=True)`，保持 `mix_mode='aiv'`，不引入 Cube 调度或同步成本。

`lb_none_small` 的 masked fallback 反证测试 6 项通过，完整功能回归 92 项通过，仓库 benchmark 通过。

### 10.2 dot 与 Cube-Vector 同步评估

KDA 的 `state @ k` 和 `state @ q` 都是 `[BV, K] × [K]` 矩阵-向量归约。为进入 Cube/混合路径，实验将向量广播为 `[K, 16]` 后调用 `tl.dot`，再用第一列作为结果。单项探针中，普通 `tl.sum` 为 2.813 µs、`mix_mode='aiv'`，16 列 dot 为 3.974 µs、`mix_mode='mix'`。虽然确认能进入混合路径，但增加了冗余计算和同步成本。

完整替换 correction 和 output 的两处归约后，Q2/B32 为 1075.448 µs、B128 为 4210.658 µs，相比当前约 95/347 µs 慢约 11 倍，已回退。Cube-Vector 同步依赖有效的混合计算路径，因此不再叠加。对角线 Grid 面向可复用的 M×N 矩阵块；本算子的 checkpoint state 基本不复用，当前连续 V tile 更利于 q/k/dt_bias 的局部性，不适用该调度。

### 10.3 最新生产 Shape 性能

下表为“分桶去 mask + `tl.parallel`”的最终实测，替代第 9.5 节作为当前结果。所有形状均快于旧宏路径；Q2/B32 的 `vs Base` 为 0.753，旧宏路径为 0.741。

| Case | 当前 Gems (ms) | Gems SpeedUp | vs Base | 旧宏 Gems (ms) |
| --- | ---: | ---: | ---: | ---: |
| k3_tp8_mtp1_bs32 | 0.095124 | 10.008 | 0.753 | 0.096693 |
| k3_tp8_mtp1_bs128 | 0.347147 | 41.386 | 0.539 | 0.353485 |
| k3_tp8_mtp1_bs256 | 0.696114 | 82.285 | 0.464 | 0.704790 |
| k3_tp8_spec3_bs32 | 0.180519 | 9.963 | 0.631 | 0.193517 |
| k3_tp8_spec3_bs128 | 0.678127 | 40.381 | 0.526 | 0.696283 |
| k3_tp8_win8_bs32 | 0.351779 | 9.929 | 8.732 | 0.372113 |
| k3_tp4_mtp1_bs64 | 0.346005 | 41.457 | 0.545 | 0.354147 |
| k3_tp2_mtp1_bs64 | 0.697741 | 81.989 | 0.467 | 0.704675 |
| k3_tp1_mtp1_bs8 | 0.177955 | 20.499 | 0.674 | 0.181677 |
| k3_tp1_spec3_bs16 | 0.679359 | 40.265 | 0.525 | 0.697657 |

`tl.parallel` 相对仅去 mask 的版本属于小幅改进而非数量级变化，主要价值仍来自 persistent Vector、分桶调度和去 mask。后续试验重点是外层 work-item 的 Double Buffer、尾波负载均衡，以及不依赖 padded dot 的 UB/访存优化。


## 11. 后续优化试验：Double Buffer、尾波均分和块对角 GEMM（2026-11-26）

### 11.1 外层 Double Buffer

对 q/k/v/raw_g 的 token 内加载分别尝试 `tl.multibuffer(tensor, 2)` 和 `tl.compile_hint(tensor, "multi_buffer", 2)`。当前 Triton 的 `tl.multibuffer` 是原地 hint、返回 `None`，不能按部分文档示例重新赋值。修正调用形式后，两种写法均在 CANN 9.2.1 的 BiShengIR 阶段产生 `attempting to parse a byte at the end of the bytecode`，属于编译器兼容问题，而非可接受的性能取舍。该路线已回退，未进入生产代码。

### 11.2 商余均分尾波实验

目标 Q2/B32 在 BV64 下共有 768 个 tile。原连续分配为 `ceil(768 / 40) = 20`：program 0–37 各 20 个，38 号 8 个，39 号 0 个。实验改为商余均分：前 8 个 program 各 20 个，其余 32 个各 19 个。

| 分配方式 | Q2/B32 latency |
| --- | ---: |
| 原 `ceil` 连续分配 | 95.124 µs |
| 商余均分 | 95.335 µs |

差异约 0.2%，没有稳定收益。两种方案的最长工作量均为 20 tile，均分只能减少空核，不能降低关键路径，因此恢复原实现，不增加额外分配复杂度。

### 11.3 真正的多头块对角 GEMM

为区分 padded dot 与真实矩阵化，另构造 `BH=16, BV=8, K=128` 的块对角 K 矩阵，使 `state @ K` 成为合法 GEMM。该实现会计算并丢弃大量跨 head 项，同时增加输出矩阵和 UB 开销。

| 实现 | Latency | mix_mode |
| --- | ---: | --- |
| 分 head 的 `tl.sum` | 1.919 µs | aiv |
| 块对角 `tl.dot` | 3.397 µs | mix |

真实 GEMM 仍慢约 1.77 倍。与第 10.2 节完整 padded dot 的约 11 倍回退相互印证：当前矩阵-向量及 recurrent 结构不适合为了 Cube 利用率引入额外列或跨 head 计算。后续如重新评估 Cube，需要先出现不增加冗余工作的矩阵化算法，而不是继续调整 dot 形状。

本轮保留第 10 节的“分桶去 mask + `tl.parallel`”实现。Double Buffer、尾波均分和块对角 GEMM 均未保留；最终功能测试仍为 92 passed，仓库 benchmark 为 1 passed。


## 12. TLE 文档导向实验：循环展开与 DSA activation copy（2026-11-26）

编译器源码已切换到 `FlagTree` 的 `0.7.2a1+ascend3.5` tag（`72f00659f`），并遍历 `documents/tle` 全部 27 份文档。基于文档建议，对 persistent 外层循环展开和 DSA buffer 搬运进行了验证。

### 12.1 `loop_unroll_factor` 不适用于当前 kernel

`tle.dsa.parallel` 文档允许通过 `loop_unroll_factor` 展开无依赖循环。当前外层 work-item 在语义上独立，但设置 `loop_unroll_factor=2` 后，Q2/B32 出现 5481/98304 个错误元素，说明当前编译器不能正确处理本 kernel 的展开路径。该改动立即回退，未继续测试 factor=4，也未进入性能比较。

### 12.2 DSA activation copy 可行但无直接收益

使用 `tle.dsa.alloc(..., mem_addr_space=tle.dsa.ascend.UB)`、`with tle.dsa.hint(inter_no_alias=True): tle.dsa.copy(...)` 和 `tle.dsa.to_tensor` 替换 q/k/v/raw_g 的普通 `tl.load`，输出与 native 一致，说明文档中的 DSA buffer 路径可用于本 kernel。

| 实现 | B32 | B128 |
| --- | ---: | ---: |
| 当前最优实现 | 95.124 µs | 347.147 µs |
| 仅 q 改为 DSA copy | 95.372 µs | — |
| q/k/v/raw_g 全部改为 DSA copy | 95.471 µs | 348.038 µs |

差异均小于约 0.4%，没有直接性能收益。DSA buffer 可作为后续手工双缓冲的备选实现，但当前证据不足以支持引入双 buffer、额外 token 形状管理和 ragged 边界处理。正式实现仍保留第 10 节的“分桶去 mask + `tl.parallel`”。

`sub_vec_id` 只允许 AIC/AIV 混合模式，当前 KDA 为 `mix_mode='aiv'`，不能使用；`disable_bubble_up` 需要先确认 MLIR 中存在重复上浮，当前没有 extract_slice 路径；CV 同步和 `tle.pipe` 仍要求有效 GEMM，因此均不采用。


## 13. Q2/B32 标量、双 V tile 与归约实验（2026-11-27）

### 13.1 独立单变量实验

以第 12 节代码为基线，使用相同 BF16 + FP32 state、仓库 `do_bench_npu` 口径复测 Q2/TP8/B32。本轮基线为 95.268 µs，与第 12 节的 95.124 µs 属于正常的跨进程小幅波动。

| 实验 | Latency | 结论 |
| --- | ---: | --- |
| 当前基线 | 95.268 µs | 对照 |
| 标准连续布局使用编译期常量 stride | 98.850 µs | 回退，慢约 3.8% |
| 热路径 int32 索引 | 95.721 µs | 无稳定收益，回退 |
| Q2 完全移除 token guard | 99.360 µs | 回退；实验路径也不支持 ragged/NULL |
| q/k 使用 `tl.join` 合并平方和归约 | 编译失败 | UB 需求 8,750,080 bits，超过 1,572,864 bits |

TTIR 确认原热点循环存在运行时 stride 乘法、int64 扩展及 work-item 除法/取余，但减少这些标量操作并不必然改善最终调度。常量 stride、int32 和去 guard 均未保留。

### 13.2 双 V tile 复用公共向量

目标形状原来将每个 `(request, head)` 分成两个 BV64 work item，重复加载 q/k/raw_g 并计算归一化和 gate。专用 Q2 路径改为一个 work item 处理一个 `(request, head)`，总工作量由 768 降为 384：先预处理两个 token 的 q、normalized k、decay 和 beta，再顺序处理两个 V tile。任意时刻只保留一份 FP32 state tile，避免 BV128 的 UB 溢出。

输出使用代数等价形式：

```text
out = decayed_state · q + correction * (normalized_k · q)
```

该形式在 state 更新前完成 `decayed_state · q`，不再对更新后的完整 state 做一次矩阵-向量归约，但增加一个 K 维 `normalized_k · q` 归约。实测编译器调度有所改善；由于浮点归约顺序改变，仍必须通过 native 和 FP64 oracle 验证。

| 实现 | Latency | 相对本轮基线 |
| --- | ---: | ---: |
| 双 V 公共向量复用 | 84.704 µs | -11.1% |
| 双 V + 代数输出，无预处理 mask 的实验上限 | 83.760 µs | -12.1% |
| 双 V + 代数输出，安全预处理 mask | 86.999 µs | -8.7% |

正式路径保留安全 mask，避免 ragged 尾部和 NULL 请求在预处理阶段越界读取。专用路径仅用于 `Q2 + WORKLOAD_BUCKET=512 + K=V=128`，其他形状继续使用原 persistent tile 路径。

### 13.3 下一 V tile 的 DSA state 预取

在双 V + 代数输出的无 mask 实验版本上，于 V0 计算前通过 `tle.dsa.copy` 将 V1 state 复制到 UB，再在 V1 阶段使用 `tle.dsa.to_tensor`。延迟由 83.760 µs 回退到 92.407 µs，慢约 10.3%。当前编译器没有从这次显式预取获得有效重叠，额外 UB 和搬运管理反而增加开销，因此不保留。

### 13.4 正确性与边界验证

最终安全版本通过全部 92 项功能测试。另构造 42 requests、12 heads、Q2 的同分桶用例，混合 1/2-token 请求并包含 3 个 NULL checkpoint；输出、correction、key_gate 和 checkpoint 只读语义均与 native 一致。该补充用例覆盖了原测试集未触发的“专用分桶 + ragged + NULL”组合。生产路径 `no_torch_fallback` 检查为 0 violations。

仓库标准 benchmark 中，Q2/TP8/B32 的 native 为 0.951897 ms，Gems 为 0.086686 ms，SpeedUp 为 10.981，vs Base 由第 10 节的 0.753 提升到 0.827。其余 9 个生产 shape 继续走原路径，Gems 延迟为 0.178005–0.697230 ms，均成功通过精度和性能测试，未出现实质回退。


## 14. 双 V 公共预处理推广到全部生产 Shape（2026-11-27）

第 13 节只启用了 Q2 的 512 小桶。本轮将实现推广到全部 `Q2/Q4/Q8 + K=V=128` 生产形状，并进一步把 key_gate 写入和 `normalized_k · q` 移到公共预处理阶段。每个 `(request, head, token)` 的 q/k 归一化、gate、beta、key_gate 和 `normalized_k · q` 只计算一次，两个 V tile 共用结果；state 仍按 BV64 顺序处理。

下表“原通用路径”使用第 13 节基线或上一轮标准 benchmark，“全 Shape 双 V”使用本轮相同的仓库 `do_bench_npu` 口径。B32 相对第 13 节已优化版本只有约 0.5% 的额外变化，相对最初通用路径则下降约 9.5%。

| Case | 原通用路径 | 全 Shape 双 V | 延迟下降 |
| --- | ---: | ---: | ---: |
| k3_tp8_mtp1_bs32 | 95.268 µs | 86.252 µs | 9.5% |
| k3_tp8_mtp1_bs128 | 347.279 µs | 321.754 µs | 7.3% |
| k3_tp8_mtp1_bs256 | 696.721 µs | 647.153 µs | 7.1% |
| k3_tp8_spec3_bs32 | 181.041 µs | 164.555 µs | 9.1% |
| k3_tp8_spec3_bs128 | 679.821 µs | 627.783 µs | 7.7% |
| k3_tp8_win8_bs32 | 353.167 µs | 334.349 µs | 5.3% |
| k3_tp4_mtp1_bs64 | 345.308 µs | 320.669 µs | 7.1% |
| k3_tp2_mtp1_bs64 | 697.230 µs | 648.171 µs | 7.0% |
| k3_tp1_mtp1_bs8 | 178.005 µs | 164.683 µs | 7.5% |
| k3_tp1_spec3_bs16 | 678.345 µs | 627.920 µs | 7.4% |

十个生产形状均有收益，因此最终不再按 workload 小桶限制双 V 路径；`Q2/Q4/Q8 + K=V=128` 全部启用，其他维度继续使用通用 persistent tile 实现。Q4/Q8 使用静态展开保存各 token 的公共向量，没有引入动态张量索引或额外 GM workspace。

全 Shape 版本通过全部 92 项功能测试，覆盖 Q4 NULL、Q8 ragged、Q2 无 lower_bound、BF16/FP16 activation 和 FP32/BF16 state。生产路径 `no_torch_fallback` 检查保持 0 violations。

最终仓库标准 benchmark 为 1 passed，十个形状均成功：

| Case | Gems (ms) | SpeedUp | vs Base |
| --- | ---: | ---: | ---: |
| k3_tp8_mtp1_bs32 | 0.085927 | 11.071 | 0.834 |
| k3_tp8_mtp1_bs128 | 0.319622 | 44.774 | 0.586 |
| k3_tp8_mtp1_bs256 | 0.641818 | 89.296 | 0.503 |
| k3_tp8_spec3_bs32 | 0.164113 | 10.962 | 0.694 |
| k3_tp8_spec3_bs128 | 0.628163 | 43.564 | 0.568 |
| k3_tp8_win8_bs32 | 0.328907 | 10.620 | 9.340 |
| k3_tp4_mtp1_bs64 | 0.319557 | 44.760 | 0.590 |
| k3_tp2_mtp1_bs64 | 0.641007 | 89.238 | 0.508 |
| k3_tp1_mtp1_bs8 | 0.164569 | 22.173 | 0.729 |
| k3_tp1_spec3_bs16 | 0.628691 | 43.515 | 0.568 |


## 15. 公平 native 宏基线与 last-token 优化（2026-11-27）

### 15.1 pytest 中的 native/Gems 进程隔离

第 9–14 节的 Ascend 标准 pytest 表中，native 受全局宏被清除的影响，出现了约 11–89× 的同机 SpeedUp；这些数值不能作为纯 kernel 优化收益。当前性能用例在 Ascend `kernel` 模式下改为：native 在独立 Python 子进程中固定 `TRITON_ALL_BLOCKS_PARALLEL=1`，使用独立 `TRITON_CACHE_DIR`；Gems 在 pytest 主进程中明确删除该变量。native 子进程延迟回填为框架的 `latency_base`，因此原表格和 JSON 继续按 `native / Gems` 计算 SpeedUp。其他后端及非 `kernel` 模式不变。[性能用例](benchmark/test_kda_recoverssm_verify.py)

```bash
PYTHONPATH=src python -m pytest -q -s \
  benchmark/test_kda_recoverssm_verify.py \
  --level core --base-data tools/kda_recoverssm_verify_base.json
```

不能用同进程“先开宏测 native、再关宏测 Gems”替代该方案，因为 Triton 编译缓存和 Ascend 全局调度状态会交叉污染。隔离后，第 14 节双 V 实现的公平 SpeedUp 为 1.111–1.243×，而不是此前宏未开启的 native 所产生的数量级差异。

### 15.2 native 最后一拍的无状态更新计算

native verify 将最后一个 token 单独处理，只用 `state·(normalized_k*decay)` 和 `state·(q*decay)` 计算 correction 与输出，不再生成后续不会使用的最终 state。当前双 V 路径据此新增 `_kda_prepared_last_step`：静态窗口最后一拍直接计算输出，跳过整份 `[BV,K]` state 的 decay 和 rank-one 更新。较短 ragged 请求仍走原递推，NULL 和 records 语义不变；非最后 token 仍保留公共预处理及双 V 复用。[Ascend kernel](src/flaggems_vllm/runtime/backend/_ascend/ops/kda_recoverssm_verify.py) · native 参考 `vllm_ascend/ops/triton/kda/recoverssm.py`

### 15.3 十组生产 Shape 实测

下表使用第 15.1 节的公平 pytest 口径，时间单位为微秒。“优化前”为第 14 节双 V 路径在同口径下的复测，“优化后”为加入 last-token 专用计算后的结果。

| Case | 优化前 Gems | 优化后 Gems | 延迟下降 | 最新 SpeedUp |
| --- | ---: | ---: | ---: | ---: |
| k3_tp8_mtp1_bs32 | 85.929 | 78.117 | 9.09% | 1.364× |
| k3_tp8_mtp1_bs128 | 322.027 | 287.034 | 10.87% | 1.364× |
| k3_tp8_mtp1_bs256 | 647.777 | 575.283 | 11.19% | 1.358× |
| k3_tp8_spec3_bs32 | 164.357 | 161.778 | 1.57% | 1.197× |
| k3_tp8_spec3_bs128 | 628.042 | 621.949 | 0.97% | 1.169× |
| k3_tp8_win8_bs32 | 330.825 | 325.327 | 1.66% | 1.128× |
| k3_tp4_mtp1_bs64 | 321.506 | 288.171 | 10.37% | 1.359× |
| k3_tp2_mtp1_bs64 | 649.792 | 572.232 | 11.94% | 1.365× |
| k3_tp1_mtp1_bs8 | 164.499 | 148.542 | 9.70% | 1.359× |
| k3_tp1_spec3_bs16 | 630.308 | 621.669 | 1.37% | 1.170× |

Q2 的收益最明显，公平 SpeedUp 提升至约 1.36×；Q4/Q8 也有小幅改善。功能测试为 92 passed，性能测试为 1 passed、十组全部 SUCCESS，生产路径 `no_torch_fallback` 检查为 0 violations。


## 16. native 启发的后续参数、满窗与 NULL 实验（2026-11-27）

### 16.1 `num_warps=4/8` 与满窗去 guard

native 使用 `num_warps=4`，当前双 V 路径使用 8。加入第 15 节 last-token 计算后，重新以 Gems-only、相同 `do_bench_npu` 口径比较两者；满窗探针则在 8 warps 下将预处理 mask 和 V 循环 token guard 强制视为真，只测量生产满窗的收益上限，不作为可交付实现。

| Case | 8 warps 安全路径 | 4 warps 安全路径 | 8 warps 满窗去 guard 探针 |
| --- | ---: | ---: | ---: |
| k3_tp8_mtp1_bs32 | 78.117 µs | 78.081 µs | 84.515 µs |
| k3_tp8_mtp1_bs128 | 287.034 µs | 287.076 µs | 315.141 µs |
| k3_tp8_mtp1_bs256 | 575.283 µs | 575.009 µs | 624.356 µs |
| k3_tp8_spec3_bs32 | 161.778 µs | 161.970 µs | 164.412 µs |
| k3_tp8_spec3_bs128 | 621.949 µs | 618.139 µs | 627.303 µs |
| k3_tp8_win8_bs32 | 325.327 µs | 325.487 µs | 339.843 µs |
| k3_tp4_mtp1_bs64 | 288.171 µs | 287.563 µs | 313.389 µs |
| k3_tp2_mtp1_bs64 | 572.232 µs | 574.905 µs | 626.616 µs |
| k3_tp1_mtp1_bs8 | 148.542 µs | 148.375 µs | 161.375 µs |
| k3_tp1_spec3_bs16 | 621.669 µs | 620.199 µs | 628.555 µs |

4 warps 与 8 warps 的多数差异在约 ±0.5% 内，没有稳定胜者，因此保留现有单一 8-warp 配置，不增加 autotune 候选。满窗去 guard 在所有形状上都更慢：Q2 回退约 8.2%–9.8%，Q8/B32 回退约 4.5%，Q4 也没有收益。当前编译器对带 guard 的静态展开生成了更好的调度，因此不引入满窗/ragged 双路径，探针已完全移除。

### 16.2 NULL 提前返回仍不可用于当前 JIT helper

再次尝试在 pair helper 写完 NULL 零输出后直接 `return`，三个 Gems NULL 用例均在 `ConvertTritonIRToLinalgIR` 阶段失败，报指针参数 `memref` 到 `!tt.ptr` 的 unresolved materialization 无法合法化。这与第 9.3 节记录的限制一致。已恢复“安全读取槽位 0、query_len 置零”的实现，回退后 NULL 相关测试为 6 passed。该方向不影响十组无 NULL 的生产形状，不再继续引入额外控制流。

本节没有保留新的 kernel 或配置改动，最终性能仍为第 15.3 节结果。native 的 A5 `BV=128` 分支只适用于 `is_950()`，当前 Ascend910B4-1 无法验证，不能据此替换本机已验证的双 BV64 路径。


## 17. BV32 与公共预处理标量化实验（2026-11-27）

### 17.1 BV32 不适合当前双 V 结构

双 V 路径本身支持将 BV 改为 32，使每个 `(request, head)` 顺序处理四个 V tile，并让公共预处理在更多 tile 间复用。实测虽然 state/UB 占用下降，但额外的 V 循环、state 读写和地址计算在所有生产形状上都造成回退，因此恢复 BV64。

### 17.2 原始 `k·q` 乘归一化标量

公共预处理原来先分别缩放 q、k，再计算 `sum(normalized_k * normalized_q)`。改为：

```python
q_scale = tl.rsqrt(tl.sum(q * q) + 1e-6) * (K**-0.5)
k_scale = tl.rsqrt(tl.sum(k * k) + 1e-6)
normalized_k_q = tl.sum(k * q) * (k_scale * q_scale)
q *= q_scale
normalized_k = k * k_scale
```

这样点积只需要一份原始 K 维乘积，归一化系数缩为标量乘法；归约次数不变，q/k 本身仍按原公式归一化。下表均为 BV64、8 warps、Gems-only 的相同 `do_bench_npu` 口径。

| Case | 第 15 节 last-token | BV32 | 原始 `k·q` 标量化 |
| --- | ---: | ---: | ---: |
| k3_tp8_mtp1_bs32 | 78.117 µs | 92.311 µs | 77.862 µs |
| k3_tp8_mtp1_bs128 | 287.034 µs | 344.700 µs | 286.924 µs |
| k3_tp8_mtp1_bs256 | 575.283 µs | 686.439 µs | 568.162 µs |
| k3_tp8_spec3_bs32 | 161.778 µs | 206.691 µs | 157.551 µs |
| k3_tp8_spec3_bs128 | 621.949 µs | 759.721 µs | 604.526 µs |
| k3_tp8_win8_bs32 | 325.327 µs | 375.155 µs | 324.538 µs |
| k3_tp4_mtp1_bs64 | 288.171 µs | 345.666 µs | 286.946 µs |
| k3_tp2_mtp1_bs64 | 572.232 µs | 687.095 µs | 571.290 µs |
| k3_tp1_mtp1_bs8 | 148.542 µs | 177.209 µs | 148.011 µs |
| k3_tp1_spec3_bs16 | 621.669 µs | 755.553 µs | 603.257 µs |

原始 `k·q` 标量化对 Q4 的收益最明显，B128 和 TP1/B16 再下降约 2.7%–3.0%；Q2/B256 再下降约 1.2%，其他形状也有小幅改善或不回退，因此保留。目标 Q2/B32 的 6 项 native 对拍先行通过。

### 17.3 last-token 权重外提未通过精度

进一步把最后一拍的 `normalized_k*decay` 和 `q*decay` 从两个 V tile 移到公共预处理，虽然代数上与 native 相同，但目标用例出现明显的 correction 和输出误差，不能作为可交付优化。已完整回退该变化，保留每个 V tile 内计算 last-token 权重的第 15 节路径；最终候选仅叠加第 17.2 节的标量化。


### 17.4 最终公平性能与验证

最终候选通过全部 92 项功能测试，并按第 15.1 节的 native 开宏、Gems 不开宏独立进程口径完成标准 pytest：1 passed，十组全部 SUCCESS。

| Case | native 开宏 | 最终 Gems | SpeedUp |
| --- | ---: | ---: | ---: |
| k3_tp8_mtp1_bs32 | 106.521 µs | 77.990 µs | 1.366× |
| k3_tp8_mtp1_bs128 | 389.844 µs | 286.354 µs | 1.361× |
| k3_tp8_mtp1_bs256 | 780.771 µs | 573.861 µs | 1.361× |
| k3_tp8_spec3_bs32 | 193.087 µs | 157.267 µs | 1.228× |
| k3_tp8_spec3_bs128 | 725.614 µs | 601.683 µs | 1.206× |
| k3_tp8_win8_bs32 | 366.881 µs | 324.954 µs | 1.129× |
| k3_tp4_mtp1_bs64 | 391.981 µs | 287.084 µs | 1.365× |
| k3_tp2_mtp1_bs64 | 778.587 µs | 572.280 µs | 1.360× |
| k3_tp1_mtp1_bs8 | 201.399 µs | 148.037 µs | 1.360× |
| k3_tp1_spec3_bs16 | 726.619 µs | 602.507 µs | 1.206× |

原始 `k·q` 标量化将 Q4 的公平 SpeedUp 从第 15 节约 1.17–1.20× 提升至约 1.21–1.23×，Q2 保持约 1.36×。生产路径 `no_torch_fallback` 检查为 0 violations，`py_compile` 和 `git diff --check` 通过。


## 18. 最新 main 默认宏状态与同进程计时简化（2026-12-01）

### 18.1 最新 main 的有效默认状态

在最新 `origin/main` 的 `0ec8bb1` 上，以当前 Ascend 环境启动全新 Python 进程，实测环境变量为：导入前 `None`，`import flag_gems` 后为 `1`，完整 `import flaggems_vllm` 后仍为 `1`。因此编译器虽然在变量缺省时默认关闭，但最新 main 在该环境下的框架导入后有效状态为开启。deep_gemm 等模块仍有局部清除或保护逻辑，具体 kernel 以实际编译时的状态为准。

### 18.2 当前 KDA 实现可以双方同进程开宏

第 15 节的双进程方案用于隔离旧实现和编译状态污染。当前最终实现显式使用 `enable_auto_blockify=False`，persistent 循环和 `tl.parallel` 不依赖全局宏。为验证该隔离是否仍然必要，在全新共享 Triton cache 中，让 native 和 Gems 在同一进程、首次编译前均固定 `TRITON_ALL_BLOCKS_PARALLEL=1`，十组生产输入的输出和 records 对拍全部通过，性能没有回退。

随后在完整功能测试预导入完成后显式设置宏为 1，并使用全新 cache，92 项功能测试全部通过。因此当前版本不再需要通过双进程来获得可靠对比，pytest 已改为 native/Gems 同进程开宏，双方直接使用仓库原生 `Benchmark.get_latency`；第 15 节保留为历史排查和对照记录。[当前性能用例](benchmark/test_kda_recoverssm_verify.py)

### 18.3 简化后的标准 pytest 结果

| Case | native 开宏 | Gems 开宏 | SpeedUp |
| --- | ---: | ---: | ---: |
| k3_tp8_mtp1_bs32 | 106.045 µs | 77.793 µs | 1.363× |
| k3_tp8_mtp1_bs128 | 390.544 µs | 286.025 µs | 1.365× |
| k3_tp8_mtp1_bs256 | 781.183 µs | 568.573 µs | 1.374× |
| k3_tp8_spec3_bs32 | 192.413 µs | 157.262 µs | 1.224× |
| k3_tp8_spec3_bs128 | 725.323 µs | 600.978 µs | 1.207× |
| k3_tp8_win8_bs32 | 367.019 µs | 325.162 µs | 1.129× |
| k3_tp4_mtp1_bs64 | 390.387 µs | 285.753 µs | 1.366× |
| k3_tp2_mtp1_bs64 | 777.520 µs | 567.405 µs | 1.370× |
| k3_tp1_mtp1_bs8 | 201.164 µs | 148.005 µs | 1.359× |
| k3_tp1_spec3_bs16 | 726.849 µs | 601.835 µs | 1.208× |

标准性能 pytest 为 1 passed、十组全部 SUCCESS，耗时由双进程方案的约 579 秒降为约 125 秒。延迟与第 17.4 节分进程结果一致，说明当前 `enable_auto_blockify=False` 实现不需要靠关闭进程级宏来维持正确性或性能。
