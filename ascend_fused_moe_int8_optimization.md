# Ascend INT8 Fused MoE 优化记录

## 1. 目标与当前状态

本文记录 `ascend_fuse_moe_int8` 分支上昇腾 INT8 W8A8 Fused MoE 的既有优化过程、实验结论和后续性能分析基线。

- 候选实现：`flaggems_vllm.ops_experts_impl()` 的昇腾 INT8 专用路径。
- Native 基线：vllm-ascend `AscendW8A8DynamicFusedMoEMethod.apply()`，单卡 AllGather，关闭 Fused MC2/MegaMoE。
- 输入：BF16/FP16 hidden states，INT8 per-channel 权重，动态 per-token activation 量化。
- SpeedUp 定义：`Native latency / FlagGems latency`，大于 1 才表示 FlagGems 更快。
- 主要性能口径：`benchmark/test_fused_moe_int8.py --mode kernel`，即一次算子调用内全部设备 kernel 的时间之和。
- 当前状态（第 43 节） 910B4-1 的正式 kernel benchmark 完成全部 25 个 Shape，**算术平均 1.019005× → 1.034467×，几何平均 0.992009× → 1.006936×**。正确性 60 passed。[同输入对照](tools/compare_ascend_moe_int8.py)与[正式验收](tools/summarize_ascend_moe_int8.py)的区别及逐项结果见第 43 节。

专用实现位于：

- `src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py`
- 分发入口：`src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe.py:1809`

## 2. 基线与测试口径

### 2.1 Native 基线

Benchmark 使用 vllm-ascend 的 W8A8_DYNAMIC 生产路径，而不是 CUDA/Triton fused_moe 或 PyTorch 参考实现。权重预处理只执行一次并缓存，与生产加载流程一致。

为保证对比公平：

- Native 与 FlagGems 使用相同 hidden states、INT8 权重、TopK 路由和 Scale。
- Native 层以 BF16 保存 Scale，因此两边都使用 BF16 舍入后转回 FP32 的相同数值。
- `_EXTRA_CTX` 在调用前后通过 `try/finally` 保存和恢复，避免污染其他 MoE 测试。
- 单卡没有 MC2/HCCL process group，Baseline Adapter 只初始化 AllGather 调用链所需属性。
- CANN 9.2.1、torch_npu 2.10.0.post7、Ascend 910B4 环境下，Native 融合 GMM 阈值记录为 `w1.shape[1] <= 10240`；该阈值是当前软件栈约束，不作为通用硬件结论。

### 2.2 正确性

已执行：

```bash
PYTHONPATH="src:$PYTHONPATH" ASCEND_RT_VISIBLE_DEVICES=2 \
pytest -q \
  tests/test_fused_experts_impl.py::test_fused_moe_int8 \
  tests/test_fused_experts_impl.py::test_fused_moe_int8_ascend_production_baseline
# 10 passed in 71.37s
```

覆盖 Native 对 PyTorch Reference、FlagGems 对 Native 的直接比较，以及融合/非融合阈值、小/大 batch、多 expert/top-k。另行验证了 Mixtral 大 Shape、FP16 和空输入。

静态检查和语法检查：

```bash
python tools/ci_checks/check_no_torch_fallback.py \
  src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py \
  src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe.py
# checked 2 files, 0 violation(s)

git diff --check
python -m py_compile \
  src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py \
  src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe.py \
  benchmark/test_fused_moe_int8.py \
  tests/test_fused_experts_impl.py
```

black/flake8/pre-commit 环境不可用，尚未执行完整格式检查。

## 3. 已实施的优化

### 3.1 昇腾专用 INT8 路径

标准动态 W8A8、per-channel、连续权重场景进入专用实现，不再复用通用量化 MoE kernel。EP、bias、zero-point、block-wise、非连续权重等场景保留原通用路径，避免扩大语义风险。

### 3.2 INT8 Grouped GEMM

- INT8 输入、INT32 累加，完成整个 K 维归约后统一反量化。
- 按 AIC 核数启动，在 kernel 内遍历 expert 和 M/N tile。
- gate/up 两组权重共享 activation 加载。
- 根据每个 expert 的平均 token 数选择 `BLOCK_M=16/32/64/128`。
- 融合 GEMM1 在 `K>=1024` 时使用 `BLOCK_K=256`。
- down GEMM 在 `K<=256 && N>=256` 时使用 `BLOCK_N=256`。

代码位置：

- 普通 Grouped GEMM：`fused_moe_int8.py:131`
- GEMM1 + SiLU：`fused_moe_int8.py:214`
- tile 选择：`fused_moe_int8.py:691`

### 3.3 路由、Gather 和量化融合

- `topk_ids.numel() <= 256`：单 kernel 完成 expert 排序和计数。
- `numel <= 32 && hidden <= 2048`：一个 kernel 完成排序、hidden gather、动态 INT8 量化、router weight 重排和 inverse permutation 等侧表生成。
- 常规路径合并 gather、量化、router weight 和 inverse permutation。
- hidden 超过 2048 时使用两遍量化，避免大 tile 导致 UB 溢出。

代码位置：`fused_moe_int8.py:53`、`:81`、`:327`、`:354`、`:594`、`:635`、`:654`。

### 3.4 GEMM1、SiLU 和第二次量化融合

当 `w1.shape[1] <= 512`，即 `intermediate_size <= 256` 时，GEMM1 kernel 内直接完成：

```text
gate/up INT8 GEMM -> 反量化 -> SiLU * up -> per-token 动态量化 -> INT8 + scale
```

这样避免写出 BF16 cache2 以及启动独立量化 kernel。

限制：该融合要求一个 program 能看到完整 N 行以计算 amax。标准 25 个 Shape 中只有 Qwen `I=128` 的 5 个 Shape 满足条件；其余 Shape 仍采用 BF16 cache2 + 独立量化。

### 3.5 down GEMM 与最终加权求和融合

对 `topk数量 <= 128 && hidden <= 512 && w1.shape[1] <= 1024`，在 down kernel 内直接完成 W2 GEMM、反量化、router weight 加权和 top-k 求和，跳过 cache3 和独立 unsort/weighted-sum。

代码位置：`fused_moe_int8.py:504`、`:869`、`:988`。

### 3.6 超小 decode 单 kernel

对 `topk数量 <= 2 && hidden <= 512 && intermediate <= 512`，一个 kernel 完成输入量化、GEMM1、SiLU、中间量化、GEMM2 和最终加权输出，并缓存最小编译后 launcher，减少通用 Triton 参数绑定开销。

代码位置：`fused_moe_int8.py:37`、`:394`、`:817`、`:926`。

### 3.7 大 batch 分块

按 16384 token 分块，限制中间 workspace 的峰值大小。该策略控制内存，不等价于提高计算效率。

## 4. 已尝试但回退的方案

| 方案 | 实测结果 | 当前处理 |
|---|---|---|
| 通用 CompiledKernel/launcher 缓存 | M=4、M=16 明显变慢 | 仅保留最小编译后 launcher 缓存 |
| 多行完整单 kernel | kernel 内串行化导致严重回退 | 严格限制 `topk数量 <= 2` |
| down `BLOCK_M=32` | 更慢 | 回退 |
| fused GEMM `BLOCK_K=64/512` | 更慢 | 保留当前 K 方向配置 |
| BM64 大 tile | UB 溢出 | 回退并限制 tile 面积 |
| 设备属性缓存 | 没有稳定收益 | 不保留 |
| 合并 INT32 workspace | 没有稳定收益 | 不保留 |

这些结论只适用于当前硬件、编译器和 active set，不能外推为所有 Ascend 软件栈的通用规律。

## 5. 小 Shape operator 实验

以下结果是优化过程中用于定位 host 开销的自定义小 Shape，不属于标准 25 个 Shape，也不是 kernel 模式结果。

配置：`FusedMoEINT8Benchmark`、`Config.mode=OPERATOR`、10 ms 预热预算、50 ms 采样预算；通过 Python 直接实例化并覆盖 `set_shapes()`。计时包含 Python、内存分配、launch 和设备计算。

| Shape `(M,E,H,I,K)` | Native (ms) | FlagGems (ms) | SpeedUp |
|---|---:|---:|---:|
| (1,8,128,256,2) | 0.666539 | 0.590024 | 1.130 |
| (4,8,128,256,2) | 0.667522 | 0.625735 | 1.067 |
| (16,8,256,512,2) | 0.676755 | 0.750358 | 0.902 |
| (32,8,128,256,4) | 0.730765 | 0.746632 | 0.979 |
| (64,8,256,512,2) | 0.732752 | 0.908191 | 0.807 |
| (1036,256,2048,128,8) | 约 0.746 | 约 1.259 | 约 0.592 |
| (1,8,4096,14336,2) | 0.806002 | 1.247014 | 0.646 |

最小 Shape 的 1.130 只说明超小 decode 的 host+device 总延迟曾略低于 Native，不能代表标准模型 Shape 的 kernel 性能。

## 6. 标准 25 个 Shape 的 kernel 性能

执行命令：

```bash
PYTHONPATH="src:$PYTHONPATH" ASCEND_RT_VISIBLE_DEVICES=2 \
pytest -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json \
  --output .pytest_cache/fused_moe_int8_25_kernel.json
# 1 passed in 340.32s
```

原始结果：`.pytest_cache/fused_moe_int8_25_kernel.json`。

| 模型 | Shape `(M,E,H,I,K)` | Native (ms) | FlagGems (ms) | SpeedUp |
|---|---|---:|---:|---:|
| Mixtral | (1,8,4096,14336,2) | 0.330 | 1.202 | 0.274 |
| Mixtral | (4,8,4096,14336,2) | 0.825 | 2.223 | 0.371 |
| Mixtral | (16,8,4096,14336,2) | 1.004 | 2.790 | 0.360 |
| Mixtral | (64,8,4096,14336,2) | 1.032 | 5.260 | 0.196 |
| Mixtral | (128,8,4096,14336,2) | 1.058 | 7.048 | 0.150 |
| Mixtral | (256,8,4096,14336,2) | 1.090 | 11.016 | 0.099 |
| Mixtral | (512,8,4096,14336,2) | 1.805 | 19.206 | 0.094 |
| DeepSeek | (1,256,7168,2048,8) | 0.331 | 0.895 | 0.370 |
| DeepSeek | (4,256,7168,2048,8) | 1.048 | 2.490 | 0.421 |
| DeepSeek | (16,256,7168,2048,8) | 3.014 | 7.872 | 0.383 |
| DeepSeek | (64,256,7168,2048,8) | 6.522 | 18.502 | 0.353 |
| DeepSeek | (128,256,7168,2048,8) | 7.315 | 24.063 | 0.304 |
| DeepSeek | (256,256,7168,2048,8) | 7.559 | 31.805 | 0.238 |
| Qwen | (1036,256,2048,128,8) | 0.535 | 1.215 | 0.440 |
| Qwen | (4435,256,2048,128,8) | 1.553 | 4.233 | 0.367 |
| Qwen | (4108,256,2048,128,8) | 1.373 | 3.896 | 0.352 |
| Qwen | (13422,256,2048,128,8) | 3.591 | 12.275 | 0.293 |
| Qwen | (16384,256,2048,128,8) | 4.362 | 14.800 | 0.295 |
| Qwen | (1036,256,2048,512,8) | 0.877 | 2.582 | 0.340 |
| Qwen | (4435,256,2048,512,8) | 1.906 | 7.267 | 0.262 |
| Qwen | (4108,256,2048,512,8) | 1.784 | 6.658 | 0.268 |
| Qwen | (13422,256,2048,512,8) | 4.167 | 19.439 | 0.214 |
| Qwen | (16384,256,2048,512,8) | 4.855 | 23.444 | 0.207 |
| 285B prefill | (8192,256,4096,4096,8) | 23.830 | 486.631 | 0.049 |
| 285B decode | (1,256,4096,4096,8) | 0.371 | 0.897 | 0.414 |

汇总：

- 25/25 均成功运行，但 SpeedUp 全部小于 1。
- 全部 Shape 的几何平均 SpeedUp 为 0.256，约等于 FlagGems 慢 3.91 倍。
- Qwen 10 个 Shape 的几何平均 SpeedUp 为 0.296，约等于慢 3.38 倍。
- 最好的是 Qwen `(1036,256,2048,128,8)`，SpeedUp 0.440，仍慢约 2.27 倍。
- 最差的是 285B prefill：Native 23.830 ms，FlagGems 486.631 ms，慢约 20.42 倍。

曾执行仓库名为 `--mode cudagraph` 的测试，框架在昇腾上映射为 torch_npu NPUGraph/ACL Graph。由于尚未确认目标 vllm-ascend 生产环境对 ACL Graph 的支持范围，该结果不作为当前生产性能验收依据。

## 7. 当前性能假设（待逐 kernel profiling 验证）

1. **大 Shape 主要是设备侧问题。** 标准 kernel 数据已远慢于 Native，不能只靠减少 Python/launch 开销解决。
2. **Grouped GEMM 是第一优先级。** 当前 INT8 `tl.dot`、M/N/K tile、跨 expert 调度和权重布局是否充分利用 Cube，需要结合逐 kernel 时间和 PipeUtilization 确认。
3. **大 N 的第二次量化没有融合。** 除 Qwen `I=128` 外都要写读 BF16 cache2；285B prefill 的 cache2 约为 65536 x 4096 BF16，单次写出约 512 MiB，后续量化还需读回并写 INT8。
4. **大 hidden 没走 down+weighted-sum 融合。** 当前只覆盖 hidden<=512，生产 decode 的 hidden=4096/7168 仍需 cache3 和独立归约。
5. **小 Shape 的 host 开销与设备效率是两个问题。** 小 operator 用例的改善不能替代 kernel 模式优化。
6. **Native 权重预处理可能是差距来源之一。** Native 使用 CANN grouped_matmul 及融合 grouped_matmul_swiglu_quant，并在加载阶段处理权重；需要对照其数据布局和实际调用，不应只继续盲调 Triton block size。

## 8. 后续工作原则

- 先采集代表性 Shape 的 Native/FlagGems 逐 kernel 数据和 AI Core PipeUtilization，再确定优先级。
- 对照仓库通用 INT8 fused_moe、Ascend grouped_matmul 和 vllm-ascend Native 调用链，区分 GEMM、量化、路由和归约成本。
- 每轮只改变一个主要变量，保留相同输入和 kernel 计时口径。
- 每次优化后重新运行 INT8 正确性测试和 25 个 Shape benchmark，不能用自定义小 Shape 或 operator 数据替代。
- 不放松误差、不固定输入指针、不通过缓存失效语义不明的权重预处理制造虚假收益。

## 9. 昇腾性能分析工具调研

本机环境：CANN 9.2.1、torch_npu 2.10.0.post7、FlagTree 0.7.2a1+ascend3.5、vllm-ascend 0.32.0rc1。

### 9.1 torch_npu.profiler

当前 benchmark 的 kernel 模式已经使用 `torch_npu.profiler`，读取 `kernel_details.csv` 并将一次调用内所有 kernel 的 `Duration(us)` 相加。配置包含：

- `ProfilerActivity.NPU`
- `AiCMetrics.PipeUtilization`
- `ProfilerLevel.Level1`
- `data_simplification=False`

适合当前逐 kernel 对比，因为与正式 benchmark 同源，不需要换算不同工具的统计口径。除耗时外，CSV 还提供 AIC MAC/Scalar/MTE1/MTE2/FixPipe、AIV Vector/Scalar/MTE2/MTE3、Block Num 和 Cube Utilization。

### 9.2 msprof

本机路径：`/usr/local/Ascend/cann-9.2.1/bin/msprof`。

`msprof --help` 确认支持：

- `--task-time`：任务时间与时间线。
- `--aic-metrics=ArithmeticUtilization`：Cube/Vector 指令耗时和占比。
- `--aic-metrics=PipeUtilization`：计算和搬运流水占比。
- `--aic-metrics=Memory` / `MemoryL0` / `MemoryUB`：主存储器、L0、UB 带宽。
- `--aic-metrics=L2Cache`：L2 命中情况。
- `--aic-metrics=ResourceConflictRatio`：资源冲突。
- `--sys-hardware-mem`：LLC/DDR/HBM 系统采样。

后续在量化问题修复后，对仍然落后的单个 GEMM 使用 ArithmeticUtilization、MemoryUB 和 L2Cache 深挖，避免一开始采集过多无关计数器。

官方说明：[PipeUtilization（计算单元和搬运单元耗时占比）](https://www.hiascend.com/document/detail/zh/canncommercial/80RC2/devaids/auxiliarydevtool/atlasopdev_16_0099.html)。

### 9.3 其他工具

- `msprof op` / `msopprof`：面向单算子调优和更详细的算子指标；当前先使用与应用 benchmark 同源的 torch_npu profiler。
- `npu-smi`：适合设备利用率、内存、功耗的粗粒度监控；本环境此前查询出现无输出，不作为逐 kernel 依据。
- 独立的 `msprof-analyze` 命令未安装。
- `do_bench_npu_per_call`：仓库已有微基准入口，适合单 kernel A/B，但不提供完整硬件计数器。

## 10. 代表 Shape 的逐 kernel Profiling

采集配置：每个实现预热 2 次，Profiler 内执行 3 次，按 kernel 名称汇总后除以 3。原始数据：

- 汇总：`.pytest_cache/ascend_int8_profiles/summary.json`
- 各 Shape/实现的原始 `kernel_details.csv`：`.pytest_cache/ascend_int8_profiles/<shape>/<implementation>/`

Profiler 输出有 schedule 警告，但所有总时间与此前正式 kernel benchmark 基本一致，可用于阶段归因。

### 10.1 分阶段耗时

单位均为 ms/次调用。

| Shape | 实现 | 首次路由/Gather+量化 | 第二次量化 | GEMM1 | GEMM2 | 最终归约 | 其他 | 总计 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mixtral (1,8,4096,14336,2) | Native | 0.010 | 0.004 | 两次 GMM 合计 0.296 | - | 0.003 | 0.012 | 0.325 |
| 同上 | FlagGems | 0.136 | 0.463 | 0.346 | 0.257 | 0.003 | 0.005 | 1.209 |
| DeepSeek (256,256,7168,2048,8) | Native | 0.063 | 融合在 GEMM1 | 4.990 | 2.449 | 0.027 | 0.088 | 7.618 |
| 同上 | FlagGems | 13.657 | 0.163 | 11.174 | 6.680 | 0.141 | 0.082 | 31.896 |
| Qwen (1036,256,2048,128,8) | Native | 0.101 | 融合在 GEMM1 | 0.199 | 0.168 | 0.040 | 0.060 | 0.569 |
| 同上 | FlagGems | 0.623 | 融合在 GEMM1 | 0.228 | 0.180 | 0.098 | 0.089 | 1.218 |
| Qwen (16384,256,2048,512,8) | Native | 0.744 | 融合在 GEMM1 | 2.018 | 1.383 | 0.687 | 0.058 | 4.890 |
| 同上 | FlagGems | 9.353 | 4.689 | 3.628 | 2.587 | 2.410 | 0.818 | 23.485 |
| 285B (8192,256,4096,4096,8) | Native | 0.493 | 融合在 GEMM1 | 15.799 | 6.646 | 0.546 | 0.058 | 23.542 |
| 同上 | FlagGems | 215.543 | 215.036 | 32.665 | 20.560 | 2.428 | 0.447 | 486.679 |

### 10.2 已证实的瓶颈

#### P0：wide quant 严重标量化

285B prefill 中：

- `_gather_quant_side_wide_kernel`：215.543 ms，AIV Scalar ratio 约 0.970，MTE2/MTE3 约 0.005/0.004。
- `_int8_quantize_per_token_wide_kernel`：215.036 ms，AIV Scalar ratio 约 0.971，MTE2/MTE3 约 0.007/0.003。
- 两者合计 430.579 ms，占总设备时间 88.5%。

这不是内存带宽自然限制，而是当前按行、运行时 K 循环的实现发生了严重标量化。285B 的约 20 倍慢首先是量化实现问题，不是 INT8 Cube 算力只有 Native 的 1/20。

Mixtral decode 提供了同 Shape 的直接证据：Native 未走融合 GMM，第二次量化与 FlagGems 都是 `[2,14336]`：

- Native DynamicQuant：0.003973 ms。
- FlagGems wide quant：0.462747 ms。
- 二者相差约 116 倍。

#### P0：首次量化对 top-k 重复计算

当前每个 routed row 独立执行 gather + amax + scale + division + round。相同原始 token 在 top-k=8 时重复量化 8 次，尽管其 INT8 值和 Scale 完全相同。

这不仅重复 Vector 计算，还重复读取 BF16 hidden states。应每个原始 token 只量化一次，再将同一 INT8 行写入 top-k 个排序后目标行。

#### P1：普通量化与最终归约也偏慢

Qwen `(16384,256,2048,512,8)`：

- 首次 gather+量化 9.353 ms，第二次量化 4.689 ms，合计 14.042 ms，占 FlagGems 总时间 59.8%。
- 最终 unsort+weighted sum 为 2.410 ms，Native unpermute 为 0.687 ms。

该 Shape 不能只修 wide quant；单行 single-pass 量化、复制策略和最终归约也要优化。

#### P1：GEMM 有约 2 倍差距，但不是最大 Shape 的首要矛盾

285B prefill：

- FlagGems GEMM1+GEMM2：53.225 ms。
- Native GEMM1+GEMM2：22.444 ms。
- 差距约 2.37 倍，而不是端到端看到的约 20 倍。

当前 FlagGems GEMM 的 Cube Utilization 约 94%，但 MTE2 ratio 约 0.91，AIC MAC ratio 约 0.41/0.33；Native 大 GEMM 的 Cube Utilization 约 99.7%，MAC ratio 约 0.57/0.66。说明当前 GEMM 更偏数据供给/搬运受限，需要改善数据复用、权重布局和流水，而不是只看“Cube 利用率很高”就认定已接近上限。

#### Qwen I=128 的 GEMM 已接近 Native

Qwen `(1036,256,2048,128,8)`：

- FlagGems 两次 GEMM 合计 0.408 ms。
- Native 两次 GEMM 合计 0.367 ms。

该路径优先修路由量化、排序和归约，就有机会明显改善；不需要先重写 GEMM 算法。

## 11. 可参考的仓库算法

### 11.1 vllm-ascend W8A8_DYNAMIC

Native 调用链：

```text
npu_moe_init_routing_v2（含首次动态量化）
-> grouped_matmul_swiglu_quant_weight_nz
-> npu_grouped_matmul
-> npu_moe_token_unpermute
```

权重加载阶段将 `[N,K]` 转置为 `[K,N]` 并转换 FRACTAL_NZ，Scale 另存 FP32。相关源码：

- `vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py:279`
- `vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py:415`
- `vllm_ascend/ops/fused_moe/token_dispatcher.py:409`

### 11.2 仓库通用 INT8 MoE

可复用或参考：

- `scaled_int8_quant.py` 使用 `tldevice.nearbyint` 做 round-to-nearest-even，而当前 MoE 量化使用 floor/fraction/odd 的手写舍入链。
- `scaled_int8_quant.py` 提供 main+tail、单次全局读取、分块量化等结构。
- 通用 `fused_moe.py` 有 `K_DIVISIBLE_BY_BLOCK_K`、`N_DIVISIBLE_BY_BLOCK_N`，可在对齐 Shape 消除 mask。
- 通用 `PAIR_GATE_UP_DOT` 提供 gate/up 单个大 dot 的候选结构；当前 Ascend 专用实现是共享 A、两个独立 dot。
- `DIRECT_SUM` 只安全用于 top-k=1，不能直接套到当前 top-k=2/8 的固定顺序语义。

### 11.3 Ascend A5 融合算子

虽然目标是 A5/950DT，不能直接假设 910B4 配置相同，但其已测约束对算法设计有参考价值：

- `swiglu_group_quant.py`：多行 tile、persistent row walk、列块选择和 UB 容量约束。
- 非 2 次幂行宽使用重叠尾块，避免窄列 mask 导致 DMA descriptor 性能悬崖。
- `grouped_matmul_swiglu_quant_v2.py`：`//`、`%` 应作用于裸 `tl.arange`，否则可能退化成逐元素 gather，实测可慢 17-37 倍。
- A 侧 padded/mask-free、Scale 无 mask、权重 NZ 地址公式、L0C 双累加器容量计算均可作为 INT8 版本的设计参考。
- 这些数值和 tile 必须在 910B4 重新测量，不能直接复制 A5 配置。

## 12. 提议的优化方案（待评审，尚未实施）

### 阶段一：先修动态量化，预期是最大收益来源

1. 为量化建立独立 microbenchmark，覆盖 H=128/512/2048/4096/7168/14336，M 包含 decode 和大 prefill。
2. 将 wide quant 的 K 改为编译期常量，实验 static loop、main+tail/重叠尾块，消除当前运行时循环和无效 mask。
3. 参考 A5 的多行/persistent row walk，按 UB 容量选择 ROWS x COLS，避免单行 program 的标量调度开销。
4. 单独验证 `tldevice.nearbyint` 能否替代手写 round 链；必须覆盖 halfway、NaN、Inf、零、饱和和 BF16/FP16，不能默认数值等价。
5. 首次量化改为“每个原始 token 只量化一次”：
   - 排序阶段同时生成 inverse permutation 和 sorted weights，或用一个轻量侧表 kernel。
   - 每个原始 token 计算一次 Q 和 Scale。
   - 按 inverse permutation 将 Q/Scale scatter 到 top-k 个 routed rows。
   - 保持完全相同的 amax、epsilon、除法和舍入语义。
6. 第二次量化复用相同的向量化结构；不再让所有大 N 路径进入当前 wide quant。

阶段门槛：量化不再是 285B/Mixtral 的主导项；全量精度通过后再进入 GEMM 优化。

### 阶段二：优化排序侧表和最终归约

1. 将 inverse permutation、sorted weights 尽量并入已有 align/scatter，避免额外小 kernel。
2. 优化 `_moe_unsort_weighted_sum_kernel` 的多行调度和连续读写，保持 top-k 固定求和顺序。
3. 对生产 decode 重新评估 direct down+router weight+sum：当前 hidden<=512 的限制排除了 H=4096/7168；应只扩展小 routed-row 数路径，不用于大 prefill。
4. top-k>1 不使用无序 atomic direct sum 冒充等价优化。

### 阶段三：在量化修复后重新 Profile GEMM

每轮只测试一个主要变量：

1. 对齐 Shape 的 K/N mask 消除。
2. `al.compile_hint(..., "dot_pad_only_k")`。
3. `tl.dot(..., acc)` 与 `acc += tl.dot(...)` 的编译结果对比。
4. 共享 A 双 dot 与 pair gate/up dot 的 A/B。
5. `[N,K]+transpose` 与 `[K,N]` 权重方向；先在 microbenchmark 验证，收益成立才设计正式 prepack 接口。
6. 根据 MAC/MTE/L2 指标分别调 DeepSeek 小 M/group 和 285B 大 M/group，不共用一套 tile。
7. 对仍然落后的 GEMM 再采集 ArithmeticUtilization、MemoryUB、L2Cache。

权重预处理不能在 benchmark 中按裸指针永久缓存；必须放在正式加载流程或有明确版本/失效语义的接口中。

### 阶段四：重新评估大 N 的 GEMM1+SwiGLU+quant 融合

当前大 N 融合需要跨 N tile 的 per-token amax，直接单 kernel 化容易引入全局同步、重复计算或大中间 buffer。阶段一完成后，如果第二次量化仍占显著比例，再评估：

- persistent M-row、多 N tile 两阶段 epilogue；
- 轻量 amax 侧表 + 第二量化 kernel；
- 自定义 Ascend C/TLE 融合实现。

不再把“大 N 全融合”作为第一步，因为 Profiling 已证明当前首先是量化 kernel 本身低效。

### 验证与验收

- 每轮先跑量化边界测试、INT8 Native 直接对拍和现有 10 组正确性测试。
- 性能以 25 个标准 Shape 的 `--mode kernel` 为准，operator 仅作辅助。
- 关键里程碑跑完整 25 Shape，记录每组 Native/FlagGems/SpeedUp 和几何平均值。
- 最低验收仍按仓库规则：关键 Shape SpeedUp >= 0.9，且其他 active Shape 无明显回归。
- 原 20x 作为探索目标保留，但当前没有证据承诺可以实现；先消除已证实的 116 倍量化异常和约 2.4 倍 GEMM 差距。

## 13. 阶段一实施结果：动态量化与 token-once scatter

本节记录方案评审后实际实施的阶段一修改。GEMM 算法和 tile 未改动。

### 13.1 保留的实现

1. 第二次量化新增 Ascend 专用 `_int8_quantize_rows_kernel`：
   - K 为编译期常量，wide 路径使用 `BLOCK_K=1024`。
   - 非整齐行宽使用重叠尾块，避免窄列 mask。
   - `K<2048` 使用多行 tile；`K=2048` 因 UB 限制保留原 single-pass。
   - 保持原 amax、NaN、epsilon、`tl.div_rn` 和 round-to-even 语义。
2. 首次量化改为每个原始 token 只计算一次：
   - `_routing_side_table_kernel` 生成 inverse permutation 和 sorted weights。
   - `_quantize_scatter_int8_kernel` 处理可多行的小列宽。
   - `_quantize_scatter_int8_single_kernel` 处理 H=2048 及 wide 行宽，避开二维单行 scatter 的编译器 rank mismatch。
   - 同一 INT8 行和 Scale 直接写入 top-k 个 routed rows。
3. `topk数量<=32 && hidden<=2048` 的小 decode 融合路径保持不变。
4. 删除已被替代的旧 per-routed-row gather 量化 kernel。

### 13.2 编译器实验与回退

- `BLOCK_K=2048、ROWS=2` 需要约 360 KiB UB，超过当前 910B4 的 192 KiB 可用量，已回退。
- 即使 `ROWS=1`，K=2048 的通用二维 kernel 仍因临时 buffer 超 UB，因此该列宽保留旧 single-pass。
- 二维 `ROWS=1` scatter store 触发 FlagTree `bufferization.materialize_in_destination` rank mismatch，改用一维单 token kernel。
- `tldevice.nearbyint` 在当前 Ascend FlagTree 上编译返回 `None`，不能使用；已恢复原 round-to-even 链。

### 13.3 独立量化结果

所有保留路径均先与旧实现做 INT8 和 Scale 逐位对拍。

| 量化输入 | 旧实现 (ms) | 新实现 (ms) | 延迟降低 |
|---|---:|---:|---:|
| [2,14336] wide quant | 0.462464 | 0.028236 | 16.38x |
| [65536,4096] wide quant | 215.020356 | 13.253352 | 16.22x |
| [131072,512] 多行 quant | 4.617140 | 2.030752 | 2.27x |

### 13.4 代表 Shape 的 Profile 变化

下表使用修改前 Native/FlagGems 与阶段一 FlagGems 的同一 Profiler 口径。Qwen I=512 的第二次多行量化是在该轮 Profile 后追加，完整 25 Shape 表包含该项最终收益。

| Shape | 修改前 FlagGems (ms) | 阶段一 FlagGems (ms) | 延迟降低 |
|---|---:|---:|---:|
| Mixtral (1,8,4096,14336,2) | 1.209293 | 0.658607 | 1.84x |
| DeepSeek (256,256,7168,2048,8) | 31.895813 | 18.336473 | 1.74x |
| Qwen (1036,256,2048,128,8) | 1.217640 | 0.747573 | 1.63x |
| Qwen (16384,256,2048,512,8) | 23.485227 | 16.026153 | 1.47x |
| 285B (8192,256,4096,4096,8) | 486.679233 | 71.396933 | 6.82x |

285B 的两个 215 ms wide quant 已变为：

- 首次 token-once scatter：1.649 ms，另有侧表 0.418 ms。
- 第二次 wide quant：13.281 ms。

Qwen I=512 的首次 gather+量化由 9.353 ms 降为 scatter 1.159 ms + 侧表 0.798 ms。剩余主要项为第二次量化、GEMM 和最终归约。

### 13.5 最终正确性与静态检查

```text
6 个量化专项 + 6 个原 INT8 + 4 个 Native 直接对拍：
16 passed in 123.22s
```

专项覆盖：

- 多行与单行 scatter。
- 单 kernel 和并行 expert 排序。
- H=128/2048/4096/7168 和非整齐 H=2560。
- top-k=2/8。
- halfway、零、正负 Inf、NaN、signed zero。

静态检查：

```text
python -m py_compile：通过
git diff --check：通过
行宽与尾随空白检查：通过
no-torch-fallback：checked 2 files, 0 violation(s)
```

### 13.6 完整 25 Shape 的最终 kernel 结果

执行：

```bash
PYTHONPATH="src:$PYTHONPATH" ASCEND_RT_VISIBLE_DEVICES=2 \
pytest -q -s benchmark/test_fused_moe_int8.py --mode kernel \
  --record json --output .pytest_cache/fused_moe_int8_25_kernel_stage1.json
# 1 passed in 402.75s
```

若需要在终端直接看到逐项表格，pytest 命令需加 `--confcutdir=benchmark`。

原始结果：`.pytest_cache/fused_moe_int8_25_kernel_stage1.json`。

| Shape `(M,E,H,I,K)` | Native (ms) | 修改前 (ms) | 阶段一 (ms) | 原 SpeedUp | 新 SpeedUp | 延迟降低 |
|---|---:|---:|---:|---:|---:|---:|
| (1,8,4096,14336,2) | 0.342 | 1.202 | 0.655 | 0.274 | 0.522 | 1.84x |
| (4,8,4096,14336,2) | 0.610 | 2.223 | 1.373 | 0.371 | 0.444 | 1.62x |
| (16,8,4096,14336,2) | 0.995 | 2.790 | 2.222 | 0.360 | 0.448 | 1.26x |
| (64,8,4096,14336,2) | 1.030 | 5.260 | 2.827 | 0.196 | 0.364 | 1.86x |
| (128,8,4096,14336,2) | 1.047 | 7.048 | 3.149 | 0.150 | 0.333 | 2.24x |
| (256,8,4096,14336,2) | 1.097 | 11.016 | 3.798 | 0.099 | 0.289 | 2.90x |
| (512,8,4096,14336,2) | 1.788 | 19.206 | 4.622 | 0.094 | 0.387 | 4.15x |
| (1,256,7168,2048,8) | 0.342 | 0.895 | 0.655 | 0.370 | 0.521 | 1.37x |
| (4,256,7168,2048,8) | 1.020 | 2.490 | 2.231 | 0.421 | 0.457 | 1.12x |
| (16,256,7168,2048,8) | 3.040 | 7.872 | 6.910 | 0.383 | 0.440 | 1.14x |
| (64,256,7168,2048,8) | 6.483 | 18.502 | 15.095 | 0.353 | 0.429 | 1.23x |
| (128,256,7168,2048,8) | 7.340 | 24.063 | 17.406 | 0.304 | 0.422 | 1.38x |
| (256,256,7168,2048,8) | 7.544 | 31.805 | 18.305 | 0.238 | 0.412 | 1.74x |
| (1036,256,2048,128,8) | 0.506 | 1.215 | 0.743 | 0.440 | 0.682 | 1.64x |
| (4435,256,2048,128,8) | 1.539 | 4.233 | 2.263 | 0.367 | 0.680 | 1.87x |
| (4108,256,2048,128,8) | 1.379 | 3.896 | 2.091 | 0.352 | 0.659 | 1.86x |
| (13422,256,2048,128,8) | 3.597 | 12.275 | 6.229 | 0.293 | 0.577 | 1.97x |
| (16384,256,2048,128,8) | 4.361 | 14.800 | 7.468 | 0.295 | 0.584 | 1.98x |
| (1036,256,2048,512,8) | 0.882 | 2.582 | 1.954 | 0.340 | 0.451 | 1.32x |
| (4435,256,2048,512,8) | 1.897 | 7.267 | 4.574 | 0.262 | 0.415 | 1.59x |
| (4108,256,2048,512,8) | 1.791 | 6.658 | 4.187 | 0.268 | 0.428 | 1.59x |
| (13422,256,2048,512,8) | 4.134 | 19.439 | 11.310 | 0.214 | 0.365 | 1.72x |
| (16384,256,2048,512,8) | 4.886 | 23.444 | 13.307 | 0.207 | 0.367 | 1.76x |
| (8192,256,4096,4096,8) | 23.765 | 486.631 | 71.322 | 0.049 | 0.333 | 6.82x |
| (1,256,4096,4096,8) | 0.366 | 0.897 | 0.648 | 0.414 | 0.565 | 1.38x |

汇总：

- 25/25 Shape 的 FlagGems 延迟均下降，无性能回退。
- 全部 Shape 的 SpeedUp 几何平均值：0.256 -> 0.451。
- Qwen 10 个 Shape 的 SpeedUp 几何平均值：0.296 -> 0.506。
- 最好为 Qwen `(1036,256,2048,128,8)`，SpeedUp 0.682。
- 285B prefill 从慢约 20.4 倍改善为慢约 3.0 倍，但仍未达到 Native。
- 阶段一达到预期方向，但性能验收尚未通过，不能宣称完成 20x 或 Native parity。

### 13.7 下一阶段依据

1. Qwen I=128 的 GEMM 已接近 Native，优先优化侧表、最终归约和剩余路由开销。
2. Qwen I=512 的第二次量化独立耗时仍约 2.03 ms，可继续研究多行 tile，但应避免再次盲调 UB 边界。
3. 大 Shape GEMM 仍有约 2 倍差距，需在量化修复后的新 Profile 上开展对齐 mask、compile hint、dot 累加形式、权重布局和 L2/MTE 分析。
4. 大 batch 侧表 kernel 在 Qwen I=512 Profile 中约 0.798 ms，可评估并入已有 align chunkscatter，消除单独 launch 和重复读写。
5. 最终归约仍明显慢于 Native unpermute，是阶段二的直接目标。

## 14. 阶段二实施结果：路由侧表与最终归约

阶段二按独立 trial 验证，保留有效修改，回退所有慢路径。GEMM 仍未改动。

### 14.1 未保留的实验

#### align 与侧表融合

将 inverse permutation 和 sorted weights 写入已有 chunkscatter，虽然结果逐位正确，但独立 align 性能为：

| Token/Expert/TopK | 分离实现 (ms) | 融合实现 (ms) | 分离/融合 |
|---|---:|---:|---:|
| 1036/256/8 | 0.143796 | 0.165348 | 0.870 |
| 16384/256/8 | 1.585270 | 1.837978 | 0.863 |
| 8192/256/8 | 0.870372 | 0.974516 | 0.893 |

融合慢约 13%～16%，已完整回退。原因是排序 kernel 增加 scatter 写后的代价超过省掉的侧表 launch。

#### multi-token 最终归约

- `TOKENS=4、BLOCK_N=256`：窄列 DMA 导致约 2.4～9 倍回退。
- `TOKENS=2、BLOCK_N=1024`：小 batch 仍慢约 27%，最大 batch 仅约 1% 波动。
- 不保留 multi-token 路径。

#### 生产宽度 direct down

Mixtral decode 形状的 W2 计算：

- grouped down + unsort：0.237820 ms。
- direct down：2.962716 ms。
- direct 慢约 12.5 倍，且中间精度路径不同需要额外评估。

因此不扩大 direct down 的 H/I 限制。

### 14.2 保留的归约优化

1. K 改为编译期常量，加入连续地址提示。
2. 对整除 Shape 消除 N mask；非整除 Shape 保留 masked path。
3. `BLOCK_N=min(4096,next_power_of_2(H))`，保持单 token 内固定 top-k 累加顺序。

独立归约结果：

| 输入 `(M,H,top-k)` | 原配置 (ms) | 新配置 (ms) | 收益 |
|---|---:|---:|---:|
| (1036,2048,8) | 0.090352 | 0.049658 | 1.82x |
| (16384,2048,8) | 2.413606 | 1.341576 | 1.80x |
| (8192,4096,8) | 2.414210 | 0.776498 | 3.11x |
| (256,7168,8) | 0.079324 | 0.045112 | 1.76x |

其中对齐去 mask 本身约 1.8%～3.6%；主要收益来自更宽连续列块。Mixtral 小 batch top-k=2 的独立归约也提升 2.2～3.7 倍。

### 14.3 删除 sorted_weights 物化

原流程先执行：

```text
original topk_weights
-> sorted_weights
-> 最终归约按 sorted position 读回
```

实际上最终归约可以直接读取 `topk_weights[token * top_k + slot]`。因此删除：

- small decode align 中的 sorted weights 写。
- 独立侧表中的 weights gather/store。
- sorted_weights workspace。
- 最终归约中的 sorted weights 回读。

量化侧表现在只生成 inverse permutation，数值语义不变。

代表 Shape 全算子复测：

- Qwen I=128：0.703 -> 0.675 ms。
- Qwen I=512：12.289 -> 12.039 ms。
- 285B：基本持平。

### 14.4 正确性与静态检查

```text
6 个量化专项 + 5 个归约专项 + 6 个原 INT8 + 4 个 Native 直接对拍：
21 passed in 139.67s
```

归约专项覆盖 H=128/2048/2560/4096/7168、top-k=2/4/8、整除和非整除行宽，并与 masked 原顺序实现逐位一致。

无 Torch compute fallback、Python 语法和 `git diff --check` 均通过。

### 14.5 阶段二最终完整 25 Shape 结果

执行：

```bash
PYTHONPATH="src:$PYTHONPATH" ASCEND_RT_VISIBLE_DEVICES=2 \
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json \
  --output .pytest_cache/fused_moe_int8_25_kernel_stage2_final.json
# 1 passed in 348.22s
```

原始结果：`.pytest_cache/fused_moe_int8_25_kernel_stage2_final.json`。

| Shape `(M,E,H,I,K)` | Native (ms) | 阶段一 (ms) | 阶段二 (ms) | 最终 SpeedUp |
|---|---:|---:|---:|---:|
| (1,8,4096,14336,2) | 0.325 | 0.655 | 0.657 | 0.494 |
| (4,8,4096,14336,2) | 0.614 | 1.373 | 1.378 | 0.445 |
| (16,8,4096,14336,2) | 1.004 | 2.222 | 2.224 | 0.452 |
| (64,8,4096,14336,2) | 1.021 | 2.827 | 3.017 | 0.338 |
| (128,8,4096,14336,2) | 1.051 | 3.149 | 2.800 | 0.375 |
| (256,8,4096,14336,2) | 1.097 | 3.798 | 3.653 | 0.300 |
| (512,8,4096,14336,2) | 1.700 | 4.622 | 4.463 | 0.381 |
| (1,256,7168,2048,8) | 0.334 | 0.655 | 0.653 | 0.511 |
| (4,256,7168,2048,8) | 1.054 | 2.231 | 2.235 | 0.472 |
| (16,256,7168,2048,8) | 2.986 | 6.910 | 6.755 | 0.442 |
| (64,256,7168,2048,8) | 6.544 | 15.095 | 15.231 | 0.430 |
| (128,256,7168,2048,8) | 7.420 | 17.406 | 17.552 | 0.423 |
| (256,256,7168,2048,8) | 7.582 | 18.305 | 18.286 | 0.415 |
| (1036,256,2048,128,8) | 0.530 | 0.743 | 0.685 | 0.774 |
| (4435,256,2048,128,8) | 1.555 | 2.263 | 1.949 | 0.798 |
| (4108,256,2048,128,8) | 1.398 | 2.091 | 1.824 | 0.767 |
| (13422,256,2048,128,8) | 3.606 | 6.229 | 5.107 | 0.706 |
| (16384,256,2048,128,8) | 4.365 | 7.468 | 6.094 | 0.716 |
| (1036,256,2048,512,8) | 0.875 | 1.954 | 1.889 | 0.463 |
| (4435,256,2048,512,8) | 1.904 | 4.574 | 4.258 | 0.447 |
| (4108,256,2048,512,8) | 1.787 | 4.187 | 3.834 | 0.466 |
| (13422,256,2048,512,8) | 4.126 | 11.310 | 10.188 | 0.405 |
| (16384,256,2048,512,8) | 4.881 | 13.307 | 12.021 | 0.406 |
| (8192,256,4096,4096,8) | 23.614 | 71.322 | 69.601 | 0.339 |
| (1,256,4096,4096,8) | 0.370 | 0.648 | 0.648 | 0.572 |

汇总：

- 相对最初实现，25/25 Shape 仍全部改善。
- 全部 Shape SpeedUp 几何平均：最初 0.256 -> 阶段一 0.451 -> 阶段二 0.476。
- Qwen SpeedUp 几何平均：最初 0.296 -> 阶段一 0.506 -> 阶段二 0.573。
- 最好为 Qwen `(4435,256,2048,128,8)`，SpeedUp 0.798。
- Qwen I=128 五个 Shape 相对阶段一改善约 8%～23%。
- 285B prefill 相对最初从 486.631 ms 降为 69.601 ms，降低约 6.99 倍；但仍只有 Native SpeedUp 0.339。
- 阶段一/二跨进程数据仍受随机路由和运行波动影响，个别 Mixtral 点出现反复；独立归约微基准用于确认该 kernel 本身没有回退。
- 当前仍未达到 Native parity，下一阶段必须解决 GEMM 和第二次量化等剩余主导项。

## 15. 阶段三实施结果：Grouped GEMM 深度实验

阶段三逐项验证了对齐、编译提示、dot 累加形式、权重布局、gate/up pair dot 和 K 调度。所有实验先检查 INT32/INT8/Scale 输出一致性，再测 GEMM 级设备时间。

**最终没有获得可保留的 GEMM 收益，所有实验开关和分支均已清理，生产实现保持阶段二版本。**

### 15.1 aligned 与 compile hint

Qwen `(1036,256,2048,128,8)`：

| GEMM | Baseline (ms) | Aligned (ms) |
|---|---:|---:|
| Fused GEMM1 | 0.175456 | 0.174712 |
| Down | 0.168836 | 0.168492 |

285B：

| GEMM | Baseline (ms) | Aligned (ms) |
|---|---:|---:|
| GEMM1 | 32.609840 | 32.583573 |
| Down | 20.409987 | 20.409873 |

收益不足 0.5%，大 GEMM 接近 0.1%，不保留。

`al.compile_hint(..., "dot_pad_only_k")` 在两种 INT8 GEMM 上均触发 MLIR bytecode 解析错误，不能编译，不保留。实验使用独立 `TRITON_CACHE_DIR` 验证了 baseline 和 aligned 均可正常编译，排除缓存损坏假设。

### 15.2 dot 累加器入参

285B 使用 `tl.dot(..., acc=accumulator)`：

| GEMM | Baseline (ms) | acc 形式 (ms) |
|---|---:|---:|
| GEMM1 | 32.609840 | 32.600447 |
| Down | 20.409987 | 20.405387 |

差异约 0.03%，不保留。

### 15.3 `[K,N]` 权重预转置

权重转置在计时外完成，只评估布局本身，没有隐藏生产调用的转置成本。

Qwen：

| GEMM | `[N,K]` (ms) | `[K,N]` (ms) |
|---|---:|---:|
| Fused GEMM1 | 0.178712 | 0.325604 |
| Down | 0.164668 | 0.168556 |

285B：

| GEMM | `[N,K]` (ms) | `[K,N]` (ms) |
|---|---:|---:|
| GEMM1 | 32.506727 | 40.562147 |
| Down | 20.349533 | 23.314106 |

`[K,N]` 在 Qwen 融合 GEMM1 上慢约 1.82 倍，在 285B 上也明确回退。说明 `tl.trans(b)` 不是当前主要瓶颈，不引入额外权重副本或 prepack 接口。

### 15.4 gate/up pair dot

pair dot 将两次 dot 合并为一个更宽 dot，但编译需要 8,830,976 bits（约 1.10 MiB）UB，当前可用量为 1,572,864 bits（192 KiB）。属于结构性不可行，不再通过缩小 tile 扫描。

### 15.5 顺序 K 与旋转 K

285B：

| GEMM | 旋转 K (ms) | 顺序 K (ms) |
|---|---:|---:|
| GEMM1 | 32.763553 | 32.758960 |
| Down | 20.515027 | 20.581700 |

收益在噪声范围，不保留。

### 15.6 清理后的最终回归

所有 aligned/hint/acc/KN/pair/rotate 实验参数和 kernel 分支均已删除，独立实验编译缓存也已清理。

```text
21 passed
完整 25 Shape kernel benchmark：1 passed in 307.46s
no-torch-fallback：0 violations
```

原始结果：`.pytest_cache/fused_moe_int8_25_kernel_stage3.json`。

| 指标 | 阶段二 | 阶段三清理后 |
|---|---:|---:|
| 全部 25 Shape SpeedUp 几何平均 | 0.475673 | 0.477735 |
| 全部 25 Shape SpeedUp 算术平均 | 0.493541 | 0.496332 |
| Qwen SpeedUp 几何平均 | 0.572863 | 0.576591 |
| Qwen SpeedUp 算术平均 | 0.594911 | 0.598157 |

阶段二到阶段三清理后的 FlagGems 延迟比几何平均约为 1.002，即差异约 0.2%，属于运行波动，不能宣称阶段三有性能提升。

### 15.7 阶段三结论与后续方向

- 简单 Triton mask、dot 写法、K 顺序调整无法解决当前 GEMM 差距。
- 原 `[N,K]` 权重布局优于实验的 `[K,N]`，Native NZ 的优势不能通过普通转置复现。
- pair dot 和已有大 tile 受 UB/L0C 限制，继续盲目调整 tile 没有依据。
- 后续需要转向大 N 融合、第二次量化、显式 Cube/TLE 流水或 Ascend C 级别实现，并重新评估投入与收益。
- 当前最佳正式性能仍以阶段二/阶段三清理后的同一份实现为准，性能验收尚未通过。

## 16. 阶段四：大 N 的 amax 侧表与第二次量化

### 16.1 修改前重新 Profile

阶段三清理后的实现仍对 `I>512` 路径写出 BF16 cache2，再由 `_int8_quantize_rows_kernel` 两次读取：第一次计算全行 amax，第二次生成 INT8。当前 Profile 为：

| Shape | GEMM1+SwiGLU (ms) | Down GEMM (ms) | 第二次量化 (ms) | 总设备时间 (ms) |
|---|---:|---:|---:|---:|
| Qwen (16384,256,2048,512,8) | 3.634847 | 2.552907 | 2.054000 | 12.057513 |
| 285B (8192,256,4096,4096,8) | 32.484313 | 20.538013 | 13.285247 | 69.396380 |

第二次量化分别占总设备时间约 17.0% 和 19.1%，仍是明确优化目标；但 285B 两次 GEMM 合计约 53 ms，量化优化不能替代 GEMM 优化。

### 16.2 轻量 amax 侧表方案

本轮只改变第二次量化的 amax 来源：

1. GEMM1 的每个 N tile 在已有 SwiGLU epilogue 中将结果转换为存储精度，计算该 tile 的 amax 和 NaN 项。
2. 两张侧表按 `[routed_rows, num_n_tiles]` 保存 FP32 统计，不改变 GEMM tile、权重布局或累加顺序。
3. 第二次量化先归约很小的侧表，再仅读一遍 BF16 cache2 生成 INT8；保留原 epsilon、`tl.div_rn`、round-to-even、NaN/Inf 和重叠尾块语义。
4. `I<=512` 的既有全融合路径不变；不为非生产组合 `I=2048 + stats` 扩大 UB，该组合实验需要 2,752,512 bits，超过当前 1,572,864 bits 可用量。

新增 `_quantize_int8` 直接对拍测试，覆盖 512/4096/5136/14336 列、零行、NaN、Inf、signed zero 和舍入边界；与原有测试合计 25 组通过。

### 16.3 代表 Shape 的单独实验

| Shape | 指标 | 原实现 (ms) | 全部大 N 启用侧表 (ms) | 变化 (ms) |
|---|---|---:|---:|---:|
| Qwen I=512 | GEMM1+SwiGLU | 3.634847 | 4.736400 | +1.101553 |
| 同上 | 第二次量化 | 2.054000 | 1.865480 | -0.188520 |
| 同上 | 总设备时间 | 12.057513 | 12.977773 | +0.920260 |
| 285B prefill | GEMM1+SwiGLU | 32.484313 | 32.714060 | +0.229747 |
| 同上 | 第二次量化 | 13.285247 | 8.662447 | -4.622800 |
| 同上 | 总设备时间 | 69.396380 | 64.922860 | -4.473520 |

285B 的量化节省约 4.62 ms，GEMM 统计仅增加约 0.23 ms，总时间下降约 6.4%。Qwen I=512 的量化仅减少约 0.19 ms，但统计使 GEMM 增加约 1.10 ms，因此不能按“大 N”无差别启用。

正式路径使用 `I>=4096 && routed_rows>=128`。侧表 GEMM 和侧表量化分别使用独立 kernel，原 GEMM、原量化和 `I<=512` 全融合 kernel 保持原实现，避免未命中路径受新增参数或死分支影响。Mixtral 小 M 只有极少 routed rows，随机 expert 分布会改变各 group 的 tile 数和 persistent 调度；不同进程生成的新路由可使 M=4 的总时间在约 1.38～1.67 ms 间变化，不能把跨进程单点差异全部归因于侧表。

### 16.4 最终正确性与 25 Shape 回归

```text
25 passed in 113.87s
完整 25 Shape kernel benchmark：1 passed in 373.02s
no-torch-fallback：0 violations
```

原始结果：`.pytest_cache/fused_moe_int8_25_kernel_stage4_final.json`；修改前 Profile：`.pytest_cache/ascend_int8_profiles_stage4/summary.json`；侧表实验 Profile：`.pytest_cache/ascend_int8_profiles_stage4_stats/summary.json`。

| Shape (M,E,H,I,K) | Native (ms) | FlagGems (ms) | SpeedUp | 相对阶段三 FlagGems 延迟 |
|---|---:|---:|---:|---:|
| (1,8,4096,14336,2) | 0.322175 | 0.650959 | 0.494924 | 1.0094x |
| (4,8,4096,14336,2) | 0.817423 | 1.669407 | 0.489649 | 1.2117x |
| (16,8,4096,14336,2) | 1.003451 | 2.223589 | 0.451275 | 1.1233x |
| (64,8,4096,14336,2) | 1.030627 | 3.065387 | 0.336214 | 1.0401x |
| (128,8,4096,14336,2) | 1.055098 | 3.114001 | 0.338824 | 1.0071x |
| (256,8,4096,14336,2) | 1.098240 | 3.560149 | 0.308481 | 0.9325x |
| (512,8,4096,14336,2) | 1.745557 | 4.372268 | 0.399234 | 0.9436x |
| (1,256,7168,2048,8) | 0.336751 | 0.645458 | 0.521724 | 1.0037x |
| (4,256,7168,2048,8) | 1.000682 | 2.157657 | 0.463782 | 1.0369x |
| (16,256,7168,2048,8) | 2.983399 | 6.754117 | 0.441716 | 0.9544x |
| (64,256,7168,2048,8) | 6.468949 | 14.987905 | 0.431611 | 0.9875x |
| (128,256,7168,2048,8) | 7.350606 | 17.390187 | 0.422687 | 0.9870x |
| (256,256,7168,2048,8) | 7.593799 | 18.248530 | 0.416132 | 1.0005x |
| (1036,256,2048,128,8) | 0.555449 | 0.674957 | 0.822940 | 0.9865x |
| (4435,256,2048,128,8) | 1.550045 | 1.952526 | 0.793867 | 1.0011x |
| (4108,256,2048,128,8) | 1.394589 | 1.809309 | 0.770785 | 1.0022x |
| (13422,256,2048,128,8) | 3.602819 | 5.106267 | 0.705568 | 0.9992x |
| (16384,256,2048,128,8) | 4.392179 | 6.091799 | 0.720999 | 0.9982x |
| (1036,256,2048,512,8) | 0.898250 | 1.874542 | 0.479184 | 1.0044x |
| (4435,256,2048,512,8) | 1.906683 | 4.238367 | 0.449863 | 1.0016x |
| (4108,256,2048,512,8) | 1.794879 | 3.847785 | 0.466471 | 0.9990x |
| (13422,256,2048,512,8) | 4.139777 | 10.149885 | 0.407864 | 0.9974x |
| (16384,256,2048,512,8) | 4.873973 | 12.012453 | 0.405743 | 1.0009x |
| (8192,256,4096,4096,8) | 23.655017 | 64.951316 | 0.364196 | 0.9374x |
| (1,256,4096,4096,8) | 0.385998 | 0.651526 | 0.592452 | 1.0072x |

| 指标 | 阶段三 | 阶段四最终 |
|---|---:|---:|
| 全部 25 Shape SpeedUp 几何平均 | 0.477735 | 0.481231 |
| 全部 25 Shape SpeedUp 算术平均 | 0.496332 | 0.499847 |
| Qwen 10 Shape SpeedUp 几何平均 | 0.576591 | 0.579388 |
| Qwen 10 Shape SpeedUp 算术平均 | 0.598157 | 0.602328 |

285B prefill 的 FlagGems 延迟从阶段三 69.285959 ms 降为 64.951316 ms，下降约 6.26%；SpeedUp 从 0.348399 提升到本轮 0.364196。最高 SpeedUp 仍是 Qwen `(1036,256,2048,128,8)`，本轮为 0.822940。

全部 25 Shape 的 FlagGems 延迟几何平均相对阶段三为 1.0055，即没有全量净收益。SpeedUp 均值同时受每轮 Native 输入和延迟变化影响，不能把 0.477735 到 0.481231 全部解释为候选实现收益。Mixtral M=4/16 的跨轮差异尤其受到随机路由影响；独立恢复原 kernel 后 M=4 仍可测得约 1.67 ms，已确认该差异不能简单归因于侧表分支。

### 16.5 阶段四结论

- 轻量侧表对大 prefill 有效，285B 第二次量化从 13.285247 ms 降为 8.662447 ms，计入 GEMM 统计开销后总设备时间下降约 6.4%。
- 该方案仍写一次并读一次 BF16 cache2，不是完整的 GEMM1+SwiGLU+quant 单 kernel 融合；Qwen I=512 的统计开销大于量化收益，因此不启用。
- 小 M/decode 保留原路径；侧表只用于 `I>=4096 && routed_rows>=128`，原路径使用独立原 kernel。
- 正确性通过，但所有 Shape 仍慢于 Native，最低 SpeedUp>=0.9 的验收门槛尚未达到，20x 目标远未实现。
- 后续若继续缩小差距，应转向真正的融合 epilogue、显式 Cube/TLE 流水或 Ascend C；继续复制轻量统计不能解决 285B 约 53 ms 的 GEMM 主瓶颈。

## 17. Native 与 FlagGems 全量性能分布分析

### 17.1 采集口径与阶段定义

本轮对完整 25 Shape 分别采集 Native 和 FlagGems Profile，共 50 份。每个 Shape 只生成一次输入，两边使用完全相同的 hidden states、INT8 权重、scale 和路由；两边各预热 2 次，Profiler 内执行 5 次。数值为每次调用的设备 kernel 时间之和，与 `--mode kernel` 口径一致，不包含 Python/host launch 时间和权重加载预处理。

采集环境为 Ascend 910B4、CANN 9.2.1、torch_npu 2.10.0.post7，开启 Level1 PipeUtilization。原始数据位于 `.pytest_cache/ascend_int8_distribution/summary.json`，完整阶段表位于 `stage_summary.csv` 和 `stage_summary.json`，家族汇总位于 `family_summary.csv`。

统一阶段定义：

- `Route+Q1`：expert 路由、token 排序/散射和第一次动态量化。Native 的首次量化包含在 `MoeInitRoutingV3` 内；FlagGems 包含 align、inverse permutation 和 quantize-scatter。
- `GEMM1`：第一次 grouped GEMM。Native 融合路径的 `GroupedMatmulSwigluQuantWeightNZ` 同时包含 SwiGLU 和中间量化；FlagGems `I<=256` 的融合路径也包含中间量化。
- `MidQ`：独立第二次动态量化。融合路径显示为 0，不表示没有执行，而是已包含在 GEMM1 中。
- `GEMM2`：down grouped GEMM。
- `Unpermute`：top-k 加权归约和 token 恢复。
- `Other`：Native 的 scale cast、cumsum、abs 等未合并辅助 kernel。

Native 的 INT8 权重在加载阶段已转换为 NZ 格式，该成本不在本轮每调用 Profile 中；FlagGems 使用 `[N,K]` 权重。Mixtral 因 `2I=28672>10240`，Native 走非融合 GMM1+SwiGLU+DynamicQuant，其余本轮生产 Shape 使用融合 GMM1。

### 17.2 代表 Shape：Native 时间分布

单位均为 ms。

| Shape (M,E,H,I,K) | Total | Route+Q1 | GEMM1 | MidQ | GEMM2 | Unpermute | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| (1,8,4096,14336,2) | 0.349460 | 0.010744 | 0.193956 | 0.003888 | 0.129184 | 0.003180 | 0.008508 |
| (64,8,4096,14336,2) | 1.022836 | 0.020436 | 0.658204 | 0.016604 | 0.307764 | 0.011232 | 0.008596 |
| (512,8,4096,14336,2) | 1.737320 | 0.040964 | 1.084736 | 0.055692 | 0.529128 | 0.016356 | 0.010444 |
| (1,256,7168,2048,8) | 0.366448 | 0.011328 | 0.182396 | 0.000000 | 0.100812 | 0.005100 | 0.066812 |
| (64,256,7168,2048,8) | 6.595696 | 0.029552 | 4.349636 | 0.000000 | 2.154552 | 0.015856 | 0.046100 |
| (256,256,7168,2048,8) | 7.608464 | 0.067528 | 5.013796 | 0.000000 | 2.449780 | 0.026556 | 0.050804 |
| (1036,256,2048,128,8) | 0.548868 | 0.109780 | 0.194988 | 0.000000 | 0.156048 | 0.036892 | 0.051160 |
| (16384,256,2048,128,8) | 4.300276 | 0.748364 | 1.493804 | 0.000000 | 1.303324 | 0.700656 | 0.054128 |
| (1036,256,2048,512,8) | 0.917880 | 0.113304 | 0.527584 | 0.000000 | 0.191584 | 0.037104 | 0.048304 |
| (16384,256,2048,512,8) | 4.893576 | 0.747280 | 2.029988 | 0.000000 | 1.385796 | 0.680144 | 0.050368 |
| (8192,256,4096,4096,8) | 23.638896 | 0.529804 | 15.887264 | 0.000000 | 6.613244 | 0.551748 | 0.056836 |
| (1,256,4096,4096,8) | 0.401680 | 0.010884 | 0.215928 | 0.000000 | 0.119072 | 0.004444 | 0.051352 |

### 17.3 代表 Shape：FlagGems 时间分布

| Shape (M,E,H,I,K) | Total | Route+Q1 | GEMM1 | MidQ | GEMM2 | Unpermute | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| (1,8,4096,14336,2) | 0.656128 | 0.017764 | 0.349684 | 0.029520 | 0.256556 | 0.002604 | 0.000000 |
| (64,8,4096,14336,2) | 3.011988 | 0.051336 | 1.730584 | 0.077432 | 1.142704 | 0.009932 | 0.000000 |
| (512,8,4096,14336,2) | 4.412544 | 0.222484 | 2.240324 | 0.460492 | 1.468412 | 0.020832 | 0.000000 |
| (1,256,7168,2048,8) | 0.645404 | 0.024180 | 0.369616 | 0.038480 | 0.208580 | 0.004548 | 0.000000 |
| (64,256,7168,2048,8) | 15.233216 | 0.134884 | 9.390244 | 0.073552 | 5.606872 | 0.027664 | 0.000000 |
| (256,256,7168,2048,8) | 18.318196 | 0.222112 | 11.177136 | 0.164320 | 6.683620 | 0.071008 | 0.000000 |
| (1036,256,2048,128,8) | 0.686044 | 0.216616 | 0.226516 | 0.000000 | 0.183204 | 0.059708 | 0.000000 |
| (16384,256,2048,128,8) | 6.043628 | 2.431928 | 1.300648 | 0.000000 | 0.943964 | 1.367088 | 0.000000 |
| (1036,256,2048,512,8) | 1.881792 | 0.216364 | 0.872756 | 0.141696 | 0.570648 | 0.080328 | 0.000000 |
| (16384,256,2048,512,8) | 12.078356 | 2.483712 | 3.610016 | 2.053560 | 2.568756 | 1.362312 | 0.000000 |
| (8192,256,4096,4096,8) | 65.182216 | 2.313892 | 32.794888 | 8.660272 | 20.608028 | 0.805136 | 0.000000 |
| (1,256,4096,4096,8) | 0.664624 | 0.018420 | 0.387684 | 0.011068 | 0.243672 | 0.003780 | 0.000000 |

### 17.4 按模型家族汇总阶段占比

每个家族内先对全部 Shape 的耗时求和，再计算阶段占比，因此大 Shape 权重更高。

| Family | Impl | Total ms | Route+Q1 | GEMM1 | MidQ | GEMM2 | Unpermute | Other |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mixtral 7 Shape | Native | 7.055 | 2.1% | 62.9% | 2.1% | 31.1% | 0.9% | 0.9% |
| 同上 | FlagGems | 18.404 | 3.1% | 54.9% | 5.4% | 36.2% | 0.4% | 0.0% |
| DeepSeek 6 Shape | Native | 25.989 | 0.7% | 65.6% | 0.0% | 32.2% | 0.3% | 1.2% |
| 同上 | FlagGems | 60.418 | 1.0% | 61.3% | 0.8% | 36.6% | 0.3% | 0.0% |
| Qwen I=128 5 Shape | Native | 11.401 | 17.3% | 36.4% | 0.0% | 29.0% | 15.1% | 2.2% |
| 同上 | FlagGems | 15.581 | 39.1% | 22.7% | 0.0% | 17.8% | 20.3% | 0.0% |
| Qwen I=512 5 Shape | Native | 13.677 | 14.4% | 45.3% | 0.0% | 26.3% | 12.1% | 1.9% |
| 同上 | FlagGems | 32.291 | 19.2% | 32.7% | 15.4% | 22.7% | 10.0% | 0.0% |
| 285B 2 Shape | Native | 24.041 | 2.2% | 67.0% | 0.0% | 28.0% | 2.3% | 0.5% |
| 同上 | FlagGems | 65.847 | 3.5% | 50.4% | 13.2% | 31.7% | 1.2% | 0.0% |

全部 25 Shape 求和，Native 为 82.161656 ms，FlagGems 为 192.541844 ms。这些求和只用于性能分布和差距归因，不是模型端到端延迟。Native 各阶段占比为 Route+Q1 5.87%、GEMM1 58.33%、MidQ 0.18%、GEMM2 29.47%、Unpermute 4.95%、Other 1.20%；FlagGems 分别为 8.22%、49.04%、7.84%、31.04%、3.86%、0%。

110.380188 ms 总差距的来源为：GEMM1 46.499540 ms（42.13%）、GEMM2 35.545352 ms（32.20%）、MidQ 14.955880 ms（13.55%）、Route+Q1 11.004868 ms（9.97%）、Unpermute 3.364200 ms（3.05%）；FlagGems 没有 Native 的辅助 cast/cumsum，Other 差距为 -0.989652 ms。

### 17.5 GEMM 硬件计数与关键分型

MAC ratio 为 AIC MAC 流水耗时占比，按同一阶段 kernel 时间加权；它不是端到端利用率。

| Shape | Impl | GEMM1 ms / MAC | GEMM2 ms / MAC | 结论 |
|---|---|---:|---:|---|
| Mixtral M=512 | Native | 1.084736 / 0.478 | 0.529128 / 0.489 | 非融合 Native 仍有更高 MAC 占比 |
| 同上 | FlagGems | 2.240324 / 0.381 | 1.468412 / 0.298 | 两次 GEMM 和 MidQ 都落后 |
| DeepSeek M=256 | Native | 5.013796 / 0.151 | 2.449780 / 0.156 | 小 M/group 下 MAC 占比都不高，但 Native 更快 |
| 同上 | FlagGems | 11.177136 / 0.122 | 6.683620 / 0.101 | 主要是 grouped 调度、搬运和小 M 效率差距 |
| Qwen I=128 M=16384 | Native | 1.493804 / 0.228 | 1.303324 / 0.115 | GEMM 不是 Native 唯一成本 |
| 同上 | FlagGems | 1.300648 / 0.300 | 0.943964 / 0.172 | 两次 GEMM 已分别快约 12.9% 和 27.6% |
| Qwen I=512 M=16384 | Native | 2.029988 / 0.559 | 1.385796 / 0.404 | 融合 GMM1 消除独立 MidQ |
| 同上 | FlagGems | 3.610016 / 0.424 | 2.568756 / 0.290 | GEMM、MidQ、路由和归约均有差距 |
| 285B prefill | Native | 15.887264 / 0.562 | 6.613244 / 0.665 | NZ+融合路径有较高 MAC 占比 |
| 同上 | FlagGems | 32.794888 / 0.406 | 20.608028 / 0.325 | MTE2 分别约 0.915/0.931，搬运与 Cube 流水需协同优化 |

### 17.6 主要结论和优化优先级

1. **285B prefill：GEMM 是第一优先级。** 总差距 41.543320 ms，其中 GEMM1/GEMM2/MidQ 分别贡献 16.907624、13.994784、8.660272 ms。即使完全删除 MidQ，仍无法接近 Native；需要显式 Cube/TLE 流水或 Ascend C 级 GEMM，同时融合 epilogue。
2. **DeepSeek：核心也是两次 grouped GEMM。** M=256 时 GEMM1 为 11.177136 vs 5.013796 ms，GEMM2 为 6.683620 vs 2.449780 ms。两边 MAC ratio 都低，说明不能仅靠提高峰值 Cube 利用率解释，需要针对小 M/group 的调度、权重读取和流水空隙优化。
3. **Qwen I=128：优化优先级与其他家族不同。** M=16384 时 FlagGems GEMM1+GEMM2 合计 2.244612 ms，已经快于 Native 的 2.797128 ms；但 Route+Q1 为 2.431928 vs 0.748364 ms，Unpermute 为 1.367088 vs 0.700656 ms。整体差距全部来自非 GEMM 阶段，应优先优化 align/inverse/quant-scatter 和归约，而不是继续调 GEMM tile。
4. **Qwen I=512：需要多阶段同时优化。** M=16384 的 MidQ、Route+Q1、GEMM1、GEMM2、Unpermute 差距分别为 2.053560、1.736432、1.580028、1.182960、0.682168 ms，没有单一阶段能解释全部差距。侧表实验因 GEMM epilogue 回退而未启用，后续需要真正融合而不是附加统计。
5. **Mixtral：Native 即使非融合也更快。** M=512 时 Native GEMM1/GEMM2/MidQ 为 1.084736/0.529128/0.055692 ms，FlagGems 为 2.240324/1.468412/0.460492 ms。大 I 的 cache2 流量和两次 GEMM 都是瓶颈，不能只优化量化。
6. **Decode：绝对差距较小但仍以 GEMM 为主。** 285B decode 总时间 0.401680 vs 0.664624 ms，GEMM1 和 GEMM2 差距合计 0.296356 ms；路由和归约不是主要矛盾。小 Shape 的随机 expert 分布会影响 group tile 数和跨轮波动。

本轮数据不支持“继续统一调 GEMM block size”的单一方案。应按 Qwen I=128 的非 GEMM 路径、DeepSeek 小 M/group GEMM、Qwen I=512 多阶段融合、285B/Mixtral 大 GEMM 与 cache2 流量分别制定优化方案。


## 18. 阶段五：Route+Q1 路由侧表与首次量化

阶段十七的双边 Profile 表明，Qwen I=128 的 GEMM 已快于 Native，但 Route+Q1 仍为主要差距。本轮只优化首次路由和量化，不改 GEMM、第二次量化和最终归约。

### 18.1 具体瓶颈

Qwen `(16384,256,2048,128,8)` 修改前的 Route+Q1 为 2.431928 ms，其中：

| Kernel | 耗时 (ms) | 主要问题 |
|---|---:|---|
| `_quantize_scatter_int8_single_kernel` | 1.158284 | STEPS=1 仍分两次加载同一 hidden 行 |
| `_moe_align_chunkscatter_kernel` | 0.600252 | chunk 排序和随机位置写 |
| `_routing_inverse_kernel` | 0.459904 | 再读 sorted ids，并做一次随机 scatter；MTE3 约 0.963 |
| `_moe_align_chunkmeta_kernel` | 0.109000 | 单 program 汇总 chunk offsets |
| `_moe_align_chunkcount_kernel` | 0.104488 | expert histogram |

285B prefill 的 Route+Q1 为 2.313892 ms，其中首次量化 1.628340 ms，独立 inverse 为 0.244336 ms。

### 18.2 参考实现与试验结论

参考了 Ascend `scaled_int8_quant.py`、`per_token_group_quant_fp8.py`、`fused_inv_rope_int8_quant.py` 和 A5 `swiglu_group_quant.py`：整行可常驻时采用单遍量化，宽行走分块两遍量化，并通过多行或 persistent 调度摊薄固定成本。

独立试验得到：

1. H=2048 使用整行常驻、单遍量化，M=1036/4435/16384 分别约 0.079→0.070、0.311→0.266、1.164→1.022 ms，收益约 9%～15%。
2. H=4096 整行常驻反而慢于整行两遍，但整行两遍显著快于 4 个 1024 列块。M=8192/top-k=8 从约 1.620 ms 降为 0.841 ms；M=512/top-k=2 也有收益。
3. H=7168 的 8192 整行块需要约 1703936～2228224 bits UB，超过 1572864 bits 可用 UB，保留原分块路径。
4. `libdevice.nearbyint` 虽然可逐元素复现 RNE，但 H=2048/M=16384 从手写舍入链的约 1.022 ms 回退到约 1.549 ms，因此不采用；也没有用可能改变 halfway 舍入的 reciprocal 近似替换 `tl.div_rn`。
5. 独立 inverse kernel 调 BLOCK=32～4096 基本没有稳定收益，瓶颈是随机散射写，不是 launch 数量。

### 18.3 直接生成 inverse，删除 sorted 物化

历史阶段二曾把 inverse 和 sorted weights 额外写入原 chunkscatter，同时仍保留 sorted ids，整体回退。本轮使用不同的数据流：

```text
原路径：align 写 sorted ids -> 独立 kernel 读 sorted ids、写 inverse -> quant/unsort
新路径：align scatter 直接写 inverse，不写 sorted ids      -> quant/unsort
```

INT8 后续只需要 expert counts 和 inverse，不再需要 sorted ids，因此新路径不是增加一次写，而是把原 sorted scatter 替换为 inverse scatter，并删除整个独立 inverse kernel。小路由和 tiny decode 保持原路径。

独立 Route（不含量化）结果：

| Tokens / Experts / TopK | 原路径 (ms) | 直接 inverse (ms) | 延迟降低 |
|---|---:|---:|---:|
| 1036 / 256 / 8 | 0.291702 | 0.206651 | 29.2% |
| 8192 / 256 / 8 | 0.675679 | 0.426397 | 36.9% |
| 16384 / 256 / 8 | 1.249717 | 0.794343 | 36.4% |

### 18.4 正确性

动态量化专项新增大路由+H=2048 组合，并逐元素比较直接 inverse 与原 align 的 counts/inverse。完整组合结果：

```text
26 passed in 9.24s
```

覆盖原 INT8、动态 quant-scatter、第二次量化侧表、最终归约和 Native 直接对拍。生产路径无 Torch compute fallback，Python 语法、120 列和 `git diff --check` 均通过。


### 18.5 全量 kernel benchmark 与修改后 Profile

正式命令：

```bash
PYTHONPATH="src:$PYTHONPATH" ASCEND_RT_VISIBLE_DEVICES=2 \
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json \
  --output .pytest_cache/fused_moe_int8_25_kernel_route_q1.json
# 1 passed in 363.59s
```

| Shape | Native (ms) | 阶段四 FlagGems (ms) | 本轮 FlagGems (ms) | 旧 SpeedUp | 新 SpeedUp | FlagGems 延迟变化 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen `(1036,256,2048,128,8)` | 0.555449 | 0.674957 | 0.624371 | 0.822940 | 0.867971 | -7.49% |
| Qwen `(4435,256,2048,128,8)` | 1.550045 | 1.952526 | 1.771955 | 0.793867 | 0.877874 | -9.25% |
| Qwen `(4108,256,2048,128,8)` | 1.394589 | 1.809309 | 1.622393 | 0.770785 | 0.844290 | -10.33% |
| Qwen `(13422,256,2048,128,8)` | 3.602819 | 5.106267 | 4.598892 | 0.705568 | 0.785174 | -9.94% |
| Qwen `(16384,256,2048,128,8)` | 4.392179 | 6.091799 | 5.491993 | 0.720999 | 0.794939 | -9.85% |
| Qwen `(1036,256,2048,512,8)` | 0.898250 | 1.874542 | 1.819373 | 0.479184 | 0.495629 | -2.94% |
| Qwen `(4435,256,2048,512,8)` | 1.906683 | 4.238367 | 4.057689 | 0.449863 | 0.467731 | -4.26% |
| Qwen `(4108,256,2048,512,8)` | 1.794879 | 3.847785 | 3.670473 | 0.466471 | 0.484875 | -4.61% |
| Qwen `(13422,256,2048,512,8)` | 4.139777 | 10.149885 | 9.714481 | 0.407864 | 0.426142 | -4.29% |
| Qwen `(16384,256,2048,512,8)` | 4.873973 | 12.012453 | 11.392229 | 0.405743 | 0.430057 | -5.16% |
| 285B `(8192,256,4096,4096,8)` | 23.655017 | 64.951316 | 63.990719 | 0.364196 | 0.370938 | -1.48% |

全量 25 Shape 的 SpeedUp 几何平均为 0.481231 -> 0.498018，算术平均为 0.499847 -> 0.520929；Qwen 10 Shape 几何平均为 0.579388 -> 0.619098，算术平均为 0.602328 -> 0.647468。小 M 的 Mixtral/DeepSeek 受随机 expert 分布影响仍有跨轮波动，不将单个 Shape 的跨轮变化全部归因于本阶段。

使用与阶段十七相同的 5 次 Level1 PipeUtilization Profile，修改后 Route+Q1 为：

| Shape | 阶段十七 (ms) | 本轮 (ms) | 延迟降低 | 本轮组成 |
|---|---:|---:|---:|---|
| Qwen I=128 M=1036 | 0.216616 | 0.158472 | 26.84% | quant 0.075480 + route 0.082992 |
| Qwen I=128 M=16384 | 2.431928 | 1.848924 | 23.97% | quant 1.035088 + route 0.813836 |
| Qwen I=512 M=16384 | 2.483712 | 1.832488 | 26.22% | quant 1.018468 + route 0.814020 |
| 285B prefill | 2.313892 | 1.292408 | 44.14% | quant 0.852148 + route 0.440260 |
| DeepSeek M=256（H=7168 量化未改） | 0.222112 | 0.176404 | 20.58% | quant 0.106584 + route 0.069820 |

Qwen I=128 M=16384 的 FlagGems 总设备时间由 6.043628 ms 降为 5.455176 ms；I=512 由 12.078356 ms 降为 11.360500 ms；285B 由 65.182216 ms 降为 63.609784 ms。Qwen 的 Route+Q1 仍高于 Native（0.748364/0.747280 ms），尤其首次量化 1.035088 ms 已接近 Native 整个路由+量化；本轮消除了已知冗余，但还没有解决量化 scatter 和排序路由的算法级差距。

补充试验：直接 inverse 路由比较 BLOCK_C=64/128/256/512/1024。M=16384 的 BLOCK_C=512 仅从约 0.800 ms 改善到 0.770 ms，但 M=8192 回退；BLOCK_C=64 仅小 M 有收益。没有稳定的全范围收益，因此保留 BLOCK_C=256。

本轮仍未达到 20x，也没有 Shape 超过 Native；最佳为 Qwen I=128 的 M=4435/1036，SpeedUp 约 0.878/0.868。


## 19. 阶段六：Qwen 非 GEMM 路径优化

本轮只处理 Qwen I=128/I=512 的 Route+Q1、MidQ 和 Unpermute，不修改两次 GEMM。Qwen I=128 的 GEMM 已快于 Native；I=512 的 GEMM 仍有独立差距，因此本轮收益不能等同于完整 I=512 性能对齐。

### 19.1 magic-number RNE 与 Q1/MidQ 常驻量化

使用 FP32 舍入性质：

```text
round_to_nearest_even(x) = (x + 1.5 * 2**23) - 1.5 * 2**23
```

在 `x` 已 NaN 归零并 clamp 到 `[-128, 127]` 后，该变换等价于 RNE。`tl.div_rn`、epsilon、scale 和 top-k 散射均保持不变。

- Q1 常驻 scatter 使用 magic RNE，不再执行手写 `floor/fraction/odd` 链。
- K=512 的 MidQ 新增 16 行常驻 kernel，整行只读取一次。rows=16 为 UB 可承受的最佳配置；rows=32 编译超出 UB。
- H=2048 特殊值测试扩展到全部 halfway 整数点，并加入 K=512 的非整除 M=17 用例；INT8 和 scale 与原实现逐元素一致。

独立试验结果：

| 项目 | 原实现 (ms) | magic/常驻 (ms) | 延迟降低 |
|---|---:|---:|---:|
| Q1 H=2048，M=16384 | 1.022 | 0.858 | 16.0% |
| MidQ K=512，rows=131072 | 2.041 | 1.275 | 37.5% |

### 19.2 Unpermute 的 weights 类型瓶颈

交替三轮复测发现，同一个 `_moe_unsort_weighted_sum_kernel` 在 Qwen M=16384/H=2048/K=8 上：

| weights 路径 | Unpermute (ms) | 输出 |
|---|---:|---|
| BF16 标量读取 | 1.337～1.341 | 基准 |
| BF16 一次性向量预载 | 1.355～1.357 | 与基准逐元素一致 |
| FP32 标量读取 | 0.511～0.533 | 与基准逐元素一致 |

在 `tokens>=4096 && top_k==8 && hidden_size>=2048 && weights.dtype==bfloat16` 时，先用独立 Triton kernel 将 weights 转为 FP32，再复用原 unpermute。小 M 不做转换，避免增加 launch。

未保留实验：

- persistent Unpermute 在大 M 上回退：M=16384/H=2048 从约 1.344 ms 增至 1.534 ms。
- `evict_first/evict_last` 和 warps=1/2/4/8 无稳定收益。
- 直接复用 `moe_unpermute.py` 的 `_gather_rows` 在本环境编译失败，未引入。

### 19.3 修改后同口径 Profile

| Shape | 阶段五 Total (ms) | 本轮 Total (ms) | Route+Q1 (ms) | MidQ (ms) | Unpermute+转换 (ms) |
|---|---:|---:|---:|---:|---:|
| Qwen I=128 M=1036 | 0.615524 | 0.615308 | 0.146728 | 0 | 0.059232 |
| Qwen I=128 M=16384 | 5.455176 | 4.563128 | 1.681660 | 0 | 0.630932 |
| Qwen I=512 M=16384 | 11.360500 | 9.793884 | 1.662916 | 1.287100 | 0.609332 |
| 285B prefill | 63.609784 | 63.917828 | 1.301288 | 8.669116 | 0.515512 |

Qwen I=128 M=16384 的 Unpermute 从 1.363504 ms 降为 0.622964 ms，weights 转换仅 0.007968 ms；相对 Native 的 0.700656 ms，该阶段已反超。Qwen I=512 的 MidQ 从 2.058040 ms 降为 1.287100 ms，Route+Q1 从 1.832488 ms 降为 1.662916 ms。

完整功能组合为 29 passed，覆盖全部 halfway 点、NaN/Inf、K=512 尾行和 M=4096 的大 Unpermute。生产路径无 Torch compute fallback。


### 19.4 正式全量 kernel benchmark

执行：

```bash
PYTHONPATH="src:$PYTHONPATH" ASCEND_RT_VISIBLE_DEVICES=2 \
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json \
  --output .pytest_cache/fused_moe_int8_25_kernel_non_gemm.json
# 1 passed in 365.53s
```

| Shape | Native (ms) | 上轮 FlagGems (ms) | 本轮 FlagGems (ms) | 旧 SpeedUp | 新 SpeedUp | FlagGems 延迟变化 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen `(1036,256,2048,128,8)` | 0.510271 | 0.624371 | 0.611388 | 0.867971 | 0.834610 | -2.08% |
| Qwen `(4435,256,2048,128,8)` | 1.538299 | 1.771955 | 1.570482 | 0.877874 | 0.979508 | -11.37% |
| Qwen `(4108,256,2048,128,8)` | 1.383457 | 1.622393 | 1.469805 | 0.844290 | 0.941253 | -9.41% |
| Qwen `(13422,256,2048,128,8)` | 3.595156 | 4.598892 | 3.882207 | 0.785174 | 0.926060 | -15.58% |
| Qwen `(16384,256,2048,128,8)` | 4.355431 | 5.491993 | 4.596877 | 0.794939 | 0.947476 | -16.30% |
| Qwen `(1036,256,2048,512,8)` | 0.888480 | 1.819373 | 1.747730 | 0.495629 | 0.508362 | -3.94% |
| Qwen `(4435,256,2048,512,8)` | 1.907287 | 4.057689 | 3.609369 | 0.467731 | 0.528427 | -11.05% |
| Qwen `(4108,256,2048,512,8)` | 1.780309 | 3.670473 | 3.282176 | 0.484875 | 0.542417 | -10.58% |
| Qwen `(13422,256,2048,512,8)` | 4.134904 | 9.714481 | 8.327389 | 0.426142 | 0.496543 | -14.28% |
| Qwen `(16384,256,2048,512,8)` | 4.888314 | 11.392229 | 9.773334 | 0.430057 | 0.500169 | -14.21% |

- Qwen I=128 大 Shape 的 SpeedUp 达到 0.926～0.980，最好为 M=4435 的 0.979508。
- Qwen 10 Shape 的 SpeedUp 几何平均为 0.619098 -> 0.689917，算术平均为 0.647468 -> 0.720482。
- 全量 25 Shape 的几何平均为 0.498018 -> 0.518369，算术平均为 0.520929 -> 0.548667。
- 285B prefill 从 63.990719 ms 变为 63.834193 ms，SpeedUp 为 0.372296；其主导项仍是 GEMM 和 MidQ。

本轮仅优化非 GEMM 阶段，Qwen I=512 仍未达到 Native parity，20x 目标也未实现。后续若继续处理 I=512，需要单独优化两次 GEMM；Qwen I=128 则主要剩 Route+Q1 的排序和首次量化 scatter。


## 20. persistent_kernel 尝试与结论

### 20.1 核数与仓库现有模式

本机为 Ascend910B4-1，查询结果为：

- `torch.npu.get_device_limit(0)`：20 个 Cube 核、40 个 Vector 核。
- `get_aicore_num()`：20。
- `get_aivector_core_num()`：40。
- FlagGems `get_device_core_counts(device)` 也返回物理 Cube/Vector 核数。

仓库已有两类 persistent 实现：

- grouped GEMM 使用固定 Cube workers，每个 program 循环处理多个 tile；本实现的 `_get_aic_core_num()` 正是读取 `cube_core_num`。
- `per_token_group_quant_fp8.py` 使用 `8 * vector_core_num` workers，并在 program 内循环处理任务；`mhc_post.py` 使用物理 AIV 核数，并记录过多 worker 会造成排队回退。

因此，Cube 核已经参与现有 MoE GEMM；本轮只对 Vector-only 的 Q1 和 MidQ 增加 persistent 候选，不与 Cube 混合。

### 20.2 试验数据

Q1 H=2048 使用单 token 常驻、magic RNE，对比非 persistent 与固定 workers 的 program 内循环：

| M | 非 persistent (ms) | persistent 最佳 (ms) | 结论 |
|---:|---:|---:|---|
| 1036 | 0.075673 | 0.072359（320 workers） | 仅约 4% 的小 Shape 波动，不采用 |
| 16384 | 0.857580 | 0.854309（40 workers） | 约 0.5%，无实际收益 |

MidQ K=512 使用 16 行常驻 magic kernel 作基准：

- 16 行 persistent 在自动多缓冲及 `num_stages=1/2` 下均 UB 溢出，无法编译。
- 4 行 persistent 在 40/80/160/320 workers 下约 1.869 ms。
- 8 行 persistent 在 80/160/320 workers 下约 1.375 ms。
- 非 persistent 16 行基准约 1.272 ms，仍明显更快。

此前 Unpermute 的 persistent 试验在大 M 上同样回退。

### 20.3 结论

本轮不把 persistent_kernel 固定到 Q1、MidQ 或 Unpermute。原因是当前最优非 persistent 实现已经通过常驻整行、magic RNE 和 weights 类型处理消除了主要标量/舍入开销；再引入 program 内循环没有降低关键路径，反而可能增加 UB 和调度开销。保留现有 Cube persistent GEMM 及 Vector 非 persistent 最优实现，未修改生产代码。


## 21. 正确关闭 TRITON_ALL_BLOCKS_PARALLEL 后的 persistent Q1

第 20 节的试验环境在 `import flag_gems` 后被重新设置为 `TRITON_ALL_BLOCKS_PARALLEL=1`，因此并不能代表手写 persistent 与关闭自动分块后的对照。本节使用独立 Triton cache，并在所有 FlagGems import 完成后显式设置 `TRITON_ALL_BLOCKS_PARALLEL=0` 重测。

### 21.1 Q1 persistent 结果

| Shape | 非 persistent（关闭自动分块） | Persistent 最佳 | 结论 |
|---|---:|---:|---|
| Q1 M=1036 | 0.099458 ms | 0.075156 ms（160 workers） | 采用小 M 调度 |
| Q1 M=4435 | 0.396731 ms | 0.214755 ms（40 workers） | 约 1.85x |
| Q1 M=4108 | 0.369037 ms | 0.204170 ms（40 workers） | 约 1.81x |
| Q1 M=13422 | 1.246696 ms | 0.700140 ms（40 workers） | 约 1.78x |
| Q1 M=16384 | 1.520920 ms | 0.853085 ms（40 workers） | 约 1.78x |

Q1 persistent 在完整 MoE Profile 中同样稳定：I=128 M=16384 为 0.866668 ms，I=512 M=16384 为 0.844116 ms；I=512 总时间从 9.793884 ms 降为 9.639052 ms。

正式实现使用 `get_device_core_counts(device)` 查询物理 Vector 核数（本机 40）：

- `M >= 4096`：40 workers，`num_warps=4`。
- `M < 4096`：`4 * vector_core_num` workers，`num_warps=2`，隐藏小 M 延迟。

通过 `_manual_persistent_schedule()` 和 RLock 只在 persistent kernel 编译期间设置 `TRITON_ALL_BLOCKS_PARALLEL=0`，随后恢复原值，避免污染其他算子。

### 21.2 MidQ persistent 仍未采用

MidQ K=512 的 16 行 persistent 依然 UB 溢出；8 行 persistent 约 1.372 ms，仍慢于非 persistent 的 1.334 ms；4 行约 1.871 ms。因此 MidQ 保留非 persistent 16 行常驻实现。

### 21.3 结论

persistent_kernel 对 Q1 有明确收益，已固定到正式 Triton 路径；对 MidQ 无收益，不采用。第 20 节的“无收益”结论仅适用于被 `flag_gems` 打开自动分块的环境，不能用于评价手写 persistent 本身。


### 21.4 正式全量 benchmark 结果

执行：

```bash
PYTHONPATH="src:$PYTHONPATH" ASCEND_RT_VISIBLE_DEVICES=2 \
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json \
  --output .pytest_cache/fused_moe_int8_25_kernel_persistent.json
# 1 passed in 375.06s
```

| Shape | 上轮 SpeedUp | Persistent SpeedUp |
|---|---:|---:|
| Qwen `(1036,256,2048,128,8)` | 0.834610 | 0.863549 |
| Qwen `(4435,256,2048,128,8)` | 0.979508 | 0.971322 |
| Qwen `(4108,256,2048,128,8)` | 0.941253 | 0.969353 |
| Qwen `(13422,256,2048,128,8)` | 0.926060 | 0.930140 |
| Qwen `(16384,256,2048,128,8)` | 0.947476 | 0.950035 |
| Qwen `(1036,256,2048,512,8)` | 0.508362 | 0.514387 |
| Qwen `(4435,256,2048,512,8)` | 0.528427 | 0.532219 |
| Qwen `(4108,256,2048,512,8)` | 0.542417 | 0.549471 |
| Qwen `(13422,256,2048,512,8)` | 0.496543 | 0.499655 |
| Qwen `(16384,256,2048,512,8)` | 0.500169 | 0.506572 |

- Qwen 10 Shape 几何平均 SpeedUp：0.689917 -> 0.697759；算术平均：0.720482 -> 0.728670。
- 全量 25 Shape 几何平均：0.518369 -> 0.522944；算术平均：0.548667 -> 0.553966。
- Qwen I=128 大 Shape 保持在 0.930～0.971，I=512 大 Shape 提升到 0.506572。
- 完整功能组合 29 passed，无 Torch compute fallback，Python 语法与 `git diff --check` 均通过。

需要区分两类对照：Q1 的约 1.78x 是“关闭自动分块后的非 persistent 参考实现”与手写 persistent 的 kernel 级对比；上一轮正式最优 Q1 已约为 0.85～0.87 ms。以 M=16384 为例，Q1 从 0.868496 ms 降为 0.866668 ms，完整 MoE 仅从 4.596877 ms 变为 4.596312 ms。因此 persistent 相对上一轮最优实现的完整算子增量约为 0%～2%，平均 SpeedUp 变化约 1%，不能与 kernel 级 1.78x 直接比较。正式 benchmark 不同进程之间还存在路由和 Native 延迟波动。

最终保留 Q1 persistent；MidQ 和 Unpermute 保持上一轮最优的非 persistent 实现。


## 22. 原子路由、I=512 融合与纯 Triton GEMM pipeline

本轮不调用 CANN 原生算子或 Ascend C，只使用 Triton 与现有 grouped_matmul 编译参数。

### 22.1 原子计数路由未采用

尝试用 `atomic_add` 替代 chunk sort：count/meta 后，每个 top-k pair 对 expert offset 原子加一并直接写 inverse。该写法在 `sem="relaxed"`、`scope="gpu"` 下仍产生重复 destination，无法形成合法的 0..N-1 排列，因此未合入。也说明不能仅凭算法可行性假设当前 Triton 后端的原子返回语义可靠。

### 22.2 I=512 全融合未采用

现有 `_grouped_matmul_silu_quant_int8` 在 `BLOCK_M=16, BLOCK_N=512` 下 Cbuf 溢出。缩小到 `BLOCK_M=1/2/4/8` 虽可编译，但权重重复读取导致性能恶化到数十至数百毫秒；`num_stages=1/2` 与开关多缓冲也无法解决。故保留 BF16 cache2 + 独立量化，后续如需融合应设计新的分块 epilogue，而不是复用该 tile。

### 22.3 纯 Triton GEMM 配置

对 down GEMM 试验 `tl.dot(..., acc)`、`dot_pad_only_k`、panel swizzle、tile 大小和 pipeline 参数。结果：

- `BLOCK_K=512`：down 从 2.319 ms 降为 1.153 ms。
- `BLOCK_N=256`：进一步降为 1.735 ms。
- 叠加 `multibuffer=True, unit_flag=True, sync_solver=False`：降为 0.877 ms。
- gate/up 使用 `BLOCK_M=128, BLOCK_N=128, BLOCK_K=512` 加 pipeline：从 3.586 ms 降为 1.598 ms。
- Qwen I=128 同样受益：gate/up 从 0.922 ms 降为 0.482 ms，down 从 0.639 ms 降为 0.383 ms。

正式配置：

- `K >= 1024`：`BLOCK_K=512`。
- down GEMM：`BLOCK_N=256`（N>=256）。
- gate/up GEMM：保持 `BLOCK_N=128`。
- 大 K 路径启用 `multibuffer=True, unit_flag=True, sync_solver=False`。

### 22.4 代表 Shape Profile

| Shape | 上轮总时间 (ms) | 本轮总时间 (ms) | 变化 |
|---|---:|---:|---:|
| Qwen I=128 M=16384 | 4.563128 | 4.567488 | 基本持平 |
| Qwen I=512 M=16384 | 9.793884 | 7.739048 | -21.0% |
| 285B prefill | 63.917828 | 31.030820 | -51.5% |
| DeepSeek M=256 | 18.241432 | 9.656504 | -47.0% |

Qwen I=512 对 Native 的 SpeedUp 从约 0.50 提升到约 0.63；285B 和 DeepSeek 的 GEMM 时间也分别约减半。Qwen I=128 未回退。

完整功能组合 29 passed，无 Torch compute fallback，Python 语法与 `git diff --check` 均通过。


### 22.5 正式全量 benchmark 结果

执行：

```bash
PYTHONPATH="src:$PYTHONPATH" ASCEND_RT_VISIBLE_DEVICES=2 \
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json \
  --output .pytest_cache/fused_moe_int8_25_kernel_gemm_pipeline.json
# 1 passed in 341.20s
```

| Shape | 上轮 SpeedUp | 本轮 SpeedUp |
|---|---:|---:|
| Mixtral M=1 | 0.510291 | 0.937910 |
| Mixtral M=512 | 0.423830 | 0.774407 |
| DeepSeek M=1 | 0.534281 | 0.836811 |
| DeepSeek M=256 | 0.416100 | 0.776399 |
| Qwen I=128 M=1036 | 0.863549 | 0.835712 |
| Qwen I=128 M=4435 | 0.971322 | 0.974683 |
| Qwen I=128 M=4108 | 0.969353 | 0.962649 |
| Qwen I=128 M=13422 | 0.930140 | 0.926979 |
| Qwen I=128 M=16384 | 0.950035 | 0.949078 |
| Qwen I=512 M=1036 | 0.514387 | 0.625853 |
| Qwen I=512 M=4435 | 0.532219 | 0.651219 |
| Qwen I=512 M=4108 | 0.549471 | 0.667104 |
| Qwen I=512 M=13422 | 0.499655 | 0.628194 |
| Qwen I=512 M=16384 | 0.506572 | 0.629309 |
| 285B prefill | 0.375007 | 0.763229 |
| 285B decode | 0.589988 | 1.096304 |

- Qwen 10 Shape 几何平均 SpeedUp：0.697759 -> 0.770923；算术平均：0.728670 -> 0.785078。
- 全量 25 Shape 几何平均：0.522944 -> 0.783289；算术平均：0.553966 -> 0.793683。
- Qwen I=512 大 Shape 从约 0.50 提升到 0.63～0.67；285B prefill 提升约 2.03x，decode 达到 1.096x。
- Qwen I=128 大 Shape 保持在约 0.93～0.97，没有回退。

完整功能组合 29 passed，无 Torch compute fallback，Python 语法与 `git diff --check` 均通过。本轮未调用 CANN 原生算子或 Ascend C。



## 23. GEMM pipeline 后的全量 Profile 复查

### 23.1 采集口径

对当前最终实现重新采集完整 25 Shape、Native/FlagGems 共 50 份 Profile。采集口径与第 17 节一致：同一 Shape 两边共享输入，各预热 2 次，Profiler 内执行 5 次，数值为每次调用的设备 kernel 时间之和；环境为 Ascend 910B4、CANN 9.2.1、torch_npu 2.10.0.post7，开启 Level1 PipeUtilization。路由权重 FP32 转换计入 Unpermute。

原始数据位于 `.pytest_cache/ascend_int8_distribution/summary.json`，阶段表为 `stage_summary.csv/json`，家族汇总为 `family_summary.csv`，与第 17 节旧全量 Profile 的比较为 `comparison_to_previous_full.json`。旧数据备份在 `.pytest_cache/ascend_int8_distribution_pre_gemm_pipeline/`。

下表的“旧 Gems”是第 17 节全量 Profile，不只是第 22 节 GEMM 调参前的紧邻版本。因此总时间变化包含第 18～22 节的路由、非 GEMM 和 GEMM pipeline 全部收益；单次 GEMM pipeline 的紧邻收益仍以第 22 节为准。Profile SpeedUp 是本轮同输入设备时间之比，正式 benchmark 结果见第 22.5 节，两种口径不混用。

### 23.2 全部 25 Shape 结果

单位均为 ms；Gems 变化为相对第 17 节旧全量 Profile 的 FlagGems 延迟变化。

| Shape (M,E,H,I,K) | Native | 旧 Gems | 本轮 Gems | Gems 变化 | Profile SpeedUp |
|---|---:|---:|---:|---:|---:|
| (1,8,4096,14336,2) | 0.325692 | 0.656128 | 0.355584 | -45.81% | 0.915935 |
| (4,8,4096,14336,2) | 0.622748 | 1.673096 | 0.783124 | -53.19% | 0.795210 |
| (16,8,4096,14336,2) | 1.005496 | 2.224376 | 1.195156 | -46.27% | 0.841309 |
| (64,8,4096,14336,2) | 1.023120 | 3.011988 | 1.491220 | -50.49% | 0.686096 |
| (128,8,4096,14336,2) | 1.049804 | 3.049928 | 1.559268 | -48.88% | 0.673267 |
| (256,8,4096,14336,2) | 1.082512 | 3.376100 | 1.804592 | -46.55% | 0.599865 |
| (512,8,4096,14336,2) | 1.759480 | 4.412544 | 2.290908 | -48.08% | 0.768027 |
| (1,256,7168,2048,8) | 0.366536 | 0.645404 | 0.385772 | -40.23% | 0.950136 |
| (4,256,7168,2048,8) | 0.938988 | 2.079408 | 1.114180 | -46.42% | 0.842761 |
| (16,256,7168,2048,8) | 3.188960 | 6.754996 | 3.861312 | -42.84% | 0.825875 |
| (64,256,7168,2048,8) | 6.599164 | 15.233216 | 8.091172 | -46.88% | 0.815601 |
| (128,256,7168,2048,8) | 7.451424 | 17.386884 | 9.259752 | -46.74% | 0.804711 |
| (256,256,7168,2048,8) | 7.584308 | 18.318196 | 9.692840 | -47.09% | 0.782465 |
| (1036,256,2048,128,8) | 0.556904 | 0.686044 | 0.614732 | -10.39% | 0.905930 |
| (4435,256,2048,128,8) | 1.549812 | 1.954248 | 1.603228 | -17.96% | 0.966682 |
| (4108,256,2048,128,8) | 1.385664 | 1.798404 | 1.468956 | -18.32% | 0.943299 |
| (13422,256,2048,128,8) | 3.615536 | 5.099024 | 3.910384 | -23.31% | 0.924599 |
| (16384,256,2048,128,8) | 4.300908 | 6.043628 | 4.542180 | -24.84% | 0.946882 |
| (1036,256,2048,512,8) | 0.898220 | 1.881792 | 1.425592 | -24.24% | 0.630068 |
| (4435,256,2048,512,8) | 1.929824 | 4.253756 | 2.903636 | -31.74% | 0.664623 |
| (4108,256,2048,512,8) | 1.778608 | 3.876512 | 2.671164 | -31.09% | 0.665855 |
| (13422,256,2048,512,8) | 4.166444 | 10.200976 | 6.606356 | -35.24% | 0.630672 |
| (16384,256,2048,512,8) | 4.848856 | 12.078356 | 7.833100 | -35.15% | 0.619021 |
| (8192,256,4096,4096,8) | 23.771176 | 65.182216 | 31.119312 | -52.26% | 0.763872 |
| (1,256,4096,4096,8) | 0.399356 | 0.664624 | 0.351404 | -47.13% | 1.136458 |

全部 25 Shape 求和，Native 为 82.199540 ms，FlagGems 从 192.541844 ms 降为 106.934924 ms，下降 44.46%。逐 Shape Profile SpeedUp 几何平均从 0.486068 提升到 0.792939，算术平均从 0.504264 提升到 0.803969。正式 `--mode kernel` 的对应均值为 0.783289/0.793683，与 Profile 结论一致；绝对数值差异来自测量方法和跨进程输入、路由波动。

### 23.3 家族性能分布

家族 SpeedUp 为家族内耗时求和后的 Native/FlagGems，不等于逐 Shape SpeedUp 的算术或几何平均。占比为 FlagGems 本家族总设备时间中的阶段比例。

| Family | Native Total | FlagGems Total | 家族 SpeedUp | Route+Q1 | GEMM1 | MidQ | GEMM2 | Unpermute |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixtral 7 Shape | 6.868852 | 9.479852 | 0.724574 | 4.0% | 52.9% | 10.5% | 31.9% | 0.7% |
| DeepSeek 6 Shape | 26.129380 | 32.405028 | 0.806337 | 1.6% | 65.7% | 1.4% | 30.8% | 0.5% |
| Qwen I=128 5 Shape | 11.408824 | 12.139480 | 0.939812 | 34.2% | 29.5% | 0.0% | 23.2% | 13.1% |
| Qwen I=512 5 Shape | 13.621952 | 21.439848 | 0.635357 | 19.9% | 24.4% | 14.6% | 34.0% | 7.2% |
| 285B 2 Shape | 24.170532 | 31.470716 | 0.768032 | 4.1% | 44.1% | 27.5% | 22.5% | 1.7% |

### 23.4 全部 Shape 的阶段收益与剩余差距

| 阶段 | 旧 Gems | 本轮 Gems | Gems 降幅 | 本轮 Native | 本轮 Gems-Native 差距 | 总差距贡献 |
|---|---:|---:|---:|---:|---:|---:|
| Route+Q1 | 15.825580 | 10.619664 | 32.90% | 4.741452 | +5.878212 | 23.76% |
| GEMM1 | 94.427120 | 48.996208 | 48.11% | 48.003296 | +0.992912 | 4.01% |
| MidQ | 15.100844 | 13.250000 | 12.26% | 0.138384 | +13.111616 | 53.01% |
| GEMM2 | 59.755624 | 30.191164 | 49.48% | 24.223308 | +5.967856 | 24.13% |
| Unpermute | 7.432676 | 3.877888 | 47.83% | 4.106924 | -0.229036 | -0.93% |
| Other | 0.000000 | 0.000000 | — | 0.986176 | -0.986176 | -3.99% |
| Total | 192.541844 | 106.934924 | 44.46% | 82.199540 | +24.735384 | 100% |

Native 的融合 GMM1 已包含 SwiGLU 和中间量化，所以 MidQ 差距是按逻辑阶段归因，不表示 Native 完全没有中间量化成本。当前 FlagGems-Native 总差距已从第 17 节的约 110.380 ms 降为 24.735 ms。GEMM1 总量只比 Native 多 0.993 ms，已不再是全局第一瓶颈；MidQ、GEMM2、Route+Q1 分别解释当前总差距的 53.01%、24.13%、23.76%。Unpermute 总量已略快于 Native。

### 23.5 代表 Shape 的瓶颈变化和硬件指标

MAC ratio 为 AIC MAC 流水耗时占比，按同一阶段 kernel 时间加权，不是端到端利用率。

| Shape | Impl | Total | Route+Q1 | GEMM1 ms / MAC | MidQ | GEMM2 ms / MAC | Unpermute |
|---|---|---:|---:|---:|---:|---:|---:|
| Mixtral M=512 | Native | 1.759480 | 0.041452 | 1.081948 / 0.483 | 0.053768 | 0.554696 / 0.480 | 0.018276 |
| 同上 | FlagGems | 2.290908 | 0.121936 | 1.063856 / 0.667 | 0.459760 | 0.624800 / 0.590 | 0.020556 |
| DeepSeek M=256 | Native | 7.584308 | 0.063304 | 4.989548 / 0.151 | 0 | 2.454060 / 0.156 | 0.027188 |
| 同上 | FlagGems | 9.692840 | 0.175508 | 6.302064 / 0.120 | 0.162576 | 2.981092 / 0.128 | 0.071600 |
| Qwen I=128 M=16384 | Native | 4.300908 | 0.744684 | 1.502568 / 0.226 | 0 | 1.299132 / 0.114 | 0.702196 |
| 同上 | FlagGems | 4.542180 | 1.651560 | 1.309616 / 0.298 | 0 | 0.941888 / 0.172 | 0.639116 |
| Qwen I=512 M=16384 | Native | 4.848856 | 0.742508 | 2.006672 / 0.565 | 0 | 1.362528 / 0.407 | 0.683172 |
| 同上 | FlagGems | 7.833100 | 1.720712 | 1.646396 / 0.720 | 1.288600 | 2.564172 / 0.289 | 0.613220 |
| 285B prefill | Native | 23.771176 | 0.522620 | 16.011584 / 0.559 | 0 | 6.632768 / 0.663 | 0.550056 |
| 同上 | FlagGems | 31.119312 | 1.288964 | 13.680060 / 0.770 | 8.656680 | 6.972268 / 0.741 | 0.521340 |
| 285B decode | Native | 0.399356 | 0.011368 | 0.212016 / 0.128 | 0 | 0.123540 / 0.139 | 0.004544 |
| 同上 | FlagGems | 0.351404 | 0.014636 | 0.209608 / 0.137 | 0.011288 | 0.112176 / 0.132 | 0.003696 |

主要结论：

1. **Qwen I=128 大 Shape 只剩路由和首次量化这一主要正向差距。** M=16384 的 GEMM1、GEMM2、Unpermute 分别比 Native 快 0.192952、0.357244、0.063080 ms，但 Route+Q1 慢 0.906876 ms；扣除 Native 辅助 kernel 后总差距仅 0.241272 ms。
2. **Qwen I=512 的 GEMM1 已反超，剩余瓶颈是 MidQ、down GEMM 和 Route+Q1。** M=16384 的 GEMM1 为 1.646396 vs 2.006672 ms，MAC ratio 为 0.720 vs 0.565；但 MidQ 多 1.288600 ms、GEMM2 慢 1.201644 ms、Route+Q1 慢 0.978204 ms。down GEMM 的 MAC ratio 仍只有 0.289，低于 Native 的 0.407。
3. **285B prefill 的两次 GEMM 都已接近或超过 Native，独立 MidQ 成为决定性差距。** GEMM1 快 2.331524 ms，GEMM2 仅慢 0.339500 ms，但独立 MidQ 为 8.656680 ms，大于 7.348136 ms 的总差距。后续继续做通用 GEMM tile 调参的收益空间有限，真正融合中间量化 epilogue 更直接。
4. **DeepSeek 仍需优化 grouped GEMM 调度。** M=256 的 GEMM1/GEMM2 分别慢 1.312516/0.527032 ms，且两边 MAC ratio 都较低，不能仅靠峰值 Cube 利用率解释；小 M/group 的权重读取、tile 调度和流水空隙仍是重点。
5. **Mixtral M=512 的主要差距也已转向 MidQ。** GEMM1 已略快于 Native，MidQ 为 0.459760 vs 0.053768 ms；GEMM2 和 Route+Q1 仍有较小差距。
6. **285B decode 已稳定显示反超。** 本轮 Profile SpeedUp 为 1.136458，正式 benchmark 为 1.096304；绝对差距小，仍应避免把跨轮随机路由波动解释成额外优化收益。

本轮不支持继续统一调整全部 Shape 的 GEMM 配置。后续优先级应为：独立 MidQ 的真正融合或新分块 epilogue、Qwen Route+Q1、Qwen I=512 down GEMM，以及 DeepSeek 小 M/group 的 grouped GEMM 调度。20x 目标仍未达到，但当前主要矛盾已与第 17 节明显不同。



## 24. MidQ 独立量化优化

第 23 节的全量 Profile 表明，独立 MidQ 是最大剩余差距。本轮不调用 CANN 原生量化或 Ascend C，仍使用纯 Triton，分别优化大 K stats、无 stats 宽行和 K=2048 路径；K=512 保留第 19 节的 16 行常驻实现。

### 24.1 瓶颈与候选实验

原实现存在三种情况：

- 大 K stats 使用 `ROWS=1、BLOCK_K=1024` 的宽二维 tile，并使用通用 floor/fraction/odd RNE 舍入链。
- 无 stats 的宽行使用同样的二维块，两遍读取 BF16 输入。
- K=2048 调用通用单行量化，K=512 已经是 magic RNE + 16 行常驻单遍路径。

参考 Ascend FP8 量化的一维连续块和窄块设计，分别试验 magic RNE、行块/列块、一维 flat tile、`num_warps` 和 `num_stages`。独立结果如下：

| 场景 | 原实现 (ms) | 最佳候选 (ms) | 结论 |
|---|---:|---:|---|
| stats，65536x4096 | 8.647864 | 4.387764，二维 ROWS=4/BK=512/stages=2 | 采用；约 1.97x |
| 同上 | 8.647864 | 4.379090，一维整行 | 与最佳二维基本持平，不额外引入 stats flat kernel |
| stats，1024x14336 | 0.459760 | 0.259640，二维 ROWS=4/BK=512/stages=2 | 采用；约 1.77x |
| 无 stats，1024x14336 | 0.669256 | 0.385832，一维 BK=2048/stages=2 | 采用；约 1.74x |
| 无 stats，2048x2048 | 0.169004 | 0.128561，一维整行常驻 | 采用；约 1.31x |
| 无 stats，131072x512 | 1.289818 | 1.288264，原 16 行常驻 | 一维方案约 3.88 ms，保留原路径 |

只把通用 RNE 改为 magic RNE，285B stats 从约 8.40 ms 降为 6.55 ms；剩余收益主要来自 4 行 x 512 列的 tile。二维大块和更大的二维列块会因 UB 溢出无法编译。`num_warps=1/2/4/8` 对最佳配置影响很小，保留 4。

小 decode 和非整除宽行也做了新旧 host 路径逐元素对拍：2/8/32/64 行 K=14336、8 行 K=4096、6 行 K=5136 和 8 行 K=2048 均一致，独立测量约有 1.03～1.21x 收益。

### 24.2 最终路径

| 输入形态 | 最终实现 |
|---|---|
| K=512，无 stats | 原 16 行常驻 magic RNE，不修改 |
| K=2048 | 新的一维整行常驻 magic RNE，单遍读取 |
| K>2048，无 stats | 新的一维 BLOCK_K=2048 宽行量化，两遍读取，magic RNE，stages=2 |
| K>=4096，有 stats | 原 stats kernel 改为 ROWS=4、BLOCK_K=512、stages=2，大 K 使用 magic RNE |
| 小 K stats | 保留原通用 RNE，避免额外 UB 和兼容性问题 |

非整除宽行沿用 overlap 尾块语义；NaN、Inf、零行 epsilon、除法 `tl.div_rn` 和 INT8 clamp/RNE 语义不变。K=2048 手工传入 stats 时直接走一维常驻路径，避免原 stats 宽二维 tile 的 UB 溢出；生产 GMM 不会为该 K 生成 stats。

### 24.3 正确性

量化专项新增 K=2048 和全部 INT8 halfway 点，并直接对 PyTorch 动态量化参考校验 INT8 输出；stats 与非 stats 的 scale 继续要求逐元素一致。零行 scale 对 Torch 参考沿用原有 BF16 epsilon 的 `rtol=1e-3` 口径。

完整组合：

```bash
PYTHONPATH="src:$PYTHONPATH" ASCEND_RT_VISIBLE_DEVICES=2 \
pytest -q tests/test_fused_experts_impl.py::test_fused_moe_int8_ascend_dynamic_quant_scatter \
  tests/test_fused_experts_impl.py::test_fused_moe_int8_ascend_quant_tile_stats \
  tests/test_fused_experts_impl.py::test_fused_moe_int8_ascend_unsort_weighted_sum \
  tests/test_fused_experts_impl.py::test_fused_moe_int8 \
  tests/test_fused_experts_impl.py::test_fused_moe_int8_ascend_production_baseline
# 30 passed in 123.17s
```

覆盖 NaN/Inf、signed zero、全部 halfway 点、非整除行和列、K=512/2048/4096/5136/14336、Native 直接对拍和完整 INT8 MoE。生产路径无 Torch compute fallback 检查为 0 violations，Python 语法与 `git diff --check` 通过。

### 24.4 正式全量 kernel benchmark

执行：

```bash
PYTHONPATH="src:$PYTHONPATH" ASCEND_RT_VISIBLE_DEVICES=2 \
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json \
  --output .pytest_cache/fused_moe_int8_25_kernel_midq.json
# 1 passed in 395.11s，25 Shape 全部 SUCCESS
```

代表 Shape 与第 22.5 节正式结果对比：

| Shape | 本轮 Native (ms) | 上轮 Gems (ms) | 本轮 Gems (ms) | 上轮 SpeedUp | 本轮 SpeedUp |
|---|---:|---:|---:|---:|---:|
| Mixtral M=1 | 0.329229 | 0.354603 | 0.347274 | 0.937910 | 0.948037 |
| Mixtral M=512 | 1.847138 | 2.283133 | 2.141029 | 0.774407 | 0.862734 |
| DeepSeek M=1 | 0.329954 | 0.384817 | 0.352325 | 0.836811 | 0.936506 |
| DeepSeek M=256 | 7.559756 | 9.757057 | 9.624407 | 0.776399 | 0.785478 |
| Qwen I=128 M=16384 | 4.394410 | 4.605383 | 4.598586 | 0.949078 | 0.955600 |
| Qwen I=512 M=16384 | 4.881243 | 7.738813 | 7.788995 | 0.629309 | 0.626685 |
| 285B prefill | 24.012343 | 31.159330 | 26.666459 | 0.763229 | 0.900470 |
| 285B decode | 0.368787 | 0.344435 | 0.333920 | 1.096304 | 1.104416 |

Qwen K=512 路径未修改，其小幅变化属于跨进程测量波动。DeepSeek 小 Shape 还受到随机 expert 分布影响，不能把全部总时间变化都归因于 MidQ。

家族逐 Shape SpeedUp 几何平均：

| Family | 上轮 | 本轮 |
|---|---:|---:|
| Mixtral 7 Shape | 0.744018 | 0.777256 |
| DeepSeek 6 Shape | 0.811047 | 0.831035 |
| Qwen I=128 5 Shape | 0.928436 | 0.934753 |
| Qwen I=512 5 Shape | 0.640133 | 0.639709 |
| 285B 2 Shape | 0.914730 | 0.997243 |

全量 25 Shape 几何平均 SpeedUp 为 **0.783289 -> 0.804093**，算术平均为 **0.793683 -> 0.814763**；Qwen 10 Shape 几何平均为 0.773285，算术平均为 0.787764。285B prefill 正式 SpeedUp 达到 0.900470，decode 保持反超。

### 24.5 修改后代表 Shape Profile

使用与第 23 节相同的 5 次 Level1 PipeUtilization Profile，采集 8 个代表 Shape，原始数据位于 `.pytest_cache/ascend_int8_midq_profile/summary.json`。

| Shape | 本轮 Native Total | 旧 Gems Total | 本轮 Gems Total | Profile SpeedUp | 旧 MidQ | 本轮 MidQ | MidQ 降幅 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixtral M=16 | 1.010184 | 1.195156 | 1.191008 | 0.848176 | 0.031608 | 0.020064 | 36.52% |
| Mixtral M=64 | 1.026044 | 1.491220 | 1.381096 | 0.742920 | 0.077832 | 0.045528 | 41.50% |
| Mixtral M=512 | 1.833140 | 2.290908 | 2.153676 | 0.851168 | 0.459760 | 0.262828 | 42.83% |
| DeepSeek M=256 | 7.570240 | 9.692840 | 9.687788 | 0.781421 | 0.162576 | 0.106412 | 34.55% |
| Qwen I=128 M=16384 | 4.302192 | 4.542180 | 4.538528 | 0.947927 | 0 | 0 | — |
| Qwen I=512 M=16384 | 4.890576 | 7.833100 | 7.755736 | 0.630575 | 1.288600 | 1.288172 | 0.03% |
| 285B prefill | 23.664764 | 31.119312 | 26.720424 | 0.885643 | 8.656680 | 4.287920 | 50.47% |
| 285B decode | 0.401328 | 0.351404 | 0.356788 | 1.124836 | 0.011288 | 0.008628 | 23.56% |

285B prefill 的 GEMM1/GEMM2 为 13.652940/6.968140 ms，旧值为 13.680060/6.972268 ms，未发生回退；总时间下降 4.398888 ms，与 MidQ 的 4.368760 ms 收益一致。Qwen I=128 和 I=512 的 GEMM 路径未改，Profile 仅有正常波动。

本轮把最大单点 MidQ 约减半，但没有消除 BF16 cache2 的物化和读取。后续剩余重点为 Qwen I=512 的独立 MidQ/down GEMM、285B 的真正融合量化 epilogue，以及 Qwen Route+Q1；20x 总目标仍未达到。



## 25. 全分支访存连续性审计与 Unpermute 实验

本轮排查当前 Ascend INT8 Fused MoE 的所有执行分支，目标是减少离散 load。结论是：主要计算路径已经采用连续读，剩余不规则读集中在 Unpermute 的 top-k 行聚集；两种消除或合并该 gather 的候选均未取得可接受的正确性和总性能，因此本轮不修改生产 kernel。

### 25.1 各分支的实际访问模式

| 分支 | Load 模式 | 主要瓶颈与结论 |
|---|---|---|
| chunk count/meta | topk_ids 和 chunk_counts 均按线性偏移连续读取 | chunkscatter 的 MTE3 约 0.73，瓶颈在排序和离散写，不在这些 load |
| Q1 persistent/single/wide | 每个 program 读连续 hidden 行，inverse 也按 flat id 连续读取 | MTE2 约 0.16、MTE3 约 0.65；当前是连续读+离散写，改回 sorted gather 会变成更差的离散读 |
| GEMM1/GEMM2 | A 沿 K 连续，权重 `[N,K]` 沿 K 连续，scale 连续 | group 边界只改变 expert 基址，没有逐元素间接寻址；额外连续性标注不会改变全局内存访问 |
| MidQ | cache2、qcache2 和 tile stats 都连续 | 第 24 节的一维/窄块优化已改善实际读路径；当前主要仍是 Vector 量化计算 |
| Unpermute | inverse 和 weights 连续，cache3 按 inverse 聚集 top-k 行；每行内部 BLOCK_N 连续 | AIV MTE2 为 0.976～0.990，是唯一明显受读取侧限制的不规则访问 |
| tiny/decode align | expert 权重或 sorted hidden 存在行级跳转，但行内连续 | 小 Shape 专用分支，不在当前 25 个主测 Shape；不能用多 kernel 通用路径直接替代 |
| decode down | Q 和 expert 权重存在行级跳转，K 方向连续 | 同样是小 Shape 专用路径，保持现状 |

因此，“所有 load 都连续”不是无成本改写。专家分组要求 GEMM 输入按 expert 排序，而最终输出需要按原 token 还原，重排必须发生在某个阶段。当前把它放在输出规模较小的路由和 Unpermute，而不是 GEMM 主数据流。

### 25.2 候选一：top-k 二维批量 gather

将原实现的 8 次一维行 load 合并为一个 `[top_k,BLOCK_N]` 二维 load，再用 `tl.sum` 归约。结果：

| Shape | 原 Unpermute (ms) | 最佳二维 gather (ms) | 输出检查 |
|---|---:|---:|---|
| Qwen M=16384/H=2048/top-k=8 | 0.523877 | 0.578452 | 非逐元素一致，max diff=0.000244140625 |
| 285B M=8192/H=4096/top-k=8 | 0.522809 | 0.585136 | 非逐元素一致，max diff=0.00390625 |

大 Shape 性能回退约 10%，而且 `tl.sum` 改变原 top-k 顺序累加语义。小 Shape 虽然部分配置约快 5%～12%，但逐元素一致只是当前随机输入未触发舍入差异，不能据此推广，故不采用。

### 25.3 候选二：down GEMM 重排输出以换取连续 Unpermute

实验让 down GEMM 根据 forward permutation 直接按原 token/top-k 顺序写 cache3，随后 Unpermute 使用 identity permutation 完全连续读。总时间包含额外 inverse→forward 排列 kernel，输出与原路径逐元素一致。

| Shape | 原 down+Unpermute (ms) | 连续 Unpermute 方案 (ms) | 原/新 |
|---|---:|---:|---:|
| Qwen I=128，M=16384 | 1.583454 | 12.713260 | 0.125x |
| Qwen I=512，M=16384 | 3.180864 | 22.664948 | 0.140x |

连续读收益远不能抵消 down GEMM 离散写和重排成本，明确不采用。该实验也说明不能只比较 Unpermute 局部耗时，必须把产生连续布局的上游成本计入。

### 25.4 结论

- 保留第 24 节已经验证有效的 MidQ 连续/窄块读取优化。
- 不对 Q1、GEMM 或 Unpermute 做只会转移离散访问位置的伪优化。
- Unpermute 的行 gather 是当前 expert-sorted cache3 布局的固有成本；在保持纯 Triton、输出语义和总性能的前提下，本轮两种替代方案均不成立。
- 本轮没有生产代码变更，因此不重复第 24 节已经通过的 30 项正确性和 25 Shape 全量 benchmark。后续性能工作应继续针对 Route 离散写、Qwen down GEMM 和真正的融合 epilogue，而不是添加无实际作用的 load 连续标注。



## 26. GEMM1+SwiGLU+quant 真正融合候选

本轮针对第 24 节仍存在的独立 MidQ，尝试两种纯 Triton 融合路径。结论先行：两种路径都能保持数值语义，但性能或 UB 不满足采用条件，生产路径仍保留第 24 节的独立 MidQ 最优实现。

### 26.1 融合的核心约束

per-token dynamic INT8 scale 需要整行所有 I 列的最终 SwiGLU 结果：

```text
scale[row] = max(abs(cache2[row, 0:I])) / 127
```

因此，在整行计算完成之前不能生成最终 INT8。现有 `N<=512` 融合 kernel 让整行驻留并直接量化；扩大 I 后会出现 Cbuf 溢出。缩小 M tile 虽能编译，但会显著增加权重重复读取，前面已验证不可行。真正融合必须解决整行统计与 tile 计算之间的矛盾，不能只把 `FUSE_QUANT` 打开。

### 26.2 候选一：down GEMM 加载 BF16 时现场量化

方案为：GEMM1 输出 BF16 和 stats，down GEMM 在 K loop 中把 BF16 activation 转成 INT8，再立即执行 INT8 dot，不再物化 qcache2。另用轻量 kernel 从 stats 生成 scale。

该方案的 C、INT8 和最终输出均可与原路径逐元素一致，但 down GEMM 的每个 N tile 都会重新加载并量化相同 activation。N/BLOCK_N 越大，重复量化越严重，同时 BF16 和 FP32 临时值增加 UB 压力。

| Shape | 独立 MidQ+down (ms) | 最佳 down 内量化 (ms) | 结果 |
|---|---:|---:|---|
| Qwen I=512，M=16384 | 3.894240 | 12.416076 | 约 3.19x 回退 |
| 285B prefill | 11.218636 | 64.578967 | 约 5.76x 回退 |
| DeepSeek M=256 | 3.168128 | 7.574200 | 约 2.39x 回退 |
| Mixtral M=512 | 0.891748 | 3.844536 | 约 4.31x 回退 |

所有成功配置的最终输出均逐元素一致，但性能明确不采用。大量 BK=512 或 BM=128 配置还因 UB 溢出无法编译。

### 26.3 候选二：行块负责的 GEMM1 单 kernel 融合

方案为：每个 persistent program 负责一个 M tile 的全部 N tile。program 内维护该 M 行块的 amax 和 NaN 统计，所有 N tile 完成后立即计算 scale，并在同一 kernel 内读取刚写出的 BF16 行块、生成 qcache2。

该设计具有以下特点：

- 不需要整行 Cbuf 常驻，GEMM tile 仍按原大小计算。
- 不重复执行 GEMM，也不在 down 中重复量化。
- amax/NaN 直接保存在 program 内，不写读全局 tile stats。
- BF16 行块刚写完就被量化，理论上可提高缓存命中并与其他行块的 GEMM 重叠。
- 仍保留 BF16 中转，因此是单 kernel 融合，不是完全消除 BF16 物化。

结果：

| Shape | 独立 GEMM1+MidQ | 行块融合 | 正确性 |
|---|---:|---:|---|
| Qwen I=512，M=16384 | 2.900504 ms | BM128/BN128/BK512 需要 3176448 bits UB，超过 1572864 bits | 无法编译 |
| 285B prefill，BM64 | 17.921552 ms | 28.457895 ms | C、Q、scale 全部逐元素一致 |
| 285B prefill，BM128/BN64 | 17.921552 ms | 28.880963 ms | C、Q、scale 全部逐元素一致 |

行块负责调度降低了原 grouped GEMM 的 Cube 效率，融合后的量化与统计也增加 UB 生命周期。当前收益不足以抵消这些成本，不采用。

### 26.4 结论与后续边界

- 当前最优仍是第 24 节：285B MidQ 为 4.287920 ms，正式 285B prefill SpeedUp 为 0.900470。
- down 内量化会因 N tile 重复量化而失败；行块单 kernel 融合会遇到 UB 和 Cube 调度回退。
- Native 的 `GroupedMatmulSwigluQuantWeightNZ` 是面向该融合专门实现的 CANN 算子，不能据此推断通用 Triton tile 也能无成本达到同样效果。
- 若继续研究纯 Triton 真正消除 BF16 的方案，需要新的分块 epilogue、跨 tile 行归约或编译器/on-chip 支持，而不是重复本轮两种调度。
- 本轮没有生产代码变更，不重复第 24 节已经通过的 30 项正确性和 25 Shape 全量 benchmark。实验脚本和日志保留在 `.pytest_cache/bench_down_bf16_quant_fusion*` 与 `.pytest_cache/bench_gmm_rowowner_quant_fusion*`。



## 27. 独立 MidQ 的除法、NaN 与转换后续实验

在第 24 节独立 MidQ 优化和第 26 节融合候选均未优于独立路径后，本轮继续针对 MidQ 的 Vector 计算成本做实验。三类新方向均未通过性能或正确性门槛，没有修改生产代码。

### 27.1 每行倒数与 Newton 修正

原实现对每个元素执行 `tl.div_rn`。候选改为每行只计算一次精确倒数，再逐元素乘法；第二个候选增加一次 Newton 残差修正。scale 本身不变。

| 场景 | 实现 | 时间 (ms) | 与原 INT8 不一致数量 |
|---|---|---:|---:|
| 131072x512，约 6700 万元素 | 原 `tl.div_rn` | 1.286344 | 0 |
| 同上 | 每行倒数+乘法 | 1.299656 | 16395 |
| 同上 | 倒数+Newton | 1.448926 | 7613 |
| 65536x4096，约 2.68 亿元素 | 原 `tl.div_rn` | 4.289924 | 0 |
| 同上 | 每行倒数+乘法 | 4.295188 | 35756 |
| 同上 | 倒数+Newton | 5.023882 | 10424 |

乘法版没有性能收益，且会改变部分 INT8 halfway 边界结果；Newton 版更慢且仍不能保持逐元素一致。因此不采用，也不通过放松量化语义换取近似性能。

### 27.2 NaN 归约和 BF16 abs-max

在 K=512 常驻 kernel 上测试：

- 用整数 `has_nan` 归约替代 FP32 `nan_term` 求和。
- 在 BF16 上完成 abs-max，只把最终 scale 转 FP32。

| 实现 | 时间 (ms) | INT8/scale 检查 |
|---|---:|---|
| 原 FP32 NaN 求和和 abs-max | 1.281390 | 基准 |
| 整数 has_nan | 1.501356 | 零不一致，scale 一致 |
| 整数 has_nan + BF16 abs-max | 1.525086 | 零不一致，scale 一致 |

两种方案语义正确但性能回退，不采用。该结果说明当前瓶颈不能简单归因于 NaN 求和或 abs-max 的 FP32 转换。

### 27.3 一维 INT8 舍入与存储

参考 FP8 量化，将 quotient、INT8 舍入和输出偏移展平为一维，并尝试更大行块：

| 配置 | 结果 |
|---|---|
| 原 16 行二维路径 | 1.280448 ms |
| 16 行一维转换 | 601.479297 ms，且 58511984 个 INT8 不一致 |
| 32 行一维转换 | UB 需要 3164672 bits，超过 1572864 bits |
| 64 行一维转换 | UB 需要 6312448 bits，超过 1572864 bits |

一维路径在当前 Triton Ascend 编译器上出现严重错误和异常耗时，明确不能使用。32/64 行也无法满足 UB 约束。

### 27.4 当前结论

在“纯 Triton、保持 `tl.div_rn` 和全部 NaN/Inf/halfway 语义、禁止 CANN/Ascend C”的约束下，独立 MidQ 经过本轮三类实验后已接近当前实现的局部最优：

- K=512 保留 16 行常驻 magic RNE。
- K>=4096 stats 保留 4 行 x 512 列、两阶段流水和 magic RNE。
- K=2048 与无 stats 宽行保留第 24 节的一维路径。

继续重复调 `num_warps`、行块或近似除法没有证据支持。后续性能工作应转向 Qwen down GEMM、Route+Q1，或等待新的编译器精确除法/融合 epilogue 能力；本轮不重复第 24 节已通过的正确性和全量性能测试。实验日志位于 `.pytest_cache/bench_midq_reciprocal_candidates.log`、`.pytest_cache/bench_midq_nan_flat_candidates.log` 和 `.pytest_cache/bench_midq_flat_q_candidates.log`。



## 28. FlagTree TLE/DSA 指令调研与候选实验

本轮参考 `/workspace/FlagTree` 的 TLE Python API、CommonIR/Ascend 测试和 TensorView benchmark，重新评估此前因编译器能力未采用的方向。当前安装为 Triton/FlagTree 3.5.1，目标接口均存在。

### 28.1 可用能力与当前算子的匹配

| TLE/DSA 能力 | 与本算子的关系 | 本轮结论 |
|---|---|---|
| `dsa.alloc/copy/to_tensor` | 显式 UB/L1 buffer 和 DMA | 可作为后续 GEMM/量化 buffer 实验基础 |
| `dsa.div` | UB 向量除法 | frontend 最终调用普通 `semantic.truediv`，不等价于当前要求的 `tl.div_rn`；第 27 节近似除法已失败，不优先 |
| `make_gather_scatter_view + tile_load/tile_store` | 多行 gather/scatter DMA | Q1 scatter 可编译且输出一致，但完整 MoE 收益不稳定；Unpermute 组合受 lowering 限制 |
| `tile_cube_launch/wait` | 显式 L1/L0A/L0B/L0C Cube 计算 | 是后续 GEMM 候选，但需先写独立 grouped matmul 验证，不能未经验证直接替换当前高效 `tl.dot` |
| `tile_set_flag/wait_flag/pipe_barrier` | Cube/Vector 流水同步 | 可能用于真正的融合 epilogue，当前先解决基础 buffer 和调度正确性 |
| `extract_slice/insert_slice` | 片上 tile 切分 | 与 TensorView gather 混用时触发当前编译器 `TCoreTypeAttr` 错误 |

FlagTree 的 `matmul_double_buffer.py` 注释还说明，部分相同 shape/dtype buffer 会被 CommonIR 合并，手写 double buffer 可能产生错误结果。因此本轮没有把未验证的显式 Cube 双缓冲直接用于生产 MoE。

### 28.2 Q1 TensorView scatter

候选保持 hidden 连续读取、原 `tl.div_rn` 和 magic RNE，只把 top-k 的多次离散 `tl.store` 合并为一个 `[top_k,K]` TensorView scatter。

非 persistent 结果：

| Shape | 原 Q1 (ms) | TensorView (ms) | 正确性 |
|---|---:|---:|---|
| M=1036/H=2048 | 0.175026 | 0.143226 | Q/scale 全一致 |
| M=16384/H=2048 | 0.871536 | 1.347792 | Q/scale 全一致 |
| M=8192/H=4096 | 0.850554 | 1.312588 | Q/scale 全一致 |

persistent TensorView 结果：

| Shape | 原 Q1 (ms) | persistent TensorView (ms) |
|---|---:|---:|
| M=1036/H=2048 | 0.165456 | 0.161216 |
| M=16384/H=2048 | 0.865322 | 1.353376 |
| M=8192/H=4096 | 0.849324 | 1.311490 |

小 M 的孤立测试有收益，因此曾实现仅 `M<4096、H<=2048` 的 fast path，并通过 `FLAGGEMS_ASCEND_TENSORVIEW_STRICT=1` 下 14 项测试。但完整 MoE Profile 中两个 M=1036 Shape 的 TensorView Q1 都约为 0.099 ms，Route+Q1 比原路径增加约 0.030 ms。相同输入完整 MoE A/B 又表现为 I=128 快约 2.8%、I=512 慢约 2.0%，收益不稳定，已撤回该 fast path。

结论：孤立 kernel 的 DMA scatter 收益不能替代完整 MoE 验收。当前真实 expert-sorted inverse 分布、后续 GEMM 和缓存状态都会改变结果。

### 28.3 Unpermute TensorView gather

尝试三种方式：

1. 批量 `tile_load` 后用 `dsa.extract_slice` 按原 top-k 顺序累加。
2. 每个 top-k 行单独 `tile_load`，保持原累加顺序。
3. 批量 `tile_load` 后用标准 `tl.gather` 取行，再按原顺序累加。

三者均在当前 FlagTree/CANN lowering 中报 `expected mlir::hivm::TCoreTypeAttr`，未进入设备执行。没有通过 `tl.sum` 改变累加顺序来绕过，因为第 25 节已证明那会破坏逐元素一致性。Unpermute 保持第 19 节实现。

### 28.4 当前结论与后续 TLE 使用边界

- 本轮没有生产代码变更，当前最优仍是第 24 节的 MidQ 实现及其全量性能结果。
- TensorView 不是所有离散访问的免费替代品，必须同时检查真实路由分布、完整 MoE 和跨阶段缓存影响。
- `dsa.div` 不能视为 `tl.div_rn` 的直接加速替代品。
- 后续若继续 TLE，应从独立 grouped INT8 GEMM 开始验证 `tile_cube_launch/wait`、L1/L0 buffer 和同步，再考虑接入 MoE；不要在当前高效 GEMM 上一次性混合改写 Cube、量化 epilogue 和调度。
- 实验脚本位于 `.pytest_cache/bench_q1_tensorview_*` 和 `.pytest_cache/bench_unsort_tensorview_*`，完整 Q1 Profile 位于 `.pytest_cache/ascend_int8_q1_tensorview_profile/`。



## 29. 当前最终代码的全量 Profile 差异

在第 28 节 TLE 实验全部撤回后，重新对当前最终代码采集完整 25 Shape、Native/FlagGems 共 50 份 Profile。口径仍为同输入、两边各预热 2 次、Profiler 内执行 5 次、Level1 PipeUtilization。原始数据位于 `.pytest_cache/ascend_int8_distribution/`，MidQ 优化前的全量数据备份在 `.pytest_cache/ascend_int8_distribution_pre_midq/`。

### 29.1 总体结果

| 指标 | MidQ 优化前全量 Profile | 当前全量 Profile |
|---|---:|---:|
| Native 总设备时间 | 82.199540 ms | 82.576620 ms |
| FlagGems 总设备时间 | 106.934924 ms | **102.169112 ms** |
| FlagGems-Native 总差距 | 24.735384 ms | **19.592492 ms** |
| 逐 Shape SpeedUp 几何平均 | 0.792939 | **0.806769** |
| 逐 Shape SpeedUp 算术平均 | 0.803969 | **0.819002** |

当前 FlagGems 总时间相对 MidQ 优化前下降 4.46%，总差距缩小约 20.79%。最新正式 `--mode kernel` 的几何/算术平均为 0.804093/0.814763，与本轮 Profile 的 0.806769/0.819002 一致，绝对差异来自测量方法和跨进程输入波动。

### 29.2 当前全量阶段差距

| 阶段 | Native Total | 当前 Gems Total | Gems-Native | 当前总差距贡献 |
|---|---:|---:|---:|---:|
| Route+Q1 | 4.742012 | 10.620224 | +5.878212 | 30.00% |
| GEMM1 | 48.453812 | 49.170812 | +0.717000 | 3.66% |
| MidQ | 0.144704 | 8.258172 | +8.113468 | 41.41% |
| GEMM2 | 24.162916 | 30.248920 | +6.086004 | 31.06% |
| Unpermute | 4.084376 | 3.870984 | -0.213392 | -1.09% |
| Other | 0.988800 | 0 | -0.988800 | -5.05% |
| Total | 82.576620 | 102.169112 | +19.592492 | 100% |

MidQ 总量从优化前的 13.250000 ms 降为 8.258172 ms，下降 37.67%。GEMM1 总量只比 Native 多 0.717000 ms，已经不是全局主要差距；当前差距基本由 MidQ、GEMM2 和 Route+Q1 三项构成。Unpermute 总量仍略快于 Native。

### 29.3 当前家族差异

家族 SpeedUp 为家族内全部 Shape 求和后的 Native/FlagGems，不是逐 Shape 几何平均。

| Family | Native Total | Gems Total | 家族 SpeedUp | Gems 主要阶段占比 |
|---|---:|---:|---:|---|
| Mixtral | 6.861452 | 9.140976 | 0.750626 | GEMM1 55.1%、GEMM2 33.3%、MidQ 6.6% |
| DeepSeek | 26.079144 | 32.291724 | 0.807611 | GEMM1 66.4%、GEMM2 30.9% |
| Qwen I=128 | 11.438788 | 12.127696 | 0.943195 | Route+Q1 34.3%、GEMM1 29.5%、GEMM2 23.1% |
| Qwen I=512 | 13.594896 | 21.469048 | 0.633232 | GEMM2 34.2%、Route+Q1 19.9%、GEMM1 24.3%、MidQ 14.6% |
| 285B | 24.602340 | 27.139668 | 0.906509 | GEMM1 51.3%、GEMM2 26.2%、MidQ 15.8% |

逐 Shape Profile 中，285B prefill 为 0.903424、285B decode 为 1.146671、DeepSeek M=1 为 1.033799、Qwen I=128 M=16384 为 0.950279。Qwen I=512 仍最弱，M=1036 和 M=16384 分别为 0.609802 和 0.620560。

### 29.4 代表 Shape 的当前剩余差距

| Shape | 当前总差距 | 主要正向差距 | 已反超阶段 |
|---|---:|---|---|
| Mixtral M=512 | 0.335660 ms | MidQ +0.207204、GEMM2 +0.088268、Route +0.080864 | GEMM1 -0.035460 |
| DeepSeek M=256 | 2.105812 ms | GEMM1 +1.376148、GEMM2 +0.515488、MidQ +0.108684、Route +0.108984 | Other -0.046176 |
| Qwen I=128 M=16384 | 0.225968 ms | Route+Q1 +0.917144 | GEMM1 -0.190972、GEMM2 -0.383740、Unpermute -0.061896 |
| Qwen I=512 M=16384 | 2.979036 ms | MidQ +1.288184、GEMM2 +1.218880、Route+Q1 +0.974608 | GEMM1 -0.376236、Unpermute -0.072760 |
| 285B prefill | 2.587812 ms | MidQ +4.290828、Route+Q1 +0.761728、GEMM2 +0.360840 | GEMM1 -2.742900、Unpermute -0.027348 |

当前优化优先级没有改变：Qwen I=512 的 MidQ/down GEMM/Route、DeepSeek grouped GEMM、285B 的独立 MidQ，以及 Qwen I=128 的路由离散写。TLE 实验没有改变这些生产路径和瓶颈结论。50 份 Profile 的阶段和均与各自总设备时间一致。



## 30. GEMM1+MidQ 合并归因分析

Native 的 `GroupedMatmulSwigluQuantWeightNZ` 已包含中间量化，因此第 29 节单列的 GEMM1 差距不能代表完整第一阶段。公平的端到端比较应是 `GEMM1+MidQ`，同时还应拆解 FlagGems 纯 GEMM1 是否已经落后。

### 30.1 全部 Shape 合并结果

| 口径 | Native | FlagGems | 差距 |
|---|---:|---:|---:|
| GEMM1+MidQ | 48.598516 ms | 57.428984 ms | **+8.830468 ms** |
| 其中纯 GEMM1 | 48.453812 ms | 49.170812 ms | +0.717000 ms |
| 其中 MidQ | 0.144704 ms | 8.258172 ms | +8.113468 ms |

第一阶段合计差距占当前总差距的 **45.07%**，仍是最大阶段。但纯 GEMM1 总量只慢 0.717000 ms，不能把全部第一阶段差距都归因于 GEMM tile 或 Cube 计算。

### 30.2 家族合并与纯 GEMM 拆解

| Family | Native G1+MidQ | Gems G1+MidQ | 合并差距 | 纯 GEMM1 差距 | 归因 |
|---|---:|---:|---:|---:|---|
| Mixtral | 4.495392 | 5.641184 | +1.145792 | +0.688328 | GEMM1 与 MidQ 都有问题，纯 GEMM 约占合并差距 60% |
| DeepSeek | 17.092660 | 21.666312 | +4.573652 | +4.348836 | **主要是纯 GEMM1，约占合并差距 95%** |
| Qwen I=128 | 4.173568 | 3.572368 | -0.601200 | -0.601200 | 两边均融合，FlagGems 已更快 |
| Qwen I=512 | 6.164560 | 8.337876 | +2.173316 | **-0.958068** | 纯 GEMM1 更快，差距来自独立 MidQ |
| 285B | 16.672336 | 18.211244 | +1.538908 | **-2.760896** | 纯 GEMM1 明显更快，差距来自独立 MidQ |

### 30.3 代表 Shape 证据

| Shape | Native G1+MidQ | Gems G1+MidQ | 合并差距 | 纯 GEMM1 差距与 MAC | 判断 |
|---|---:|---:|---:|---|---|
| Mixtral M=512 | 1.163068 | 1.334812 | +0.171744 | -0.035460；0.665 vs 0.476 | 该大 Shape 主要是 MidQ；家族内其他 M 仍有 GEMM 问题 |
| DeepSeek M=256 | 4.986104 | 6.470936 | +1.484832 | +1.376148；0.121 vs 0.151 | **纯 GEMM1 是主瓶颈** |
| Qwen I=128 M=16384 | 1.502624 | 1.311652 | -0.190972 | -0.190972；0.298 vs 0.226 | 已反超 |
| Qwen I=512 M=16384 | 2.021168 | 2.933116 | +0.911948 | -0.376236；0.718 vs 0.561 | 纯 GEMM1 更快，MidQ 是差距 |
| 285B prefill | 16.452368 | 18.000296 | +1.547928 | -2.742900；0.776 vs 0.545 | 纯 GEMM1 明显更快，MidQ 是差距 |

Native 融合 kernel 的 MAC ratio 会被其内部量化 epilogue 稀释，不能只凭 Native MAC 较低就判断其 GEMM 效率低；需要同时看合并耗时和 FlagGems 纯 GEMM 的独立数据。

### 30.4 修正后的优化解释

- **DeepSeek：确实仍是 GEMM1 问题。** M=256 的纯 GEMM1 慢 1.376148 ms，占其第一阶段合并差距约 92.7%；应继续研究小 M/group 的 grouped 调度、权重读取和 Cube 流水。
- **Mixtral：按 M 分型。** 家族纯 GEMM1 有差距，但 M=512 已略快，不能统一调大块；应分析中小 M 的 tile 和 MidQ。
- **Qwen I=512、285B：不是纯 GEMM1 落后。** 两者纯 GEMM1 分别快 0.958068/2.760896 ms，独立 MidQ 才造成第一阶段落后，继续统一调 GEMM1 tile 很可能回退。
- **Qwen I=128：第一阶段已反超。** 当前主要差距仍是 Route+Q1。

因此，第 29 节“GEMM1 总量接近”只适用于全局纯 kernel 汇总，不能替代分家族判断。后续应优先处理 DeepSeek/Mixtral 中小 M 的 GEMM，而不是继续调整 Qwen I=512 和 285B 的 GEMM1。



## 31. GEMM 定向调参与 TLE GEMM 尝试

第 30 节合并归因表明，DeepSeek 纯 GEMM 仍有差距，Qwen I=512 主要是 down GEMM 和 MidQ。本轮按家族分别优化，不再统一修改所有 GEMM tile。

### 31.1 普通 Triton 配置筛选

Qwen I=512 down 当前配置为 BM128/BN256/BK128 且不启用 pipeline。独立测试结果：

| 配置 | 时间 (ms) | 输出 |
|---|---:|---|
| BM128/BN256/BK128，无 pipeline | 1.970128 | 与原结果一致 |
| BM128/BN256/BK128，pipeline | 1.845696 | 一致 |
| BM128/BN256/BK256，无 pipeline | 1.377456 | 一致 |
| BM128/BN256/BK256，pipeline | 1.299152 | 一致 |
| **BM128/BN256/BK512，pipeline** | **1.216200** | **一致** |
| BM64/BN256/BK512，pipeline | 1.405880 | 一致 |

因此只修改 down host：K>=512 时使用 BLOCK_K=512，并启用 `multibuffer=True、unit_flag=True、sync_solver=False`。GEMM1 和其他 K 分支不变。

DeepSeek down 的 BM32 只有约 0.5% 波动，BN512/BK256/BK1024 等均回退，不采用。DeepSeek G1 保持 BM16/BN128/BK512：BN256、BN512、BK256、BK1024 和 BM32 都没有稳定收益，部分配置 Cbuf 溢出。

### 31.2 TLE GEMM 候选与限制

针对 DeepSeek 小 expert 的 TensorView DMA 路径做了以下设计和排错：

- 不用无尾行 mask 的 `dsa.copy`，避免小 expert 越界。
- 初版 `make_partition_view(A + group_start)` 被拒绝，因为 TensorView base pointer 不能带偏移。
- 改为完整 A 的 gather-scatter view 和完整 `[E,2I,H]` B partition view，通过索引选择 expert/tile。
- `constexpr SPACE` 不能作为 `tile_load` 的内存空间参数，固定为 UB。
- 三维 expert tile 需要 reshape 后才能进入 `tl.dot`。

最终 `tile_load + tl.dot` 仍在 BiShengIR lowering 中报 `expected mlir::hivm::TCoreTypeAttr`，没有进入设备执行。未保留 TLE GEMM 生产路径，也没有用 padded expert 布局继续增加额外重排成本。本轮正式收益全部来自普通 Triton down 配置。

### 31.3 正确性与正式全量 benchmark

完整功能组合为 **30 passed**，生产路径无 Torch compute fallback 检查为 0 violations，Python 语法和 `git diff --check` 通过。

```bash
PYTHONPATH="src:$PYTHONPATH" ASCEND_RT_VISIBLE_DEVICES=2 \
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json \
  --output .pytest_cache/fused_moe_int8_25_kernel_gemm_targeted.json
# 1 passed in 308.80s，25 Shape 全部 SUCCESS
```

Qwen I=512 正式结果：

| Shape | 本轮 Native | 上轮 Gems | 本轮 Gems | 上轮 SpeedUp | 本轮 SpeedUp | Gems 延迟变化 |
|---|---:|---:|---:|---:|---:|---:|
| M=1036 | 0.894769 | 1.435717 | 1.231019 | 0.615022 | 0.726852 | -14.26% |
| M=4435 | 1.892151 | 2.913679 | 2.508003 | 0.657766 | 0.754445 | -13.92% |
| M=4108 | 1.785797 | 2.681484 | 2.346995 | 0.675558 | 0.760886 | -12.47% |
| M=13422 | 4.114452 | 6.599591 | 5.839849 | 0.625516 | 0.704548 | -11.51% |
| M=16384 | 4.886433 | 7.788995 | 6.839728 | 0.626685 | 0.714419 | -12.19% |

- Qwen I=512 几何平均 SpeedUp：**0.639709 -> 0.731899**。
- Qwen 10 Shape 几何平均 SpeedUp：0.773285 -> **0.823436**，算术平均为 0.829871。
- 全量 25 Shape 几何平均 SpeedUp：0.804093 -> **0.829100**，算术平均：0.814763 -> **0.836199**。

### 31.4 down kernel Profile

对 Qwen I=512 五个 Shape 重新采集双边 Profile，原始数据位于 `.pytest_cache/ascend_int8_gemm_targeted_profile/`。

| Shape | 原 down (ms) | 本轮 down (ms) | down 降幅 | 本轮总时间 (ms) | Profile SpeedUp |
|---|---:|---:|---:|---:|---:|
| M=1036 | 0.565844 | 0.374452 | 33.82% | 1.243096 | 0.726209 |
| M=4435 | 1.078836 | 0.674272 | 37.50% | 2.520196 | 0.762161 |
| M=4108 | 0.941032 | 0.616180 | 34.52% | 2.369436 | 0.758224 |
| M=13422 | 2.156800 | 1.389120 | 35.59% | 5.829044 | 0.713172 |
| M=16384 | 2.591484 | 1.673312 | 35.43% | 6.952552 | 0.718485 |

M=16384 的 down MAC ratio 从约 0.288 提升到 0.379，Native 约为 0.408。down 已明显缩小差距，但尚未完全追平；Qwen I=512 当前剩余主要瓶颈转为 MidQ、Route+Q1 和 down 的较小剩余差距。



## 32. TCoreTypeAttr 编译错误的根因与绕行验证

第 31 节的 DeepSeek TensorView G1 候选报 `expected mlir::hivm::TCoreTypeAttr`。后续源码和最小实验证明，这不是简单的 grouped 调度或 `core_mode` 缺失，而是当前 FlagTree TLE 与 CANN/BiShengIR 工具链的兼容性问题。

### 32.1 关键证据

- `TCoreTypeAttr` 是 HIVM 标记 CUBE/VECTOR 执行域的属性。虽然当前 kernel 同时含 DMA、dot 和 epilogue，但显式加入 `core_mode="cube"/"vector"` 后仍在相同位置失败。
- `TensorViewLowering.cpp` 只支持 GM→UB 的 `tile_load`，而 dot 使用 L1/L0。显式增加 UB→L1 staging 仍失败，因此内存空间不匹配不是唯一原因。
- 不带 dot 的 A gather view 和 B partition view 最小实验都失败；INT8 换成 BF16 也失败，排除 grouped 逻辑和 INT8 dtype 单一因素。
- **FlagTree 官方自带的 `test_gather_sd_sparse_oob` 在当前环境也以同样的 `TCoreTypeAttr` 错误失败。** 这说明不是本仓库 MoE kernel 特有错误，而是 TLE 生成的 MLIR bytecode 与当前 CANN 9.2.1 解析器不兼容。FlagTree 性能测试注释中的历史环境为 CANN 9.0.0；具体版本变更点仍需 FlagTree/CANN 版本 diff 确认。

### 32.2 已尝试但无效的绕行

| 尝试 | 结果 |
|---|---|
| 显式 Cube/Vector scope | 仍在 `tile_load` 处报 `TCoreTypeAttr` |
| UB→L1 staging | 仍然失败 |
| INT8 改 BF16 最小实验 | 仍然失败 |
| `use_bytecode=False` | 绕过原阶段后，改为 `Dialect '' not found for custom op 'to'` |
| block pointer `boundary_check` | 当前安装的 `tl.make_block_ptr` 不接受该参数 |

因此不能通过简单开关或 scope 修复。直接修改 MLIR 属性或编译器 pass 需要重建并验证 FlagTree，不应在生产算子里临时拼接绕过。

### 32.3 可行替代路径

`native_matmul_dsa.py` 的 `dsa.copy → L1 → tl.dot` 已在当前环境通过测试，说明 DSA 本身可用，失败集中在 TensorView `tile_load` lowering。后续可选方向为：

1. 使用与 FlagTree 测试匹配的 FlagTree/CANN 版本，或由工具链维护者修复该 lowering 后再启用 TensorView。
2. 对完整 tile 使用 `dsa.copy` 到 L1；小 expert 尾块需要 padded 布局，或保留 masked `tl.load` 后显式转 L1。前者有重排成本，后者接近当前实现，不保证收益。
3. 继续保留当前普通 Triton 最优实现，不把 `use_bytecode=False`、scope 或未验证 staging 当成修复。

远程提交 `0aa5afb` 保留已验证的 MidQ 和 down GEMM 优化，不受这些 TLE 实验影响。相关最小实验位于 `.pytest_cache/test_tle_view_minimal.py` 和 `.pytest_cache/test_dsa_copy_boundary.py`。

## 33. 下一轮优化方向

以 `ccf181d0` 为分析基线，优先优化 Qwen 的 Route+Q1 和 DeepSeek 的小 expert GEMM1。Qwen I=512 与 285B prefill 的中间量化继续验证片上融合。第 31.3 节是最新正式 benchmark，25 个 Shape 的 SpeedUp 几何平均为 **0.829100**。第 29～30 节的全量 Profile 早于第 31 节的 down GEMM 调优，Qwen I=512 的 down 耗时以第 31.4 节的定向 Profile 为准。SpeedUp 仍按 Native 延迟除以 FlagGems 延迟计算。

| 场景 | 剩余差距 | 下一轮重点 |
|---|---|---|
| Qwen I=128，M=16384 | 总差距 0.226 ms，Route+Q1 慢 0.917 ms（第 29.4 节） | 优先改善 inverse 构造，覆盖 I=128 和 I=512 共用的路由路径 |
| Qwen I=512，M=16384 | 正式结果为 6.840 ms 对 Native 4.886 ms，down 已从 2.591 ms 降到 1.673 ms（第 31 节） | 同时改善 Route+Q1 和 MidQ。达到 0.90x 需节省约 1.41 ms，超过此前约 1.29 ms 的完整 MidQ 耗时 |
| DeepSeek M=256 | GEMM1+MidQ 慢 1.485 ms，其中 FlagGems GEMM1 与 Native 融合 kernel 相差 1.376 ms（第 30.3 节） | 先降低小 expert 的调度成本，再根据访存计数决定是否改权重布局 |
| 285B prefill | 独立 MidQ 约 4.29 ms，W2 差距约 0.36 ms（第 29.4 节） | 优先验证融合量化，降低 W2 布局和流水改造的优先级 |

### 33.1 Qwen Route+Q1

- 先测试 `_moe_align_inverse_chunkscatter_kernel` 的连续写候选。沿用现有 expert 排序及分段 rank 计算，在片上按原始 lane 顺序还原 destination，再连续写入 inverse。一个候选是在 256 项 chunk 内对 `(local_id, sorted_lane)` 排序，再通过 `sorted_lane` gather 已算好的 destination。两个索引各占 8 位，组合键能在 FP32 中精确表示。
- CPU 模拟已覆盖均匀、偏斜、单 expert 和非整除 chunk 共 42 组输入，inverse 与稳定排序参考逐项一致。上卡时分别比较 chunkscatter、Route+Q1 和完整 MoE 的设备时间，判断额外排序与 gather 能否抵消离散写成本。首测 Qwen I=128/I=512 的 M=1036 和 M=16384。
- 第 22.1 节的原子计数方案出现过重复 destination。第 28.2 节的 TensorView 试验作用在 Q1 的激活 scatter，已经在大 M 上回退。本轮候选只调整 inverse 元数据的写入顺序。 [inverse 实现](src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py#L752)

### 33.2 DeepSeek 小 expert GEMM1

- 在现有纯 Triton GEMM 中，先为 `num_m_tiles == 1` 增加专用 tile 映射。该分支可取 `tile_m=0`、`tile_n=组内线性任务号`，省去通用映射的动态除模与 gcd 循环。CPU 检查覆盖了 1～512 个 N tile 的全部任务号。上卡先测 M=1、16、256，固定 GEMM tile 和流水参数以隔离调度收益。
- 对短 decode 单独试验紧凑的活跃 expert 表，表项包含 expert id、起始行和行数。记录构表与 GEMM 的合计耗时。M=256 时活跃 expert 通常接近总数，优先用 GM 读取量、L2 命中和 Cube 流水计数区分调度与权重搬运成本。 [GEMM1 实现](src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py#L267) · [tile 映射](src/flaggems_vllm/runtime/backend/_ascend/ops/grouped_matmul.py#L38)

### 33.3 Qwen I=512 与 285B 的片上量化

- 在 Qwen I=512 上做最小混合 Cube/AIV 原型。Cube 按 N tile 计算 gate/up，AIV 在 UB 内分批收齐同一行块的 SwiGLU 结果，按存储精度舍入后计算全行 amax，并按当前 NaN、Inf 和 halfway 语义生成 INT8 与 scale。验证同步、UB 生命周期和 GEMM1+MidQ 总耗时后，再评估 285B 的行块大小。
- 第 22.2 和第 26 节已覆盖全行大 tile、行块写回 BF16 再读以及 W2 内重复量化。第 32 节已将 TensorView lowering 问题复现到最小用例。先从已通过独立测试的 `dsa.copy → L1 → tl.dot` 起步，并验证 Cube/AIV 间的片上交接。 [当前 MidQ 分发](src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py#L1598) · [FlagTree DSA 文档](https://docs.flagos.io/projects/FlagTree/en/latest/user_guide/use-tle-struct.html)

### 33.4 验证口径

- 对基线和候选固定权重、激活、scale、`topk_ids` 和 `topk_weights`，交替运行 A/B。路由与调度候选同时测试均匀和偏斜路由，并记录活跃 expert 数和每个 expert 的行数分布。
- 路由候选逐项检查 counts、inverse 与原实现一致。量化候选沿用现有 INT8 和 scale 对拍，并覆盖 BF16/FP16、NaN/Inf、halfway 和尾块。性能以完整 MoE 的设备时间判断，包含新增元数据构造与数据搬运。保留候选前复跑第 24.3 节正确性组合和第 31.3 节的 25 Shape benchmark。
- 本节时延来自前述设备记录。inverse 和单 M tile 映射已做 CPU 等价性检查，候选的昇腾端性能待测。



## 34. 第 33 节候选的实测结果

先拉取远程 `80f8041` 并复测基线，再分别验证 inverse 连续写和单 M tile 映射。基线 25 Shape 几何平均为 0.828993，与第 31.3 节的 0.829100 一致；基线正确性为 30 passed。

### 34.1 inverse 连续写

候选在完整 256 项 chunk 内按 `(local_id, sorted_lane)` 还原原始 lane 顺序并连续写 inverse，非整除尾 chunk 保留原 scatter。实际适配中发现：

- Ascend `tl.gather` 不支持 int32，destination 改为 FP32 gather 后转回 int32；启用范围限制为 `numel<2^24`，保证整数值精确。
- `al.sort` 不支持 int32 排序，restore key 使用 FP32；两个 8 位索引组合后的 key 可精确表示。
- 非整除 chunk 的 gather 会产生错误结果，因此只对完整 chunk 使用连续写，尾 chunk 不改动。
- 启用阈值为 `numel>=32768`，小路由不做额外排序。

均匀、偏斜、单 expert 和非整除 chunk 的 counts/inverse 均与原实现逐项一致。性能：

| 场景 | 原 route | 混合连续写 route | 比值 |
|---|---:|---:|---:|
| M=1036/E=256/top-k=8 | 0.333628 ms | 0.329852 ms | 1.011x，基本持平 |
| M=16384/E=256/top-k=8 | 0.802226 ms | 0.360311 ms | **2.226x** |

### 34.2 单 M tile 映射

`num_m_tiles==1` 时使用 `tile_m=0、tile_n=组内线性任务号`，其他情况保持原 panel/gcd 映射。最终使用 if/else 后统一返回；早返回版本在 `num_m_tiles>1` 编译路径上失败，已修正。

| Shape | 原 G1 | 简化映射 G1 | 变化 | 输出 |
|---|---:|---:|---:|---|
| DeepSeek M=1 | 0.281272 ms | 0.288908 ms | +2.7%，小 Shape 波动 | 完全一致 |
| DeepSeek M=16 | 2.510944 ms | 2.469396 ms | -1.7% | 完全一致 |
| DeepSeek M=256 | 6.353668 ms | 6.271752 ms | -1.3% | 完全一致 |

该优化只减少调度计算，不改变权重布局。DeepSeek 家族跨轮几何平均为 0.842358 -> 0.840955，不能据此宣称家族级收益；保留它的依据是单 kernel 小幅收益、语义一致和其他家族没有明显回退。

### 34.3 整合正确性与全量性能

完整组合增加大路由和尾 chunk 覆盖，结果为 **32 passed**；两个生产文件的无 Torch compute fallback 检查均为 0 violations，Python 语法和 `git diff --check` 通过。

```bash
PYTHONPATH="src:$PYTHONPATH" ASCEND_RT_VISIBLE_DEVICES=2 \
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json \
  --output .pytest_cache/fused_moe_int8_25_kernel_section33_candidates.json
# 1 passed in 372.71s，25 Shape 全部 SUCCESS
```

| 指标 | 远程基线复测 | 整合候选后 |
|---|---:|---:|
| 全量 25 Shape 几何平均 | 0.828993 | **0.845169** |
| 全量 25 Shape 算术平均 | 0.836749 | **0.853821** |
| Qwen 10 Shape 几何平均 | 0.830374 | **0.876731** |
| Qwen I=128 几何平均 | 0.941399 | **1.005170** |
| Qwen I=512 几何平均 | 0.732443 | **0.764703** |
| DeepSeek 几何平均 | 0.842358 | 0.840955 |
| Mixtral 几何平均 | 0.771604 | 0.772990 |
| 285B 几何平均 | 1.007270 | 0.976200 |

Qwen I=128 的 M=4435/4108/13422/16384 正式 SpeedUp 分别为 **1.050177、1.040139、1.022965、1.054466**，均已超过 Native。Qwen I=512 对应大 Shape 也提升到约 0.76～0.80。DeepSeek 和 285B 的跨轮 Native/路由波动不应归因于这两个候选。

### 34.4 未采用方向与当前状态

第 33.3 节片上量化没有与本轮候选混合。它需要新的 Cube/AIV 同步、UB 生命周期和 epilogue 设计；第 26 节行块融合已回退，第 32 节 TensorView 路径存在工具链问题，因此本轮不宣称其实现或收益。`dsa.copy → L1 → tl.dot` 的最小示例已验证可用，可作为后续独立原型起点。

本轮保留了 inverse 连续写和单 M tile 映射两处生产修改及新增的大路由测试，当前结果尚未提交或推送。



## 35. 活跃 expert 紧凑表与并行 chunkmeta 实验

第 34 节整合后，继续评估小 expert GEMM 和大路由元数据两条路径。两者都没有形成可保留的收益，生产实现保持第 34 节版本。

### 35.1 活跃 expert 紧凑表

小 Shape 中大量 group 行数为 0。候选把非空 group 压成紧凑表，表长取 `next_power_of_2(numel)`，G1/G2 共用该表，避免 CPU 同步和按实际活跃数重新编译。性能包含构表、G1、MidQ 和 G2 的完整设备时间。

| Shape | 当前实现 (ms) | 紧凑表 (ms) | 比值 | 输出 |
|---|---:|---:|---:|---|
| DeepSeek M=1 | 0.587880 | 0.690776 | 0.851x | 完全一致 |
| DeepSeek M=4 | 1.259868 | 1.258088 | 1.001x | 完全一致 |
| DeepSeek M=16 | 3.612284 | 3.653784 | 0.989x | 完全一致 |

M=1 的额外构表和 indirect expert id 开销明显，M=4 没有净收益，M=16 也略回退，因此不采用。M=256 时活跃 expert 接近总数，更没有压缩价值。

### 35.2 按 expert 并行 chunkmeta

原单核 meta 同时计算 counts、row_start 和 chunk_offs。候选拆成 counts 并行、单 program cumsum、chunk_offs 并行三个 kernel，并复用第 34 节的 inverse 连续写。counts/inverse 均正确，但增加 launch 和按 expert 的长循环后总 route 明显回退：

| Shape | 当前 route (ms) | 并行 meta (ms) | 比值 |
|---|---:|---:|---:|
| M=1036 | 0.335684 | 0.466038 | 0.720x |
| M=16384 | 0.357475 | 1.099163 | 0.325x |

并行拆分没有改善全局内存访问，反而增加两次 launch 和重复的 strided 标量访问，因此不采用。大 Route+Q1 的后续重点应是 Q1 激活 scatter 本身，而不是继续拆分这段小型元数据计算。

### 35.3 当前保留结果

第 34 节结果不变：32 passed，25 Shape 全部 SUCCESS，全量几何平均 SpeedUp 为 0.845169，Qwen I=128 四个大 Shape 均超过 Native。两个实验仅记录在 `.pytest_cache/bench_compact_active_experts.py` 和 `.pytest_cache/bench_parallel_chunkmeta.py`，没有生产代码变更。



## 36. 第 34 节优化后的当前全量 Profile

第 34 节加入 inverse 连续写和单 M tile 映射后，重新采集当前工作区完整 25 Shape、Native/FlagGems 共 50 份 Profile。采集口径与第 29 节一致，原始数据位于 `.pytest_cache/ascend_int8_distribution/`，此前全量数据备份在 `.pytest_cache/ascend_int8_distribution_pre_section34/`。

### 36.1 当前总体性能

| 指标 | 第 29 节 | 当前 |
|---|---:|---:|
| Native 总设备时间 | 82.576620 ms | 82.160428 ms |
| FlagGems 总设备时间 | 102.169112 ms | **96.838744 ms** |
| FlagGems-Native 总差距 | 19.592492 ms | **14.678316 ms** |
| Profile SpeedUp 几何平均 | 0.806769 | **0.853895** |
| Profile SpeedUp 算术平均 | 0.819002 | **0.862937** |

当前正式 benchmark 的几何平均为 0.845169，和本轮 Profile 的 0.853895 接近。当前总差距相比第 29 节继续缩小约 25.1%。

### 36.2 当前阶段差异

| 阶段 | Native Total | Gems Total | Gems-Native | 总差距贡献 |
|---|---:|---:|---:|---:|
| Route+Q1 | 4.745184 | 8.296160 | +3.550976 | 24.19% |
| GEMM1 | 48.015780 | 48.914056 | +0.898276 | 6.12% |
| MidQ | 0.146336 | 8.247348 | +8.101012 | 55.19% |
| GEMM2 | 24.202248 | 27.510812 | +3.308564 | 22.54% |
| Unpermute | 4.071560 | 3.870368 | -0.201192 | -1.37% |
| Other | 0.979320 | 0 | -0.979320 | -6.67% |
| Total | 82.160428 | 96.838744 | +14.678316 | 100% |

考虑 Native 的 GEMM1 已包含中间量化，公平的合并口径为：Native GEMM1+MidQ 48.162116 ms，FlagGems 57.161404 ms，差距 8.999288 ms，占总差距 61.31%。其中独立 MidQ 仍是最大单项差距；Route+Q1 和 GEMM2 已比第 29 节明显下降。

### 36.3 当前家族差异

| Family | Native Total | Gems Total | 家族 SpeedUp | Gems 阶段分布 |
|---|---:|---:|---:|---|
| Mixtral | 7.045096 | 9.173876 | 0.767952 | GEMM1 55.3%、GEMM2 33.3%、MidQ 6.5% |
| DeepSeek | 25.864476 | 32.067272 | 0.806569 | GEMM1 66.4%、GEMM2 30.8% |
| Qwen I=128 | 11.404604 | 11.068072 | **1.030406** | Route+Q1 28.1%、GEMM1 32.2%、GEMM2 25.4% |
| Qwen I=512 | 13.639384 | 17.829796 | 0.764977 | GEMM2 26.5%、Route+Q1 18.1%、MidQ 17.5% |
| 285B | 24.206868 | 26.699728 | 0.906634 | GEMM1 51.5%、GEMM2 26.4%、MidQ 16.1% |

Qwen I=128 家族总量已快于 Native。四个大 Shape 的 Profile SpeedUp 分别为 M=4435 1.062966、M=4108 1.025668、M=13422 1.020822、M=16384 1.050664。285B decode 为 1.134020，DeepSeek M=1 为 1.009356。

### 36.4 代表 Shape 当前数据

| Shape | Native | FlagGems | SpeedUp | 当前主要差距 |
|---|---:|---:|---:|---|
| Qwen I=128 M=16384 | 4.309416 | 4.101612 | **1.050664** | Route+Q1 +0.470020；G1/G2/Unpermute 均更快 |
| Qwen I=512 M=16384 | 4.880872 | 6.464348 | 0.755045 | MidQ +1.287884、Route +0.528568、GEMM2 +0.261116；G1 快 0.377328 |
| DeepSeek M=256 | 7.584220 | 9.727292 | 0.779685 | GEMM1 +1.418984、GEMM2 +0.508988 |
| Mixtral M=512 | 1.750952 | 2.106148 | 0.831353 | MidQ +0.205396、GEMM2 +0.096916、Route +0.082952；G1 略快 |
| 285B prefill | 23.803252 | 26.343812 | 0.903561 | MidQ +4.288444、Route +0.536448、GEMM2 +0.316688；G1 快 2.516204 |
| 285B decode | 0.403616 | 0.355916 | **1.134020** | 已反超 |

Qwen I=512 M=16384 的 down MAC ratio 当前为 0.387，Native 为 0.403，已明显接近。当前优先级是 MidQ、Route+Q1、DeepSeek grouped GEMM；不应再把 Qwen down GEMM 视为主要瓶颈。50 份 Profile 的阶段和均与总设备时间一致。

## 37. 下一轮实验计划（基于 `76095578`，待上卡）

先测独立 MidQ 最后的 INT8 转换，再分别验证宽行 Q1 和 DeepSeek 的权重布局。Qwen I=512 的片上融合单独做原型。这一轮只新增[实验脚本](tools/bench_ascend_moe_midq.py)，生产算子保持第 34 节版本。下文的性能数字来自第 34、36 节或据此推算，候选尚无 NPU 实测结果。

### 37.1 目标与优先级

第 36 节的 25 个 Shape 合计慢 14.678316 ms。Native 把中间量化合入了部分 GEMM1，因此应合并比较 GEMM1+MidQ，两者合计差距为 8.999288 ms（61.31%）。按模型拆分，DeepSeek 占总差距的 42.26%，Qwen I=512 占 28.55%。前者主要慢在两次 GEMM，后者的独立 MidQ 和 Route+Q1 更值得优先测。

以第 36.4 节的 Profile 为基线，假设 Native 时间不变，达到 0.9× 至少需节省 `max(0, FlagGems - Native / 0.9)`。下表仅用于估算优化空间，正式验收仍使用 25 个 Shape 的 kernel benchmark。

| 代表 Shape | Native (ms) | FlagGems (ms) | 至少需节省 (ms) | 优先验证 |
|---|---:|---:|---:|---|
| Qwen I=512，M=16384 | 4.880872 | 6.464348 | 1.041157 | MidQ 转换，再看 Q1 和片上融合 |
| DeepSeek M=256 | 7.584220 | 9.727292 | 1.300381 | GEMM1 权重分块读取 |
| Mixtral M=512 | 1.750952 | 2.106148 | 0.160646 | 带统计表的 MidQ、宽行 Q1 |
| 285B prefill | 23.803252 | 26.343812 | 0 | 已达 0.9×，验证 MidQ 能否继续缩短 |

Qwen I=512 的 MidQ 耗时为 1.287884 ms。即使把它减半，其他阶段不变时 SpeedUp 也只有约 0.839×，仍需再省约 0.397 ms。Qwen I=128 的四个大 Shape 和 285B decode 已快于 Native，应作为回归检查项。

### 37.2 P0：单独验证 MidQ 最后的 INT8 转换

[当前舍入函数](src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py#L47)先将 NaN 置零、截断到 `[-128, 127]`，再用 FP32 加减 12582912 做最近偶数舍入（RNE），最后调用 `.to(tl.int8)`。此时每个值已经是 INT8 范围内的整数。假设通用转换仍产生额外的溢出处理指令，可以只替换末尾的转换来验证。

| 候选 | 实现与依据 | 需关注 |
|---|---|---|
| `saturate` | 参考 [attention.py](src/flaggems_vllm/runtime/backend/_ascend/ops/attention.py#L2254)，用 `al.cast(rounded, tl.int8, overflow_mode="saturate")` | 当前 FlagTree 版本能否编译，生成的向量指令是否减少 |
| `direct` | 参考 [GDN 的纯 Triton 转换](src/flaggems_vllm/runtime/backend/_ascend/ops/gdn_w8a16_int8.py#L209)，将已舍入整数转为 FP16，再用 `create_fp_to_si` 直接转 INT8 | FP16 可精确表示这 256 个整数。需核对编译器内部接口兼容性、临时缓冲区和实际转换指令 |

两组候选都保留 `tl.div_rn`、FP32 舍入、scale、epsilon、异常值处理、tile 和流水参数。FP16 转换必须放在 RNE 之后，提前转换会改变半整数附近的结果。第 27 节已验证倒数乘法和 Newton 修正会改变部分 INT8 输出。

脚本只替换 MidQ 的四个调用点，覆盖 I=512 的 16 行常驻、I=2048 的单行常驻、无统计表的宽行和 I≥4096 的统计表路径。Q1 继续使用原函数。当前四个大 Shape 中，Mixtral 和 285B 走统计表路径。脚本还用 17 行、I=4096 和 14336 的输入检查无统计表分支。

### 37.3 MidQ A/B 实验与复现

在项目根目录运行 [tools/bench_ascend_moe_midq.py](tools/bench_ascend_moe_midq.py)。脚本从当前工作区的 [fused_moe_int8.py](src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py) 生成候选，在临时目录加载，不修改生产文件。复现第 37 节的转换候选需将当前脚本与 `76095578` 的算子实现配套使用。复现第 39 节请使用下文的 `--baseline` 命令。

```bash
script=tools/bench_ascend_moe_midq.py

# CPU 数值检查、候选 Python 语法与补丁适用性检查
for variant in saturate direct; do
    python "$script" --variant "$variant"
    python "$script" --variant "$variant" --patch | git apply --check
done

# Ascend 环境，先测 Qwen I=512 的单独 MidQ
python "$script" --variant saturate --npu --case qwen
python "$script" --variant direct --npu --case qwen

# 扩展到四个代表 Shape，同时测完整 fused_experts_int8 路径
for variant in saturate direct; do
    python "$script" --variant "$variant" --npu --case all --moe --repeat 20
done
```

- **本机已验证**：NumPy 检查了全部 FP16、BF16 位型，FP32 半整数及两侧相邻值，以及全部 INT8 整数，共 132,093 个输入。FP32 舍入结果与 `rint` 一致，舍入后经 FP16 转 INT8 零差异。两个候选均通过 Python 语法和 `git apply --check`。本机没有可见 NPU，尚未验证 Ascend 编译、设备数值或时延。
- **设备对拍**：`--case` 可选 `qwen`、`285b`、`mixtral`、`deepseek` 或 `all`。每组先检查 BF16、FP16 的 17 行尾块、零行、NaN、Inf、负零和半整数，再检查大 Shape 的 BF16 输入。INT8 和 scale 使用零容差比较，允许相同位置的 NaN。`--moe` 复用正式 benchmark 的输入生成函数，另检查完整输出，需要足够显存容纳专家权重。
- **初筛计时**：每个 Shape 固定随机种子 2026，原实现和候选共用输入。当前脚本按 A/B、B/A 交替 4 轮，每轮各预热 3 次，默认各计时 20 次。报告 NPU Event 每轮平均耗时的中位数及 `old/new`。独立 MidQ 计时不含统计表构造，完整路径包含 GEMM1 生成统计表的成本。
- **正式验收**：Event 比值仅反映候选相对原实现的变化。若收益稳定，用 `--variant <名称> --patch` 导出该候选供审阅。在集成候选的工作区复跑第 24.3 节正确性组合（第 34 节基线为 32 passed）和第 34.3 节完整 benchmark，另存结果文件。记录逐 Shape 的 Native/FlagGems 时延、几何平均值及回退项。仅当输出一致、完整路径有稳定收益且关键 Shape 无明显回退时保留。

### 37.4 P1：宽行 Q1 的舍入链

[单行 scatter](src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py#L958)在 H=4096 和 7168 仍调用通用 `_round_to_int8_even`。先只换成已有的 `_round_to_int8_even_magic`，保留两遍读取、尾块处理和 scatter 顺序。用 Mixtral、285B prefill 和 DeepSeek 检查 Q1、Route+Q1 及完整 MoE 的时间。若 P0 的转换另有收益，再单独叠加验证。

Qwen H=2048 已走 persistent + magic RNE，不会直接受益于这项修改。第 28 节的 TensorView scatter 和第 35 节的并行 chunkmeta 均未取得稳定收益。对 Qwen 先分开采集激活写入、scale 写入和 inverse 构造的耗时，再决定是否改变 scatter 布局。

### 37.5 P1：DeepSeek 小 expert 的权重分块

DeepSeek M=256、E=256、top-k=8，平均每个 expert 仅 8 行。[GEMM1](src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py#L267) 使用 BM16、BN128、BK512，gate 和 up 沿 K 连续，但一个 128×512 权重块的相邻行相距 7168 字节。第 15.3 节普通转置、31.1 节调 tile 和第 35.1 节紧凑表均未带来稳定收益。

CPU 模拟使用 NumPy `default_rng(20261214)`，按 M=1、4、16、64、128、256 顺序各生成 200 组均匀随机路由，每个 token 从 256 个 expert 中无放回选 8 个。每组按 `sum(ceil(count[e] / 16)) × 2 × 2048 × 7168` 字节估算 W1 读取量。该估计按每个 M tile 读取一份 expert 权重计算，未计缓存复用，实际 GM 流量需用硬件计数确认。

| M | 平均活跃 expert 数 | W1 估算读取量 (GiB) |
|---:|---:|---:|
| 16 | 102.30 | 2.80 |
| 64 | 222.17 | 6.07 |
| 128 | 251.50 | 6.88 |
| 256 | 255.95 | 7.02 |

候选将 W1 从 `[E, 2I, H]` 预排为 `[E, I/128, H/512, 2, 128, 512]`。维度 2 依次放 gate、up，块内保持原有的 N、K 顺序。目标是让一次 K 迭代的两块权重相邻，每块连续 64 KiB。布局改变不减少权重元素数，需实测搬运是否更高效。

- CPU 已检查 DeepSeek 和 Mixtral 单个 expert 全部权重位置的索引往返。上卡先测 DeepSeek M=16、64、256，对比均匀及偏斜路由下的 G1 时间、GM 读取量、L2 命中率、MTE2 和 MAC 占比。
- 首轮固定 BM/BN/BK、K 循环顺序和 scale 布局，检查 gate/up 累加值、SwiGLU、量化输出和完整结果。若收益成立，再评估加载期预排接口、额外显存及预处理摊销。禁止按裸指针永久缓存。非整除形状保留原路径。

### 37.6 P2：Qwen I=512 的 Cube/Vector 片上融合

M=16384、top-k=8 时，BF16 中间张量为 `131072 × 512 × 2 B = 128 MiB`。若能片上完成量化，理论上可省掉 128 MiB 写出和 128 MiB 回读。实际 GM 流量及耗时还取决于缓存和同步。

保留 GEMM1 的 BN128，Cube 依次产生四组 gate/up tile。Vector 按小行块在 UB 中汇集经过存储精度舍入的 SwiGLU 结果，收齐 512 列后完成全行 amax、NaN 传播和 INT8 量化。先验证单个行块的交接、同步与 UB 生命周期，再扩展到多 expert，并检查 Cube 等待时间和 GEMM1+MidQ 合计时延。

第 22、26 节已记录全行大 tile 溢出、down 内重复量化和 BF16 写回再读的回退。第 32 节的 TensorView lowering 仍是风险。原型可从已验证的 `dsa.copy → L1 → tl.dot` 起步，先确认 Cube 到 Vector 的交接可编译且数据正确，再考虑 285B 的宽行。



## 38. 第 37 节 P0/P1 候选的上卡结果

基于远程 `ddd0534` 实测第 37 节候选。远程当时只更新了文档，没有包含链接中的实验脚本；本轮补齐 `tools/bench_ascend_moe_midq.py`，候选在临时目录加载，不通过修改生产文件来做初始 A/B。

### 38.1 P0：MidQ 最后的 INT8 转换

- `saturate`：当前 FlagTree/CANN 上出现 `attempting to parse a byte at the end of the bytecode`，无法编译，不采用。
- `direct`：RNE 后先转 FP16，再用 `create_fp_to_si` 直接转 INT8。BF16/FP16、尾块、零行、NaN/Inf 和负零均与原实现零差异。原脚本的半整数覆盖不足，第 39 节已补测。

独立 MidQ 和完整 MoE 的 A/B 结果：

| 场景 | 独立旧值 (ms) | 独立 direct (ms) | 独立比值 | 完整 MoE 比值 |
|---|---:|---:|---:|---:|
| Qwen I=512 | 1.280784 | 1.065367 | **1.202x** | **1.038x** |
| 285B prefill | 4.291418 | 3.727013 | **1.151x** | **1.023x** |
| Mixtral M=512 | 0.255463 | 0.225153 | **1.135x** | **1.014x** |
| DeepSeek M=256 | 0.127059 | 0.128490 | 0.989x | 1.005x |

最终保留 K=512、K>=4096 stats 和非 resident 宽行的 direct 转换；K=2048 保留原转换，避免无收益的独立回退。Q1 persistent 不使用该 direct helper。

### 38.2 P1：宽行 Q1 magic RNE

只把单行 Q1 scatter 的通用 RNE 改为已有 magic RNE，保留两遍读取、尾块和 scatter 顺序：

| 场景 | Q1 旧值 (ms) | Q1 magic (ms) | Q1 比值 | 完整 MoE 比值 |
|---|---:|---:|---:|---:|
| Mixtral M=512 | 0.129576 | 0.130320 | 0.994x | 1.003x |
| 285B prefill | 0.842651 | 0.711187 | **1.185x** | 1.005x |
| DeepSeek M=256 | 0.128271 | 0.128484 | 0.998x | 0.999x |

仅在 `H=4096 且 num_tokens>=4096` 时启用，其他宽行和小 Shape 保持原实现。该修改与 MidQ direct 是独立路径，最终一起做正式回归。

### 38.3 P1：DeepSeek 权重预排

候选将 W1 预排为 `[E,I/128,H/512,2,128,512]`，使一次 K 迭代的 gate/up 块相邻。未获得可用性能数据：

1. 直接 `tl.load` 路径需要 3176448 bits UB，超过 1572864 bits，无法编译。
2. 改用 `dsa.copy → L1 → tl.dot` 后，链接时缺少 `_mlir_ciface_copy_ubuf_to_cbuf_1d_int8_t`，无法生成设备 binary。

因此不采用该布局，也不新增权重预处理、额外显存或 padded expert。DeepSeek 小 expert 的后续优化需要另找不依赖该 copy lowering 的路径。

### 38.4 正式正确性与全量性能

整合 direct 和大 M Q1 magic 后，第 34 节正确性组合为 **32 passed**；生产路径无 Torch compute fallback，Python 语法、候选补丁和 `git diff --check` 均通过。

```bash
PYTHONPATH="src:$PYTHONPATH" ASCEND_RT_VISIBLE_DEVICES=2 \
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json \
  --output .pytest_cache/fused_moe_int8_25_kernel_section37.json
# 1 passed in 390.73s，25 Shape 全部 SUCCESS
```

| 指标 | 第 34 节正式结果 | 本轮 |
|---|---:|---:|
| 全量 25 Shape 几何平均 | 0.845169 | **0.854223** |
| 全量 25 Shape 算术平均 | 0.853821 | **0.862044** |
| Qwen 10 Shape 几何平均 | 0.876731 | **0.885650** |
| Qwen I=512 几何平均 | 0.764703 | **0.786407** |
| Mixtral 几何平均 | 0.772990 | **0.789327** |
| DeepSeek 几何平均 | 0.840955 | 0.835576 |
| 285B 几何平均 | 0.976200 | **1.004562** |

Qwen I=512 M=16384 的正式 SpeedUp 为 **0.788077**，285B prefill 为 **0.921992**。DeepSeek 的约 0.6% 跨轮变化不是本轮优化的目标，也不据此声称收益。

第 37.6 节片上融合没有与本轮混合，仍需独立 Cube/AIV 原型。MidQ direct、Q1 大 M magic 和复现脚本已随 `43ae974` 提交。

## 39. 动态量化的取值范围与 Q1、MidQ 优化

### 39.1 复核第 38 节

基线为 `43ae974`。在 910B4-1 容器内读取第 38 节原始 JSON，按 25 个 Shape 等权重重算，SpeedUp 几何平均为 0.854223，Qwen I=512 为 0.786407，DeepSeek 为 0.835576，与原文一致。第 38 节的转换和宽行 Q1 已提交。复现时需要区分以下几件事。

- 第 37 节是计划，早期脚本未随 `ddd0534` 提交。第 38 节补入的脚本原先用 `np.rint` 和自身比较，并用随机样本代替 16 位全位型检查。现在显式计算 FP32 magic RNE，与 NumPy 最近偶数舍入比较，覆盖 132,093 个转换输入，并另外检查两种格式的全部行最大值。
- 原脚本特殊值行同时放入了 −128 和 127，导致 amax=128，scale 不等于 1，大多数半整数在除法后已偏离舍入边界。现在固定该行 amax=127，以步长 1 覆盖 −126.5 至 126.5。第 38 节的旧实测时延保留，半整数对拍以本节为准。
- `--variant direct` 会改写四处 MidQ 调用，在已合入 direct 的工作区不能还原第 38 节的旧基线。新增 `--baseline` 直接加载指定的历史实现。生成候选补丁时复用已有转换函数，避免重复定义，`--patch` 只输出 diff。

### 39.2 保留的改动及适用范围

[动态量化](src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py#L63)每行先对实际参与量化的存储精度值求绝对值最大值，再计算 FP32 scale。对正常非零行有

```text
a = max(max(abs(x)), eps)
scale = a * float32(1/127)
q = RNE(div_rn(x, scale))
```

有限商的绝对值最多只会在 127 附近产生 FP32 舍入误差，距会舍入为 128 的 127.5 仍有足够余量。保留 NaN 归零、`tl.div_rn`、FP32 RNE 和舍入后的 FP16 直接转 INT8，删除 direct 路径中逐元素的两次截断。这个结论要求 scale 来自同一行、同一存储精度的值。使用外部给定 scale 或不匹配的统计表时不能套用。Inf/Inf、NaN 行等产生的 NaN 商仍映射到零。

- MidQ 沿用第 38 节的 direct 分发范围，包括 I=512、宽行非驻留路径和 I≥4096 带统计表的路径。
- Q1 的 persistent 路径和 H=4096 且 token 数≥4096 的单行路径改用相同的 direct 转换。其余宽行保留原实现。
- 保留 I=2048 驻留量化、I≤256 融合 GEMM1、路由、GEMM 配置、workspace 和原有精度规则。本轮仅涉及 Ascend，不新增 NVIDIA autotune 项或外部计算库。

### 39.3 同输入 A/B

在 2 号卡上，同一 Shape 的旧版和新版共用输入，完整路径每次生成输入前固定种子 2026，按 A/B、B/A 交替 4 轮，报告每轮平均耗时的中位数。独立阶段每轮 16 次，完整 INT8 路径每轮 12 次。下表比值为旧版耗时除以新版耗时，衡量两版 FlagGems 的差异。第 39.6 节另列相对 Native 的正式 SpeedUp。

| 阶段 | Shape | 旧版 (ms) | 新版 (ms) | 旧版/新版 |
|---|---|---:|---:|---:|
| MidQ | Qwen 131072×512 | 1.065442 | 0.716929 | 1.486× |
| MidQ | 285B 65536×4096 | 3.727946 | 2.310166 | 1.614× |
| MidQ | Mixtral 1024×14336 | 0.226641 | 0.161738 | 1.401× |
| Q1 | Qwen M=16384，H=2048 | 0.859224 | 0.610154 | 1.408× |
| Q1 | 285B M=8192，H=4096 | 0.716825 | 0.494471 | 1.450× |
| 完整 MoE | Qwen I=512，M=16384 | 6.177148 | 5.574105 | 1.108× |
| 完整 MoE | Qwen I=512，M=4435 | 2.370042 | 2.206256 | 1.074× |
| 完整 MoE | Qwen I=512，M=1036 | 1.270123 | 1.271114 | 0.999× |
| 完整 MoE | Qwen I=128，M=16384 | 4.132336 | 3.889718 | 1.062× |
| 完整 MoE | 285B prefill | 25.694901 | 24.106683 | 1.066× |
| 完整 MoE | Mixtral M=512 | 2.089101 | 2.004184 | 1.042× |

Q1 分步验证也支持该选择。H=2048、M=16384 仅换 direct 且保留截断时为 0.744789 ms，H=4096、M=8192 为 0.601479 ms。去除冗余截断后两者继续下降。M=1036 的完整路径持平，不能把大 M 收益外推到小 M。

3 号卡使用第 39.5 节的脚本独立复测，完整 MoE 的旧版/新版耗时比为 Qwen I=512 1.112×、285B prefill 1.065×、Mixtral M=512 1.044×、DeepSeek M=256 1.002×。四组输出均逐元素一致。DeepSeek 的 H=7168 和 I=2048 未命中改动路径，按对照组处理。

### 39.4 未保留的实验

- **I=512 单次整数最大值归约**。取 FP32 绝对值位型的整数最大值，利用 NaN 编码大于 Inf 合并 NaN 检测和 amax。数值通过，独立耗时 1.086001 ms，慢于原来的 1.065442 ms。
- **扩大转换范围**。I=2048 驻留量化独立耗时 0.139402 → 0.136720 ms，I=128 融合 GEMM1 在 M=16384 时为 1.289345 → 1.286950 ms，M=1036 略慢，未扩大分发。H=4096 改用 persistent 的耗时为 0.749154 ms，保留单行路径。
- **Mixtral 放大两个 GEMM 的 BLOCK_M**。路由后部分 expert 的行数恰好越过分块边界，放大一档可减少重复读取。M=64 的三组随机路由从 1.493～1.542 ms 降至 1.337～1.339 ms，完全均分时却从 1.312 ms 增至 1.339 ms。M=256 的均分路由从 1.623 ms 增至 1.720 ms。仅凭平均行数无法区分这些分布，未修改生产分块。

### 39.5 正确性与复现

在 910B 上按 BF16、FP16 分别构造 65,536 种位型，检查 I=512 的逐行最大值，以及 I=512、2048、4096、14336 的分组输入、尾块、正负极值、NaN、Inf、零行及半整数。宽行同时覆盖有无统计表。新旧 INT8 和 scale 均按零容差比较，允许同位置 NaN。表中的完整 MoE 输出也通过零容差对拍。

[测试文件](tests/test_fused_experts_impl.py)新增 H=4096、M=4096 的 Q1 分发边界以及 BF16/FP16 极值测试。第一次运行 34 passed、1 failed。零行的 FP16 参考值把 1e-10 舍入为零，而旧版和新版的设备 scale 均为 7.8740156e-13，INT8 均为零。新测试改用 FP32 计算该下限，沿用已有 scale 容差，未调整算子 epsilon。修正后在 2 号卡重测两个极值用例通过，3 号卡完整组合 **35 passed**。

以下命令在项目根目录执行。脚本在进程内加载历史 Python 模块，基线文件取自本仓库的可信提交。独立 MidQ 不含统计表构造，`--moe` 另测含路由、GEMM 和最终归约的完整路径。

```bash
export PYTHONPATH="src:.:$PYTHONPATH"
export ASCEND_RT_VISIBLE_DEVICES=2
op=src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py
mkdir -p .pytest_cache
trial=$(mktemp -d .pytest_cache/moe39.XXXXXX)
git show "43ae974:$op" > "$trial/before.py"
python tools/bench_ascend_moe_midq.py --baseline "$trial/before.py" \
    --npu --case all --moe --repeat 12

t=tests/test_fused_experts_impl.py
pytest -q "$t"::test_fused_moe_int8_ascend_quant_extrema \
    "$t"::test_fused_moe_int8_ascend_dynamic_quant_scatter \
    "$t"::test_fused_moe_int8_ascend_quant_tile_stats \
    "$t"::test_fused_moe_int8_ascend_unsort_weighted_sum \
    "$t"::test_fused_moe_int8 \
    "$t"::test_fused_moe_int8_ascend_production_baseline
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
    --mode kernel --record json --output "$trial/kernel39.json"
```

### 39.6 正式 25 Shape 结果与剩余差距

2 号卡 kernel benchmark 通过（345.39 s），25 个 Shape 均为 SUCCESS。原始记录位于容器内 `.pytest_cache/moe39.BRTFV0/`，包括 `kernel39.json`、`kernel39.log`、`trial.log`、`replay.log`、`regression.log` 和 `counters.log`。当前与第 38 节各有 50 次 profiler 退出时的 RECORD 警告。本轮没有回退到旧计时器。抽查第 16～50 份采集，每个 kernel 均出现 30 次，逐份累加再除以 30 与 JSON 对应耗时一致（误差小于 0.000001 ms）。前 15 份未独立核对调用次数。

| 范围 | 第 38 节几何平均 | 本轮几何平均 | 达到 0.9× 的 Shape |
|---|---:|---:|---:|
| 全量 | 0.854223 | **0.880472** | 9/25 |
| Qwen I=128 | 0.997417 | **1.045918** | 4/5 |
| Qwen I=512 | 0.786407 | **0.848849** | 0/5 |
| 285B | 1.004562 | **1.050787** | 2/2 |
| Mixtral | 0.789327 | 0.794888 | 2/7 |
| DeepSeek | 0.835576 | 0.835306 | 1/6 |

全量算术平均为 0.890123。Qwen 两组共 10 个 Shape 的几何平均为 0.942246。不同轮次会重新生成路由，分析代码收益时优先采用第 39.3 节的同输入 A/B。

| 代表 Shape | Native (ms) | FlagGems (ms) | SpeedUp |
|---|---:|---:|---:|
| Qwen I=128，M=16384 | 4.396985 | 3.930444 | 1.118699 |
| Qwen I=512，M=1036 | 0.889315 | 1.186668 | 0.749422 |
| Qwen I=512，M=16384 | 4.868797 | 5.519335 | 0.882135 |
| 285B prefill | 23.880739 | 24.228027 | 0.985666 |
| 285B decode | 0.381107 | 0.340211 | 1.120210 |
| DeepSeek M=256 | 7.548456 | 9.606077 | 0.785800 |
| Mixtral M=256 | 1.086513 | 1.652065 | 0.657669 |
| Mixtral M=512 | 1.856281 | 2.020859 | 0.918560 |

Mixtral M=4 的正式比值从 0.896349 降至 0.806627，两版 FlagGems 时间分别为 0.914111 和 0.764639 ms，Native 同期从 0.819363 变为 0.616779 ms。另固定权重和路由，按 A/B、B/A 交替测 6 轮，每轮 24 次。M=4 的 Event 耗时 1.107723 → 1.116067 ms（+0.75%），M=16/64/128/256/512 分别下降约 0.4%/1.1%/1.9%/3.1%/4.3%。未复现跨轮比值的大幅回退，小 M 仍需留意主机开销。

后续按分支处理。Qwen I=512、M=16384 达到 0.9× 还需缩短 0.109561 ms。其 GEMM1+MidQ、Route+Q1、GEMM2 分别比 Native 多 0.317837、0.227744、0.225703 ms。M=1036 的 GEMM2 差距为 0.170018 ms，大于独立 MidQ 的 0.055588 ms，优先检查小 M 的 down 调度。DeepSeek M=256 的 GEMM1 和 GEMM2 分别慢 1.287040 和 0.539199 ms，继续优化量化对它帮助有限。

## 40. 以 25 个 Shape 的算术平均 0.95× 为目标

### 40.1 验收方式

沿用第 39 节的 910B4-1、BF16 输入、原始 25 个 Shape、vllm-ascend 生产基线以及 `--mode kernel`。每个 Shape 先算 `latency_base / latency`，再把 25 个比值等权相加除以 25。使用未舍入结果判断是否达到 0.95×。几何平均、总耗时比、单个 Shape 的达标数均不参与判断。第 39 节 JSON 按此口径复算为 **0.890122848×**。

### 40.2 实现和取舍

- **GEMM1 + SiLU + 量化**。中间维为 128、K 至少 1024 且为 512 的倍数、路由行数超过专家数的 32 倍时，分块从 `32×128×256` 改为 `128×128×512` 并打开流水。沿用原有的存储精度回写、amax、NaN 传播和 FP32 除法。对同一行的有界商复用第 39 节的直接转换，先完成 FP32 最近偶数舍入，再经 FP16 转到 INT8，减少 UB 占用。其余形状保留原有转换。
- **GEMM2**。检查调用处发现第 39 节的 K=512 实际仍走 BN=128。本轮将 K=512、N≥256 的 BN 扩为 256。K=128、N 为 512 的倍数且平均每专家行数在 (64, 192] 时，改为 BM=64、BN=512。
- **分块路由**。256 专家、路由数小于 2²⁴ 的分块路径每块连续读 256 个专家偏移，再用 `tl.gather` 查询。路由数达到 8192 后块长从 256 提至 512。第一次排序将补位排在末尾，第二次排序前给每个补位分配唯一的尾部索引，避免侵占有效位置。最后一次写回仍有掩码。恢复键最大为 512²−1，目的位置小于 2²⁴，均能用 FP32 精确表示。131072 行路由的图回放耗时由 0.369876 ms 降至 0.243951 ms。
- **加权求和**。TopK=8、H≥2048 的 BF16 路由权重从 16 个 token 起预转 FP32。M=1036、H=2048 时该阶段含转换由 0.058560 ms 降至 0.035821 ms。
- **大权重、少专家**。8 专家、较小矩阵维度至少 4096、较大维度至少 8192，在向上取整的平均行数为 9～32 时增加 1/8 的分块余量。这样能减少不均匀路由刚超出块边界时重复读权重。代价是完全均匀的 Mixtral 路由在 M=64/128 的独立对照中分别慢约 2%/3%，因此没有扩大到 M=256。

### 40.3 同输入对照与正确性

下表用同一批输入比较第 39 节与本轮实现。NPU 图回放按正逆序交替测 4 轮，每轮 12 次，取中位数。两版在 Qwen 的 10 个 Shape、Mixtral 和 DeepSeek 各 3 个 Shape 上的完整 MoE 输出逐元素一致。图回放用于定位代码收益，正式验收使用下一节的 profiler 数据。

| 模型 | M | 第 39 节 (ms) | 本轮 (ms) |
|---|---:|---:|---:|
| Qwen I=128 | 1036 | 0.615577 | 0.513581 |
| Qwen I=128 | 4435 | 1.389518 | 1.089849 |
| Qwen I=128 | 16384 | 3.891561 | 3.101202 |
| Qwen I=512 | 1036 | 1.196357 | 1.030992 |
| Qwen I=512 | 16384 | 5.665470 | 5.144727 |
| Mixtral | 64 | 1.459977 | 1.295487 |
| Mixtral | 128 | 1.505309 | 1.414965 |
| DeepSeek | 256 | 9.701348 | 9.682971 |

路由的额外对照用 CPU 稳定排序和 bincount 校验逆排列及专家计数，覆盖整块、仅 1 个有效尾元素、缺 1 个元素满块、随机分布、全部落到同一专家和仅使用 8 个专家。GEMM1 的额外对照覆盖 BF16/FP16、257/513/1024/1955 行、空专家、零、NaN、Inf 和极小缩放因子。第 39 节实现在 1955 行全部给单个专家时触发过 UB 地址未对齐错误，逐步同步确认是旧实现回读失败。本轮完整执行通过，另将旧实现按最多 256 行分段计算，对齐分段的专家计数再拼接，INT8 输出与 FP32 scale 均逐元素一致（NaN 同位置）。这一检查仅验证新分支，未穷举旧回退路径的对齐问题。

自动化检查分两批完成，原组合连同新增的路由尾块和两组生产基线对照 **38 passed**，新增的 `test_fused_moe_int8_ascend_wide_quant` **2 passed**。后者固定了单专家 1955 行的场景，用分段触发窄分块作为参考。

### 40.4 正式结果

2 号卡正式 benchmark 用时 337.53 s，25 个 Shape 全部 SUCCESS。算术平均 **0.965830467×**，高出目标 0.015830467×。逐项有 10 个达到 0.95×，其中 6 个超过 1×。几何平均为 0.944850×。测试期间仍有 50 次 profiler 停止于 RECORD 的警告，未发现计时回退。逐份核查 50 份采集，每份按 30 次调用统计。Mixtral 的 Native 两次同名 GroupedMatmul 合计 60 条，其余各 kernel 为 30 条。按原口径累加后除以 30，与 JSON 的最大绝对差小于 0.000001 ms。

| 模型 | 数量 | 第 39 节算术平均 | 本轮算术平均 |
|---|---:|---:|---:|
| Mixtral | 7 | 0.803083× | 0.816868× |
| DeepSeek | 6 | 0.836779× | 0.837734× |
| Qwen I=128 | 5 | 1.050486× | **1.330710×** |
| Qwen I=512 | 5 | 0.850502× | **0.925864×** |
| 285B | 2 | 1.052938× | 1.059204× |
| 全量 | 25 | 0.890123× | **0.965830×** |

Qwen 两组贡献约 94% 的均值增量。跨轮路由会变化，本轮 Mixtral M=256 仍最慢，FlagGems 从 1.652065 ms 增至 1.718401 ms，同输入图回放则为 1.705625 → 1.703663 ms。DeepSeek M=4 的正式比值从 0.870941× 降至 0.841485×。后续优先处理两组小 M 的权重读取。单轮均值不能保证所有路由分布都达到相同结果。

| 模型 | M | Native (ms) | FlagGems (ms) | SpeedUp |
|---|---:|---:|---:|---:|
| Mixtral | 1 | 0.321628 | 0.336017 | 0.957179× |
| Mixtral | 4 | 0.610840 | 0.750314 | 0.814112× |
| Mixtral | 16 | 0.909097 | 1.030015 | 0.882605× |
| Mixtral | 64 | 1.024757 | 1.321891 | 0.775221× |
| Mixtral | 128 | 1.046537 | 1.386871 | 0.754603× |
| Mixtral | 256 | 1.092057 | 1.718401 | 0.635508× |
| Mixtral | 512 | 1.752039 | 1.949198 | 0.898851× |
| DeepSeek | 1 | 0.342680 | 0.360406 | 0.950817× |
| DeepSeek | 4 | 0.977555 | 1.161701 | 0.841485× |
| DeepSeek | 16 | 3.000625 | 3.641850 | 0.823929× |
| DeepSeek | 64 | 6.159883 | 7.560580 | 0.814737× |
| DeepSeek | 128 | 7.444145 | 9.202449 | 0.808931× |
| DeepSeek | 256 | 7.556765 | 9.608042 | 0.786504× |
| Qwen I=128 | 1036 | 0.535609 | 0.492649 | 1.087203× |
| Qwen I=128 | 4435 | 1.541331 | 1.075884 | 1.432619× |
| Qwen I=128 | 4108 | 1.379581 | 1.016668 | 1.356963× |
| Qwen I=128 | 13422 | 3.599575 | 2.643396 | 1.361724× |
| Qwen I=128 | 16384 | 4.356694 | 3.078845 | 1.415042× |
| Qwen I=512 | 1036 | 0.877049 | 1.025916 | 0.854893× |
| Qwen I=512 | 4435 | 1.892467 | 2.044192 | 0.925777× |
| Qwen I=512 | 4108 | 1.800626 | 1.914543 | 0.940499× |
| Qwen I=512 | 13422 | 4.150309 | 4.399847 | 0.943285× |
| Qwen I=512 | 16384 | 4.852991 | 5.029698 | 0.964867× |
| 285B | 8192 | 23.877825 | 24.049304 | 0.992870× |
| 285B | 1 | 0.382630 | 0.339953 | 1.125539× |

### 40.5 复现

在已配置 CANN、Triton 和 vllm-ascend 的 910B 容器中进入项目根目录，选空闲卡执行。使用新输出目录以免合并旧记录。

```bash
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=2
out=$(mktemp -d)
t=tests/test_fused_experts_impl.py
pytest -q "$t"::test_fused_moe_int8 \
  "$t"::test_fused_moe_int8_ascend_quant_extrema \
  "$t"::test_fused_moe_int8_ascend_dynamic_quant_scatter \
  "$t"::test_fused_moe_int8_ascend_quant_tile_stats \
  "$t"::test_fused_moe_int8_ascend_unsort_weighted_sum \
  "$t"::test_fused_moe_int8_ascend_production_baseline \
  "$t"::test_fused_moe_int8_ascend_wide_quant
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json --output "$out/kernel40.json"
python tools/summarize_ascend_moe_int8.py "$out/kernel40.json" --target 0.95
```

[验收脚本](tools/summarize_ascend_moe_int8.py) 只依赖 Python 标准库，核对模式、dtype、完整 Shape 集合、重复项、错误、耗时和比值。达到目标返回 0，低于目标返回 1，记录异常返回 2。容器内本轮原始数据在 `.pytest_cache/moe40.JTAvoT/`，含 `kernel40.json`、`kernel40.log`、`counters.log`、`trial.log`、`check.log`、`wide.log` 和旧版源码快照 `prior.py`。第 39 节基线为 `.pytest_cache/moe39.BRTFV0/kernel39.json`。缓存目录未纳入 Git。

## 41. 依据逐 kernel Profile 优化路由、GEMM2 和中间量化

### 41.1 先看第 40 节的 50 份采集

本轮目标为同一套 25 个 Shape 的算术平均超过 1.0×。从第 40 节的 0.965830467× 出发，各 Shape 的 SpeedUp 增量合计需超过 0.854238325。用每个 Shape 的 Native 耗时 B、旧实现耗时 T 和待节省的时间 d，估算它对全量均值的贡献为 `(B / (T - d) - B / T) / 25`。这样能同时考虑绝对耗时和 Shape 本身的权重。

- Qwen I=128，M=1036 的 GEMM2 占 0.173784 / 0.492649 ms。M=16384 时，路由、Q1、GEMM2、加权归约分别占 0.244943、0.670150、0.946154、0.629263 ms，适合先测两次 GEMM 外的访存和调度开销。
- Qwen I=512，M=16384 的独立中间量化占 0.723379 / 5.029698 ms，路由占 0.246374 ms。这里的 GEMM1 不含量化，需把独立量化单独列出。
- DeepSeek M=256 的 GEMM1、GEMM2 合计 9.299863 / 9.608042 ms。之前的相邻分块、K 切分及旋转顺序实验没有找到稳定收益，小路由优化对该组预期影响有限。

### 41.2 实现与取舍

**路由**。对 8 或 256 个专家的短序列，把稳定排序、专家计数和逆排列放在同一个 kernel。用专家号和块内序号组成唯一排序键，并行二分查找各专家的右边界，相邻边界之差为计数。对已排序的原序号再排序即可得到逆排列。主路径在 64～2048 条路由内使用此实现，前置的 tiny/decode 快速路径保留。

超过 2048 条路由，256 专家且路由数小于 2²⁴ 时复用同一排序和二分逻辑。先计算块内排名，打包写入一个 INT32，再利用现有 chunkmeta 前缀和生成全局位置。块长在 16384 条路由处从 1024 变为 2048。单条记录的原序号、专家号、块内排名最多分别占 11、8、11 位。尾部补位用大于有效专家号的哨兵，恢复时使用唯一的尾部位置，按有效长度写回。131072 行新增排序缓冲区 512 KiB，分块数从 256 降至 64，计数和偏移两张表共节省 384 KiB。

**GEMM2**。对 256 专家、输出维度 2048、总行数不超过 131072 的部分小 K 形状，用前缀和及二分查找在设备端生成 M 分块表。各计算核按步长领取任务，避免每个核遍历所有专家。一个 INT32 保存专家号、起始行、有效行数减一，分别占 8、17、7 位。调度器只读取实际任务数以内的记录。每个分块仍调用与原路径共用的矩阵乘和反量化逻辑，分块表构建计入正式耗时。

- K=128 且平均每专家超过 32 行时使用 BM=64、BN=512。
- K=512 时仅在平均每专家行数位于 (64, 192] 时启用，保留 BM=128、BN=256。M=4435 完整图回放从只优化路由的 1.993215 ms 降至 1.924299 ms，M=16384 同一改动从 4.931799 ms 增至 4.948014 ms，因而保留大 M 的原调度。
- 未采纳按固定核数划分专家的方案。它容易使热点专家的任务集中于少数计算核。将该方案和扁平分块表分别套到融合 GEMM1 时还出现过设备异常，后者报告 UB 地址未对齐。本轮只替换 GEMM2 的调度。

**中间量化**。I=512 的输入已在按行掩码读取时补零，行内归约无需再次检查行有效性，写回仍有掩码。去掉两次重复检查后，每个分块由 16 行增至 32 行。保持原有 FP32 除法、舍入和 NaN 语义。131072 行的独立量化从 0.720043 ms 降至 0.523487 ms。64 行候选编译失败。

**未采用的其他候选**。Q1 拆成独立量化和散写后，在 M=16384 两段各需约 0.351 和 0.547 ms，高于原来合在一起的 0.609 ms。将加权归约的地址改成 INT32，或改为常驻核循环，也未观察到稳定收益。保留 Q1 和输出归约原实现。

### 41.3 同输入对照与正确性

3 号卡比较第 40 节快照和本轮实现，随机种子 2026。每组从同一份输入切出不同 token 数，两版共享权重、激活、路由和 scale。图回放按正逆序交替 4 轮，每轮 12 次取每次平均耗时，再取 4 轮中位数。Qwen 两组各 5 个 Shape，Mixtral 和 DeepSeek 各 4 个，18 组完整输出逐元素一致。图回放仅用于归因，不计入正式 SpeedUp。

| 模型 | M | 第 40 节 (ms) | 本轮 (ms) | 耗时降幅 |
|---|---:|---:|---:|---:|
| Qwen I=128 | 1036 | 0.516020 | 0.445724 | 13.62% |
| Qwen I=128 | 4435 | 1.085682 | 0.980124 | 9.72% |
| Qwen I=128 | 16384 | 3.071328 | 2.865861 | 6.69% |
| Qwen I=512 | 1036 | 1.051661 | 1.010248 | 3.94% |
| Qwen I=512 | 4435 | 2.039681 | 1.871533 | 8.24% |
| Qwen I=512 | 16384 | 5.118558 | 4.763431 | 6.94% |
| Mixtral | 256 | 1.696329 | 1.640803 | 3.27% |
| DeepSeek | 256 | 9.613870 | 9.590062 | 0.25% |

额外上卡检查覆盖以下边界。

- 路由与 CPU 稳定排序、bincount 精确对照，覆盖 8/256 专家、单个热点专家、空专家，以及分块切换点前后和 131072 条路由。
- GEMM2 与第 40 节逐元素比较，覆盖 BF16、FP16、全部行集中到最后一个专家及极不均匀分布。K=128 测试 8193、35480、131072 行，K=512 测试 16385、35480、49152 行。
- I=512 的量化对照覆盖 BF16 和 FP16、1/31/32/33/65/515/8192 行以及 NaN、Inf。INT8 数据相同，scale 逐元素一致且 NaN 位置相同。

### 41.4 正式结果

正确性组合 **47 passed**，其中新增 5 个路由和 2 个 GEMM2 调度测试。正式 benchmark 耗时 404.50 s，25 个 Shape 均为 SUCCESS。使用 JSON 中未舍入的每项 Native / FlagGems 等权平均，得到 **1.012633215×**，较第 40 节提高 4.85%。几何平均 0.984394×。10 个 Shape 超过 Native，其余 15 个仍慢于 Native。

Ascend per-call 计时器对每个实现预热 5 次，采集 30 次调用。仍有 50 次 profiler 退出时处于 RECORD 状态的警告，未出现计时回退。核查全部 50 份采集后，按原口径累加设备时间并除以 30，逐份与 JSON 的差异均小于 0.000001 ms。

| 模型 | 数量 | 第 40 节算术平均 | 本轮算术平均 | 超过 1× |
|---|---:|---:|---:|---:|
| Mixtral | 7 | 0.816868× | 0.830313× | 0/7 |
| DeepSeek | 6 | 0.837734× | 0.840724× | 0/6 |
| Qwen I=128 | 5 | 1.330710× | 1.472964× | 5/5 |
| Qwen I=512 | 5 | 0.925864× | 1.001886× | 4/5 |
| 285B | 2 | 1.059204× | 1.042524× | 1/2 |
| 全量 | 25 | 0.965830× | 1.012633× | 10/25 |

按 Shape 对照两轮设备耗时。表内时间单位为 ms，GEMM2 含分块表构建。

| 模型 | M | 路由 40 → 41 | GEMM2 40 → 41 | MidQ 40 → 41 | 本轮 Native | 本轮 FlagGems | 本轮比值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixtral | 1 | 0.0057 → 0.0058 | 0.1204 → 0.1206 | 0.0128 → 0.0128 | 0.325344 | 0.336409 | 0.967109× |
| Mixtral | 4 | 0.0065 → 0.0063 | 0.2856 → 0.2730 | 0.0134 → 0.0136 | 0.611383 | 0.738458 | 0.827919× |
| Mixtral | 16 | 0.0104 → 0.0105 | 0.3728 → 0.4269 | 0.0145 → 0.0147 | 1.010433 | 1.167172 | 0.865711× |
| Mixtral | 64 | 0.0256 → 0.0060 | 0.5033 → 0.5127 | 0.0262 → 0.0263 | 1.027054 | 1.312962 | 0.782242× |
| Mixtral | 128 | 0.0453 → 0.0070 | 0.4645 → 0.4719 | 0.0455 → 0.0465 | 1.052029 | 1.359859 | 0.773631× |
| Mixtral | 256 | 0.0600 → 0.0078 | 0.5617 → 0.5478 | 0.0825 → 0.0833 | 1.097175 | 1.633576 | 0.671640× |
| Mixtral | 512 | 0.0610 → 0.0088 | 0.5996 → 0.6019 | 0.1392 → 0.1391 | 1.754215 | 1.898631 | 0.923937× |
| DeepSeek | 1 | 0.0066 → 0.0066 | 0.1082 → 0.1026 | 0.0041 → 0.0042 | 0.333729 | 0.356331 | 0.936572× |
| DeepSeek | 4 | 0.0106 → 0.0106 | 0.3540 → 0.3346 | 0.0049 → 0.0051 | 0.968412 | 1.117386 | 0.866676× |
| DeepSeek | 16 | 0.0256 → 0.0063 | 1.1350 → 1.1259 | 0.0146 → 0.0166 | 2.974965 | 3.622830 | 0.821171× |
| DeepSeek | 64 | 0.0247 → 0.0075 | 2.3906 → 2.5374 | 0.0332 → 0.0337 | 6.629987 | 8.065573 | 0.822011× |
| DeepSeek | 128 | 0.0259 → 0.0091 | 2.8853 → 2.8938 | 0.0576 → 0.0584 | 7.421191 | 9.210228 | 0.805755× |
| DeepSeek | 256 | 0.0280 → 0.0121 | 2.9780 → 2.9824 | 0.1064 → 0.1068 | 7.579263 | 9.567894 | 0.792156× |
| Qwen I=128 | 1036 | 0.0435 → 0.0231 | 0.1738 → 0.1345 | 0.0000 → 0.0000 | 0.540003 | 0.435434 | 1.240150× |
| Qwen I=128 | 4435 | 0.0907 → 0.0316 | 0.3458 → 0.3041 | 0.0000 → 0.0000 | 1.545352 | 0.981701 | 1.574157× |
| Qwen I=128 | 4108 | 0.0851 → 0.0311 | 0.3178 → 0.2815 | 0.0000 → 0.0000 | 1.383531 | 0.922877 | 1.499151× |
| Qwen I=128 | 13422 | 0.2125 → 0.0591 | 0.8673 → 0.7426 | 0.0000 → 0.0000 | 3.609285 | 2.368095 | 1.524131× |
| Qwen I=128 | 16384 | 0.2449 → 0.0612 | 0.9462 → 0.9010 | 0.0000 → 0.0000 | 4.354322 | 2.851120 | 1.527232× |
| Qwen I=512 | 1036 | 0.0434 → 0.0231 | 0.2922 → 0.2955 | 0.0541 → 0.0414 | 0.897413 | 0.986075 | 0.910087× |
| Qwen I=512 | 4435 | 0.0896 → 0.0316 | 0.5999 → 0.5159 | 0.2046 → 0.1503 | 1.900406 | 1.869531 | 1.016515× |
| Qwen I=512 | 4108 | 0.0847 → 0.0311 | 0.5396 → 0.4708 | 0.1886 → 0.1384 | 1.781957 | 1.741975 | 1.022952× |
| Qwen I=512 | 13422 | 0.2126 → 0.0598 | 1.0892 → 1.0917 | 0.5933 → 0.4298 | 4.144043 | 4.093127 | 1.012439× |
| Qwen I=512 | 16384 | 0.2464 → 0.0609 | 1.1987 → 1.1973 | 0.7234 → 0.5239 | 4.863489 | 4.643225 | 1.047438× |
| 285B | 8192 | 0.1464 → 0.0409 | 6.9311 → 7.0243 | 2.3068 → 2.3503 | 24.129353 | 24.313739 | 0.992416× |
| 285B | 1 | 0.0045 → 0.0045 | 0.1140 → 0.1121 | 0.0050 → 0.0050 | 0.369055 | 0.337767 | 1.092632× |

收益主要来自 Qwen。I=128、M=1036 时 GEMM2 从 0.173784 ms 降至 0.134460 ms，含 0.013127 ms 建表开销。I=512、M=16384 时完整耗时从 5.029698 ms 降至 4.643225 ms，路由减少约 0.186 ms，独立中间量化减少约 0.200 ms，解释了该 Shape 的主要收益。

仍需关注的部分包括 Mixtral 和 DeepSeek 的小 M 矩阵乘。Mixtral M=16 的本轮加速比从 0.882605× 降至约 0.866×，没有触发本轮新增的路由或分块表路径。285B decode 的比值由 1.125539× 降至 1.092632×，但 FlagGems 耗时从 0.339953 ms 微降至 0.337767 ms，Native 从 0.382630 ms 降至 0.369055 ms。正式测试跨轮重新生成输入，且两轮使用不同卡，不能把所有跨轮差异归因于代码。上表是单轮 kernel 口径，不代表端到端吞吐，也不保证所有路由分布下均值都能超过 1×。

### 41.5 复现与原始记录

本轮使用第 40 节相同的 benchmark 和 Native 生产路径。第 40 节测量用 2 号卡，本轮 2 号卡有其他进程，选择同型号 3 号卡做正式 benchmark、6 号卡做正确性检查。进入已配置 CANN 的项目根目录后，下面的命令可以在一张空闲卡上依次复现。

```bash
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=3
out=$(mktemp -d)
t=tests/test_fused_experts_impl.py
pytest -q "$t"::test_fused_moe_int8_ascend_sorted_routes \
  "$t"::test_fused_moe_int8_ascend_scheduled_down \
  "$t"::test_fused_moe_int8_ascend_wide_quant \
  "$t"::test_fused_moe_int8_ascend_quant_extrema \
  "$t"::test_fused_moe_int8_ascend_dynamic_quant_scatter \
  "$t"::test_fused_moe_int8_ascend_quant_tile_stats \
  "$t"::test_fused_moe_int8_ascend_unsort_weighted_sum \
  "$t"::test_fused_moe_int8 \
  "$t"::test_fused_moe_int8_ascend_production_baseline
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json --output "$out/kernel41.json"
python tools/summarize_ascend_moe_int8.py "$out/kernel41.json" --target 1.0
```

容器内 `.pytest_cache/moe41.czHeE5/` 保留 `kernel41.json`、`kernel41.log`、`counters.log`、`check.log`、`prior.py`、`t3.log`、`b/t2.log` 和两轮分阶段对照 `profile41.csv`。CSV 中 `g2_table_ms` 单列建表时间，比较 GEMM2 时需加上 `g2_ms`。I=128 的中间量化已含在 GEMM1 内，`midq_ms` 为 0。缓存未纳入 Git。

## 42. 宽行量化与小批量专家矩阵乘

### 42.1 分析依据与验证边界

以本地提交 `1658072`（第 41 节）为基线。第 41 节的逐 kernel 采集中，DeepSeek 6 个 Shape 的两次矩阵乘合计 31.239 ms，占该组 FlagGems 时间约 97.8%。Mixtral 的两次矩阵乘合计 7.823 ms，占约 92.6%。285B prefill 的独立中间量化超过 2.3 ms。按这个分布分别试验权重读取、专家负载不均、首次量化与中间量化。

保持 `fused_experts_impl` 的昇腾 W8A8 推理接口和原有输入布局。权重为逐通道 INT8，激活为 BF16 或 FP16，输出形状和 dtype 与输入激活一致。保留原有 per-token scale、FP32 除法、最近偶数舍入、NaN/Inf 处理和原地写回次序。没有改动 benchmark、Native 基线或输入生成方式。仅调整 Ascend 的 host 分发，沿用设备端 Triton kernel。未引入权重副本、外部算子、运行时搜索或额外工作区，NVIDIA 的 libtuner 和 tune_configs.yaml 不涉及本轮改动。

### 42.2 分项实验与保留条件

| 实验 | 同输入实测 | 决策 |
|---|---|---|
| GEMM 编译选项、并行 program 数和 K 读取顺序 | DeepSeek M=256 的 GEMM1 在 9 个编译候选中约为 6.38～6.41 ms，未优于 6.37 ms 的对照。20 个核改为 21 个 program 时从 6.32 ms 增至 10.46 ms | 保留原流水、核数和 K 顺序 |
| DeepSeek GEMM1 增大列分块 | M=256 独立 GEMM1 的 BN=128 为 6.354 ms，BN=192 为 6.191 ms。BN=240 在 M=256 有收益，但在 M=1/4 完整路径上回退 | 仅当 E=256、N=2048、K=7168、路由行数为 32～4096 时使用 BN=192，最后一块沿用列掩码 |
| Mixtral 调节行分块 | 平均每个专家 64 行时，随机路由下部分专家略超 64 行，导致重读权重。BM=96 减少重读，均匀分布时会多算填充行 | 仅对原有 8 专家大矩阵路径，在向上取整的平均行数为 60～80 时使用 BM=96 |
| 首次量化 Q1 | DeepSeek M=256、H=7168、TopK=8 从 0.101702 ms 降至 0.037608 ms。Mixtral M=512、H=4096 从 0.062631 ms 降至 0.040395 ms | 7168 列且 TopK=8 用带掩码的 8192 列分块，4096 列继续用单块。两个分支复用已有的有界商直接转换 |
| 独立 MidQ | 2048×2048 从 0.109248 ms 降至 0.044989 ms，65536×4096 带统计表从 2.309170 ms 降至 1.351916 ms | 2048 列无统计表且至少 128 行时每块处理 8 行。4096/14336 列带统计表时，128～255、256～511、512 及以上行分别用 4×2048、8×2048、16×1024 |

两个边界值得保留在记录中。

- 切换到 BM=96 后，M=256 的三组随机路由完整图回放由 1.555842/1.512854/1.611770 ms 降至 1.484514/1.481860/1.483898 ms。这里两边都已经启用新量化。热点路由从 1.611264 ms 降至 1.573530 ms，完全均匀路由从 1.435443 ms 升至 1.486836 ms（约 +3.58%）。对比第 41 节的整个实现，另一组完全均匀输入从 1.520785 ms 升至 1.527373 ms（约 +0.43%）。保留窄范围分发，不扩展至 M=512。
- 删除 GEMM1 统计表、改为从 BF16 输出重新计算 amax 的候选未通过逐元素对照。Mixtral 和 285B 的 INT8 数据分别约有 0.4% 和 0.5% 的元素相差 1。Mixtral 两路 BF16 激活相同，但设备上统计表中的一个最大值为 837.19885，读回 BF16 再求最大值为 836。实测统计表不能假设与重新读取激活后归约完全等价。保留第 41 节的统计来源和舍入路径，未改动 GEMM1 统计语义。

### 42.3 验证与归因

下表为同一设备、相同输入、旧版与新版交替图回放的中位数。固定随机种子 2026，比较完整 MoE，输出逐元素一致。DeepSeek 和 Mixtral M=256/240/320 用 6 轮、每轮 8 次，其他 Mixtral 用 6 轮、每轮 12 次，285B prefill 用 6 轮、每轮 5 次。独立阶段时间只用于归因。

| 模型 | M | 第 41 节 (ms) | 本轮 (ms) | 耗时降幅 |
|---|---:|---:|---:|---:|
| Mixtral | 128 | 1.403426 | 1.381683 | 1.55% |
| Mixtral | 240 | 1.526293 | 1.489434 | 2.41% |
| Mixtral | 256 | 1.623325 | 1.487505 | 8.37% |
| Mixtral | 320 | 1.607880 | 1.529039 | 4.90% |
| Mixtral | 512 | 1.932653 | 1.878570 | 2.80% |
| DeepSeek | 1 | 0.392580 | 0.379627 | 3.30% |
| DeepSeek | 4 | 1.170060 | 1.145953 | 2.06% |
| DeepSeek | 16 | 3.432929 | 3.416151 | 0.49% |
| DeepSeek | 64 | 8.057285 | 7.970973 | 1.07% |
| DeepSeek | 128 | 9.159879 | 9.006397 | 1.68% |
| DeepSeek | 256 | 9.659630 | 9.457848 | 2.09% |
| 285B | 8192 | 23.937822 | 23.161588 | 3.24% |

- 6 号卡执行第 41.5 节相同的 pytest 组合，**53 passed**。新增 H=7168 首次量化特殊值用例，以及 I=2048、4096、14336 的中间量化行分块和尾行用例，共 6 项。
- 另测 BF16、FP16 的 Q1 和 MidQ，覆盖 NaN、Inf、零行、半整数、127/128/129、255/256/257、511/512/513 等边界。对 Mixtral M=320、DeepSeek M=256 的 FP16 均匀和热点路由做了完整输出对照。
- `python tools/ci_checks/check_no_torch_fallback.py src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py` 报告 0 violations。新增代码仅读取元信息和调整 Triton 参数，沿用原有内存分配。CPU 检查覆盖 132093 个转换输入和两种 16 位行最大值扫描。

### 42.4 正式结果

正式 benchmark 耗时 304.56 s，25 个 Shape 均为 SUCCESS。使用 JSON 中未舍入的每项 Native / FlagGems 等权平均，得到 **1.019004590×**，较第 41 节提高 0.63%。几何平均 0.992009×。12 个 Shape 超过 Native，其余 13 个仍慢于 Native。

Ascend per-call 计时器对每个实现预热 5 次，采集 30 次调用。仍有 50 次 profiler 退出时处于 RECORD 状态的警告，未出现计时回退。核查全部 50 份采集后，按原口径累加设备时间并除以 30，逐份与 JSON 的差异均小于 0.000001 ms。

| 模型 | 数量 | 第 41 节算术平均 | 本轮算术平均 | 超过 1× |
|---|---:|---:|---:|---:|
| Mixtral | 7 | 0.830313× | 0.846963× | 1/7 |
| DeepSeek | 6 | 0.840724× | 0.850736× | 0/6 |
| Qwen I=128 | 5 | 1.472964× | 1.462341× | 5/5 |
| Qwen I=512 | 5 | 1.001886× | 0.998467× | 4/5 |
| 285B | 2 | 1.042524× | 1.068959× | 2/2 |
| 全量 | 25 | 1.012633× | 1.019005× | 12/25 |

按 Shape 对照两轮设备耗时。表内时间单位为 ms，I=128 的中间量化已计入 GEMM1。

| 模型 | M | Q1 41 → 42 | GEMM1 41 → 42 | MidQ 41 → 42 | 本轮 Native | 本轮 FlagGems | 本轮比值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixtral | 1 | 0.0068 → 0.0046 | 0.1883 → 0.1834 | 0.0128 → 0.0125 | 0.332217 | 0.328773 | 1.010475× |
| Mixtral | 4 | 0.0069 → 0.0049 | 0.4361 → 0.3532 | 0.0136 → 0.0136 | 0.511513 | 0.652388 | 0.784062× |
| Mixtral | 16 | 0.0080 → 0.0053 | 0.7026 → 0.7014 | 0.0147 → 0.0137 | 1.006700 | 1.167785 | 0.862059× |
| Mixtral | 64 | 0.0197 → 0.0130 | 0.7394 → 0.7389 | 0.0263 → 0.0210 | 1.032452 | 1.292811 | 0.798610× |
| Mixtral | 128 | 0.0280 → 0.0170 | 0.7959 → 0.7932 | 0.0465 → 0.0317 | 1.056059 | 1.329827 | 0.794133× |
| Mixtral | 256 | 0.0389 → 0.0234 | 0.9400 → 0.8547 | 0.0833 → 0.0542 | 1.092747 | 1.496232 | 0.730333× |
| Mixtral | 512 | 0.0633 → 0.0380 | 1.0658 → 1.0696 | 0.1391 → 0.1022 | 1.745943 | 1.839633 | 0.949071× |
| DeepSeek | 1 | 0.0177 → 0.0067 | 0.2207 → 0.2192 | 0.0042 → 0.0042 | 0.340919 | 0.341869 | 0.997223× |
| DeepSeek | 4 | 0.0177 → 0.0070 | 0.7428 → 0.7716 | 0.0051 → 0.0047 | 0.957007 | 1.140867 | 0.838842× |
| DeepSeek | 16 | 0.0215 → 0.0109 | 2.4409 → 2.6566 | 0.0166 → 0.0072 | 3.245951 | 3.907955 | 0.830601× |
| DeepSeek | 64 | 0.0372 → 0.0185 | 5.4234 → 5.3683 | 0.0337 → 0.0195 | 6.549705 | 7.953837 | 0.823465× |
| DeepSeek | 128 | 0.0640 → 0.0264 | 6.1414 → 6.0947 | 0.0584 → 0.0292 | 7.394374 | 9.066043 | 0.815612× |
| DeepSeek | 256 | 0.1052 → 0.0375 | 6.2935 → 6.3086 | 0.1068 → 0.0436 | 7.547495 | 9.450073 | 0.798671× |
| Qwen I=128 | 1036 | 0.0499 → 0.0503 | 0.1956 → 0.1962 | 0.0000 → 0.0000 | 0.522257 | 0.438688 | 1.190498× |
| Qwen I=128 | 4435 | 0.1679 → 0.1687 | 0.2933 → 0.2905 | 0.0000 → 0.0000 | 1.555830 | 0.989006 | 1.573125× |
| Qwen I=128 | 4108 | 0.1562 → 0.1570 | 0.2781 → 0.2779 | 0.0000 → 0.0000 | 1.380665 | 0.921869 | 1.497679× |
| Qwen I=128 | 13422 | 0.4902 → 0.4904 | 0.5311 → 0.5300 | 0.0000 → 0.0000 | 3.596967 | 2.362900 | 1.522268× |
| Qwen I=128 | 16384 | 0.6703 → 0.6711 | 0.5783 → 0.5800 | 0.0000 → 0.0000 | 4.369567 | 2.859410 | 1.528136× |
| Qwen I=512 | 1036 | 0.0488 → 0.0489 | 0.5445 → 0.5496 | 0.0414 → 0.0409 | 0.870756 | 0.989135 | 0.880321× |
| Qwen I=512 | 4435 | 0.1670 → 0.1674 | 0.8268 → 0.8223 | 0.1503 → 0.1502 | 1.897661 | 1.865734 | 1.017112× |
| Qwen I=512 | 4108 | 0.1549 → 0.1557 | 0.7795 → 0.7856 | 0.1384 → 0.1387 | 1.805479 | 1.745857 | 1.034151× |
| Qwen I=512 | 13422 | 0.5589 → 0.5605 | 1.4401 → 1.4365 | 0.4298 → 0.4298 | 4.122071 | 4.082363 | 1.009727× |
| Qwen I=512 | 16384 | 0.6083 → 0.6090 | 1.6440 → 1.6445 | 0.5239 → 0.5237 | 4.880117 | 4.643209 | 1.051022× |
| 285B | 8192 | 0.5030 → 0.5055 | 13.8729 → 13.7957 | 2.3503 → 1.4419 | 23.787993 | 23.271469 | 1.022196× |
| 285B | 1 | 0.0067 → 0.0049 | 0.2062 → 0.2069 | 0.0050 → 0.0048 | 0.380436 | 0.340977 | 1.115722× |

需要分别看绝对耗时和相对比值。

- Mixtral M=256 的 GEMM1 从 0.9400 ms 降到 0.8547 ms，MidQ 从 0.0833 ms 降到 0.0542 ms，整体比值从 0.671640× 升至 0.730333×。285B M=8192 的 MidQ 从 2.3503 ms 降到 1.4419 ms，整体从 0.992416× 升至 1.022196×。这两项与同输入回放方向一致。
- DeepSeek M=16 的 Q1 和 MidQ 合计节省 0.0199 ms，但两次 GEMM 合计增加 0.3077 ms。FlagGems 从 3.6228 ms 增至 3.9080 ms，同时 Native 从 2.9750 ms 增至 3.2460 ms，比值略升。M=4 的 FlagGems 也从 1.1174 ms 增至 1.1409 ms。两项在固定输入回放中均小幅改善，跨轮结果不足以证明稳定获益。后续应固定路由和活跃专家数，单独比较 BN=128/192。
- Mixtral M=4 的 FlagGems 从 0.7385 ms 降至 0.6524 ms，但 Native 降幅更大，比值反而下降。未命中新分支的两组 Qwen 也有波动，M=1036 的两个比值分别下降约 0.050× 和 0.030×。正式结果保留全部 25 项，单轮差异不代表可重复的加速幅度。

### 42.5 复现与原始记录

本轮与第 41 节均在 910B4-1 的 3 号卡执行正式 benchmark，正确性组合在 6 号卡执行。正确性命令见第 41.5 节。进入已配置 CANN 的仓库根目录后，运行以下命令复现正式结果。

```bash
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=3
out=$(mktemp -d)
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json --output "$out/kernel42.json"
python tools/summarize_ascend_moe_int8.py "$out/kernel42.json" --target 1.0
```

容器内 `.pytest_cache/moe42.zgM1Ob/` 保留 `prior.py`、`bench.sh`、`check.sh`、`check.log`、`trial.log`、`b/trial.log`、`kernel42.log`、`kernel42.json`、`counters.log` 和两轮分阶段对照 `profile42.csv`。CSV 中 `g2_table_ms` 单列建表时间，比较 GEMM2 总耗时时要加上 `g2_ms`。缓存未纳入 Git。

## 43. 单 token 直接路由与小专家 GEMM2 分块

### 43.1 目标和适用范围

以本地提交 `e690040` 为基线，在 Ascend 910B4-1 上继续优化 W8A8 的 `fused_experts_impl`。第 42 节 DeepSeek M=1 的 FlagGems 总耗时为 0.341869 ms，路由与首次量化占 0.013283 ms，两次 GEMM 占 0.320000 ms。只有 8 条路由，但两个 GEMM 的每个计算核都要遍历 256 个专家。第 35 节的独立紧凑表引入了额外的构表成本。本轮直接使用已有的 TopK ID。

接口、精度和布局约束与第 42 节相同，适用于连续的本地专家权重和合法的本地专家号、逐通道 INT8 权重、BF16/FP16 激活和动态逐 token 量化。只覆盖昇腾前向推理，未改训练和 autograd。没有增加外部算子、工作区或运行时调优。NVIDIA 的 libtuner 配置不涉及本轮。没有修改 Native、计时器和正式 Shape 集合。

### 43.2 保留的修改

- 单 token 路径在当前分块只有一行、I≥2048 且 H=4096（TopK=2/8）或 H=7168（TopK=8）时启用，长输入切分后只剩一个 token 的尾块也可进入。首次量化按 TopK 顺序直接写出。两个 GEMM 以路由槽位为行号，从 TopK ID 读取权重专家号。最终按原顺序加权累加。省去计数表、排序和逆排列，无需把路由信息传回 CPU。
- 在上述路径中，当矩阵 N、K 的较大值至少为 7168 且 K 可被 1024 整除，使用 BN=64、BK=1024。长 K 减少循环次数，窄列块可以为单行任务提供更多并行度。285B 的两个矩阵均保留原分块。
- 对原有 256 专家、N=2048、K=128 的 GEMM2 分块表，路由总行数在 (8192, 9216] 时将 BM 从 64 改为 48，BN 保持 512。M=1036 的两次完整图回放对照为 0.454724 → 0.446712 ms 和 0.451024 → 0.444752 ms。M=1200 时 0.467206 → 0.467729 ms，因此未把新分块扩展到更大的平均专家行数。

**边界**。常规 TopK 选择互异的专家。直接路由也能正确处理重复 ID，但不会合并重复读取。当 8 个槽位都指向同一专家时，DeepSeek 单 token 完整图回放从 0.109623 增至 0.189500 ms，285B 从 0.104160 增至 0.193978 ms。该压力测试不在正式 25 项内。如果上层路由允许大量重复专家，应先复测该分布。

### 43.3 未保留的实验

- 固定 DeepSeek 的权重和路由，M=4、16、64 随机输入分别激活 29、94、224 个专家。完整 MoE 使用 BN=128/192 时分别为 1.138873/1.103602、3.380112/3.403644、7.965281/7.976786 ms。M=16 均匀路由为 4.539524/4.540826 ms。多 token 维持第 42 节分发。
- Qwen M=16384 以二维前缀和替代专家偏移循环，独立路由 0.061388 → 0.048575 ms，但 I=128 完整图回放 2.788227 → 2.864927 ms，复测 2.777393 → 2.781436 ms。另将 Q1 的 scale 拆到独立 kernel，0.612225 → 1.171795 ms。两项均放弃。
- 让不同计算核处理不同专家区间，在 Qwen I=128 中小形状改善，但大形状触发 UB 地址未对齐。简化 GEMM1 任务映射的另一个实验也发生设备异常。两者均仅在临时模块中试验，之后核对设备健康并用独立进程执行正式测试。

### 43.4 固定输入验证

新增[配对回放脚本](tools/compare_ascend_moe_int8.py)。每个 Shape 设置随机种子 2026，使用正式输入生成器建立一份 BF16 数据，两版共享权重、激活、路由和 scale。第一组使用原始路由，接着固定其余输入，仅更换四次 TopK ID。每组预热后交替回放六轮，每轮每版 24 次。先对每版取六轮耗时中位数，再计算旧版 / 新版。表中汇总五组比值。这一实验只衡量代码变化，正式加速比另按 Native / FlagGems 计算。

| 模型 | M | 五组比值范围 | 中位数 |
|---|---:|---:|---:|
| Mixtral | 1 | 1.017835～1.034562 | 1.022508× |
| DeepSeek | 1 | 1.026644～1.059418 | 1.030146× |
| 285B | 1 | 1.016812～1.035021 | 1.018350× |
| Qwen I=128 | 1036 | 1.023960～1.049689 | 1.048168× |

20 组输出逐元素一致。6 号卡执行正确性组合，**60 passed**。新增 6 项单 token 与双 token 路径的逐元素对照，包含重复 ID、非单调 ID、原地写回和两种激活 dtype。GEMM2 保留 8193 行用例并补充 9217 行，分别覆盖 BM=48 和切回 BM=64。额外比较三种单 token 矩阵、两种 dtype、随机 / 逆序 / 单专家 / 重复专家共 24 组输入，普通与原地写回均与旧版逐元素一致。`check_no_torch_fallback.py` 检查生产文件为 0 violations。

### 43.5 正式结果与归因

3 号卡执行原始 25 项 kernel benchmark，421.21 s，25 项全部成功。每项按 Native / FlagGems 计算，使用 JSON 中的完整精度等权平均。**算术平均 1.034467×，较第 42 节高 1.52%，几何平均 1.006936×**。13 项快于 Native，另有 12 项仍慢于 Native。两版均预热 5 次、采集 30 次。profiler 仍有 50 次在 RECORD 状态退出的警告，未出现计时回退。按正式口径复算 50 份设备记录，与 JSON 最大差异小于 0.000001 ms。

| 模型 | 数量 | 第 42 节算术平均 | 本轮算术平均 | 超过 1× |
|---|---:|---:|---:|---:|
| Mixtral | 7 | 0.846963× | 0.860745× | 1/7 |
| DeepSeek | 6 | 0.850736× | 0.866011× | 1/6 |
| Qwen I=128 | 5 | 1.462341× | 1.491362× | 5/5 |
| Qwen I=512 | 5 | 0.998467× | 1.002994× | 4/5 |
| 285B | 2 | 1.068959× | 1.084309× | 2/2 |
| 全量 | 25 | 1.019005× | 1.034467× | 13/25 |

按 Shape 对照两轮设备耗时。表内时间单位为 ms，各列均为第 42 节 → 第 43 节，I=128 的中间量化已计入 GEMM1。

| 模型 | M | 路由+Q1 | GEMM1 | GEMM2 含建表 | Native | FlagGems | 加速比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixtral | 1 | 0.0101 → 0.0038 | 0.1834 → 0.1850 | 0.1206 → 0.1182 | 0.3322 → 0.3238 | 0.3288 → 0.3208 | 1.0105 → 1.0092 |
| Mixtral | 4 | 0.0108 → 0.0110 | 0.3532 → 0.5267 | 0.2722 → 0.3500 | 0.5115 → 0.8211 | 0.6524 → 0.9038 | 0.7841 → 0.9085 |
| Mixtral | 16 | 0.0156 → 0.0153 | 0.7014 → 0.7011 | 0.4336 → 0.4340 | 1.0067 → 1.0108 | 1.1678 → 1.1676 | 0.8621 → 0.8658 |
| Mixtral | 64 | 0.0192 → 0.0185 | 0.7389 → 0.7358 | 0.5050 → 0.5310 | 1.0325 → 1.0306 | 1.2928 → 1.3141 | 0.7986 → 0.7842 |
| Mixtral | 128 | 0.0241 → 0.0236 | 0.7932 → 0.7955 | 0.4706 → 0.4656 | 1.0561 → 1.0497 | 1.3298 → 1.3267 | 0.7941 → 0.7912 |
| Mixtral | 256 | 0.0308 → 0.0303 | 0.8547 → 0.8552 | 0.5416 → 0.5529 | 1.0927 → 1.0872 | 1.4962 → 1.5080 | 0.7303 → 0.7210 |
| Mixtral | 512 | 0.0470 → 0.0461 | 1.0696 → 1.0719 | 0.6000 → 0.6101 | 1.7459 → 1.7510 | 1.8396 → 1.8522 | 0.9491 → 0.9454 |
| DeepSeek | 1 | 0.0133 → 0.0066 | 0.2192 → 0.2034 | 0.1008 → 0.1016 | 0.3409 → 0.3294 | 0.3419 → 0.3196 | 0.9972 → 1.0307 |
| DeepSeek | 4 | 0.0173 → 0.0173 | 0.7716 → 0.6959 | 0.3411 → 0.3191 | 0.9570 → 0.9241 | 1.1409 → 1.0435 | 0.8388 → 0.8856 |
| DeepSeek | 16 | 0.0170 → 0.0168 | 2.6566 → 2.4159 | 1.2179 → 1.1302 | 3.2460 → 2.9943 | 3.9080 → 3.5793 | 0.8306 → 0.8366 |
| DeepSeek | 64 | 0.0259 → 0.0238 | 5.3683 → 5.5334 | 2.5130 → 2.5909 | 6.5497 → 6.7271 | 7.9538 → 8.1938 | 0.8235 → 0.8210 |
| DeepSeek | 128 | 0.0354 → 0.0331 | 6.0947 → 6.1152 | 2.8658 → 2.8989 | 7.3944 → 7.4500 | 9.0660 → 9.1184 | 0.8156 → 0.8170 |
| DeepSeek | 256 | 0.0495 → 0.0475 | 6.3086 → 6.2770 | 2.9803 → 2.9698 | 7.5475 → 7.5729 | 9.4501 → 9.4057 | 0.7987 → 0.8051 |
| Qwen I=128 | 1036 | 0.0734 → 0.0720 | 0.1962 → 0.1966 | 0.1369 → 0.1269 | 0.5223 → 0.5513 | 0.4387 → 0.4274 | 1.1905 → 1.2898 |
| Qwen I=128 | 4435 | 0.2001 → 0.1989 | 0.2905 → 0.2885 | 0.3073 → 0.3111 | 1.5558 → 1.5779 | 0.9890 → 0.9895 | 1.5731 → 1.5947 |
| Qwen I=128 | 4108 | 0.1874 → 0.1872 | 0.2779 → 0.2791 | 0.2811 → 0.2782 | 1.3807 → 1.3938 | 0.9219 → 0.9213 | 1.4977 → 1.5129 |
| Qwen I=128 | 13422 | 0.5485 → 0.5463 | 0.5300 → 0.5319 | 0.7410 → 0.7430 | 3.5970 → 3.6077 | 2.3629 → 2.3679 | 1.5223 → 1.5236 |
| Qwen I=128 | 16384 | 0.7352 → 0.7320 | 0.5800 → 0.5782 | 0.9037 → 0.9032 | 4.3696 → 4.3799 | 2.8594 → 2.8519 | 1.5281 → 1.5358 |
| Qwen I=512 | 1036 | 0.0721 → 0.0711 | 0.5496 → 0.5487 | 0.2928 → 0.2942 | 0.8708 → 0.8803 | 0.9891 → 0.9883 | 0.8803 → 0.8908 |
| Qwen I=512 | 4435 | 0.1991 → 0.1989 | 0.8223 → 0.8196 | 0.5170 → 0.5169 | 1.8977 → 1.8968 | 1.8657 → 1.8648 | 1.0171 → 1.0172 |
| Qwen I=512 | 4108 | 0.1864 → 0.1857 | 0.7856 → 0.7810 | 0.4677 → 0.4611 | 1.8055 → 1.7896 | 1.7459 → 1.7310 | 1.0342 → 1.0338 |
| Qwen I=512 | 13422 | 0.6193 → 0.6160 | 1.4365 → 1.4356 | 1.0816 → 1.0787 | 4.1221 → 4.1515 | 4.0824 → 4.0761 | 1.0097 → 1.0185 |
| Qwen I=512 | 16384 | 0.6692 → 0.6665 | 1.6445 → 1.6476 | 1.1987 → 1.1994 | 4.8801 → 4.8944 | 4.6432 → 4.6407 | 1.0510 → 1.0547 |
| 285B | 8192 | 0.5453 → 0.5429 | 13.7957 → 13.8452 | 6.9684 → 6.9835 | 23.7880 → 23.8324 | 23.2715 → 23.3261 | 1.0222 → 1.0217 |
| 285B | 1 | 0.0094 → 0.0046 | 0.2069 → 0.2077 | 0.1163 → 0.1124 | 0.3804 → 0.3814 | 0.3410 → 0.3325 | 1.1157 → 1.1469 |

- 命中新分支的四项，FlagGems 绝对耗时均下降。DeepSeek M=1 的路由与 Q1 合计减少约 6.66 μs，GEMM1 减少约 15.76 μs。Qwen I=128、M=1036 的 GEMM2 含建表从 0.136893 降至 0.126929 ms。Mixtral M=1 的 Native 同期降幅稍大，比值略降。
- 全量均值增加约 0.01546×。将每项加速比的跨轮差值除以 25 再分组求和，四个命中新分支的形状贡献约 0.00651×，其余 21 项合计约 0.00895×。后者包括 Mixtral M=4，FlagGems 耗时从 0.652388 增至 0.903763 ms，同时 Native 从 0.511513 增至 0.821068 ms。跨轮比值受路由与基线变化影响。
- 作为量级估计，固定第 42 节 Native 和其余 21 项，仅把这四个旧比值乘以第 43.4 节配对中位数，算术平均约增加 0.00522×。这是基于配对回放的估计，正式结果仍取上表的全量实测。后续优先分析 Mixtral M=64～512 和 DeepSeek 多 token 的大权重读取，并固定路由后比较。

### 43.6 复现与记录

在配置好 CANN、torch_npu 和 FlagTree 的仓库根目录执行。下列示例可在一张空闲卡上依次复现。本次正式 benchmark、正确性和配对回放分别使用 3、6、1 号卡。旧版文件应取自可信的本地提交，或使用本轮容器缓存中的 `prior.py`。

```bash
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=3
out=$(mktemp -d)
f=src/flaggems_vllm/runtime/backend/_ascend/ops/fused_moe_int8.py
git show "e690040:$f" > "$out/prior.py"
python tools/compare_ascend_moe_int8.py "$out/prior.py"
t=tests/test_fused_experts_impl.py
pytest -q "$t"::test_fused_moe_int8_ascend_sorted_routes \
  "$t"::test_fused_moe_int8_ascend_scheduled_down \
  "$t"::test_fused_moe_int8_ascend_direct_routes \
  "$t"::test_fused_moe_int8_ascend_wide_quant \
  "$t"::test_fused_moe_int8_ascend_quant_extrema \
  "$t"::test_fused_moe_int8_ascend_dynamic_quant_scatter \
  "$t"::test_fused_moe_int8_ascend_quant_tile_stats \
  "$t"::test_fused_moe_int8_ascend_unsort_weighted_sum \
  "$t"::test_fused_moe_int8 \
  "$t"::test_fused_moe_int8_ascend_production_baseline
pytest --confcutdir=benchmark -q -s benchmark/test_fused_moe_int8.py \
  --mode kernel --record json --output "$out/kernel43.json"
python tools/summarize_ascend_moe_int8.py "$out/kernel43.json" --target 1.0
```

910B 容器工作目录下的 `.pytest_cache/moe43.0OeS1F/` 保留 `prior.py`、`pair.log`、`check.log`、`qa.log`、`kernel43.log`、`kernel43.json`、`counters.log` 和 `profile43.csv`。CSV 对照两轮 25 个 Shape 的 Native、FlagGems 和七个阶段，缓存不纳入 Git。
