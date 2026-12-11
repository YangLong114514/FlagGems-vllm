# Ascend INT8 Fused MoE 优化记录

## 1. 目标与当前状态

本文记录 `ascend_fuse_moe_int8` 分支上昇腾 INT8 W8A8 Fused MoE 的既有优化过程、实验结论和后续性能分析基线。

- 候选实现：`flaggems_vllm.ops_experts_impl()` 的昇腾 INT8 专用路径。
- Native 基线：vllm-ascend `AscendW8A8DynamicFusedMoEMethod.apply()`，单卡 AllGather，关闭 Fused MC2/MegaMoE。
- 输入：BF16/FP16 hidden states，INT8 per-channel 权重，动态 per-token activation 量化。
- SpeedUp 定义：`Native latency / FlagGems latency`，大于 1 才表示 FlagGems 更快。
- 主要性能口径：`benchmark/test_fused_moe_int8.py --mode kernel`，即一次算子调用内全部设备 kernel 的时间之和。
- 当前状态：正确性测试通过，但标准 25 个 Shape 的性能均未达到 Native，20x 目标远未实现，不能视为性能验收通过。

当前代码尚未提交或推送。专用实现位于：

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
