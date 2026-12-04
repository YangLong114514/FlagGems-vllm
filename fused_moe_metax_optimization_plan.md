# MetaX C550 Fused MoE 优化建议

基于 `feat/fused-moe-metax-opt` 分支 `a0ec0e3` 的[实测性能报告](./fused_moe_metax_perf_report.md)。分析对象为 BF16 `fused_experts_impl`，硬件为沐曦 C550，生产形状固定 `E=256、H=2048、topk=8`。加速比按「vLLM-MetaX 完整算子耗时 ÷ FlagGems-vllm 完整算子耗时」计算。

## 优化目标

第一轮优先处理 `M=4108、I=512`。这是 10 个 BF16 生产形状中最慢的一组，当前加速比为 **0.545×**。以厂商基线 **2.113 ms** 计算，达到 **0.9×** 需要将完整算子从 **3.876 ms** 降到 **约 2.35 ms**，即减少约 **1.53 ms**。

| 用途 | M | I | 当前 FlagGems 耗时 | 厂商耗时 | 当前加速比 |
|---|---:|---:|---:|---:|---:|
| 首要优化目标 | 4108 | 512 | 3.876 ms | 2.113 ms | 0.545× |
| 相邻形状验证 | 4435 | 512 | 4.195 ms | 2.471 ms | 0.589× |
| 大形状回归 | 16384 | 512 | 7.811 ms | 6.098 ms | 0.781× |

## P0：降低 GEMM 的共享内存停顿

`mcTracer` 显示，`4108/512` 上 FlagGems 每次前向的两个 GEMM 合计约 **3.57 ms**，厂商约 **1.84 ms**。FlagGems 的设备空闲仅 **0.4%**，align 约 **11 µs**，`moe_sum` 为 **106 µs**，厂商对应为 **113 µs**。首轮投入应集中在 GEMM 本体。

`mcProfiler` 显示，在 MMA 指令数相当的情况下，我们发出了更多共享内存指令，计算单元也有更长时间处于等待状态。

| 形状 | 共享内存指令数，FlagGems / 厂商 | `wsm_stall`，FlagGems / 厂商 | 计算忙碌率，FlagGems / 厂商 |
|---|---:|---:|---:|
| `4108/512` | 2.6× | 9× | 66.7% / 85.4% |
| `16384/512` | 2.2× | 12× | 70.6% / 81.1% |

**实验顺序**

1. 按前向中的发射顺序分别采集 GEMM1 和 GEMM2。`4108/512` 的两次发射都名为 `fused_moe_kernel`，报告中的 `2 × 1785 µs` 是平均值。先取得各阶段耗时和计数器，再决定先改哪一段。
2. 对较慢阶段导出 Triton IR，检查 K 循环中 `tl.load → tl.dot` 的数据布局，定位重复执行的 `ttg.convert_layout`、`ttg.local_alloc` 和 `ttg.local_load`。额外的共享内存往返是待验证假设，需要结合生成代码和计数器确认。
3. 固定 tile 和 `num_warps`，对比当前 `num_stages` 与相邻值。每轮记录阶段耗时、共享内存指令数、`wsm_stall`、计算忙碌率和完整 MoE 耗时。优先保留完整算子延迟可重复下降的配置。

## P1：验证 4K token 附近的分块与权重复用

`4108/512` 上，FlagGems 全局读取 **23.9 GB**，厂商为 **16.6 GB**，多约 **44%**。当前 BF16 配置对 `M=4108` 有专门覆盖，使用 `BLOCK_SIZE_M=128` 和 `GROUP_SIZE_M=1`。这一形状平均每个专家接收 **128.4 条路由**，恰好接近一个 M tile 的边界。不同专家的实际路由数有波动，填充和 tile 遍历顺序都值得测量。

1. 固定随机种子，复用同一份 `topk_ids`、输入和权重，记录每个专家的有效路由数、对齐后总行数和实际 tile 数。
2. 先对比 `BLOCK_SIZE_M=64/128`。每个候选都按自己的 M tile 重新生成对齐元数据，并确保 GEMM1、GEMM2 使用匹配的配置。
3. 固定较优的 M tile，再对比 `GROUP_SIZE_M=1/2/4`。用全局读取量、L2 命中率及完整延迟判断遍历顺序的收益。
4. 在 `4435/512` 复测胜出配置。两组都有效后，再考虑将配置覆盖推广到相邻 token 区间。

代码入口：[MetaX GEMM 配置与 tile 选择](./src/flaggems_vllm/runtime/backend/_metax/ops/fused_moe.py)。

## P2：单独验证 `I=128` 的 pair GEMM1 路径

新版报告修正了 pair kernel 的适用范围。`M=4108/4435、I=128` 会运行 `_metax_pair_fused_moe_kernel`；最慢的 `4108/512` 走普通 `fused_moe_kernel`。调整 pair 是针对 `I=128` 的独立实验。

对索引 1 和 2 分别比较 `current` 与 `no_pair`，保持输入、tile、SiLU 融合方式及 GEMM2 配置一致。记录 GEMM1 延迟、完整 MoE 延迟和精度。两种形状都获益后，再收窄或移除该区间的 pair 分派。

~~~bash
for idx in 1 2; do
  python tools/tune_fused_moe_metax.py \
    --index "$idx" --dtype bf16 --stage gemm1 \
    --candidate current --candidate no_pair --print-config
done
~~~

## 验收口径

- **性能**：以完整 `fused_experts_impl` 的 BF16 延迟为准。固定设备、输入和软件环境，重复测量；首要目标为 `4108/512 ≤ 2.35 ms`，同时报告 `4435/512` 和 `16384/512` 的变化。
- **精度与回归**：候选配置通过精度对比后，跑完现有 10 个 BF16 和 10 个 FP16 生产用例。当前硬件计数器结论来自 BF16，FP16 的配置变更需要独立测量。
- **采集**：`mcTracer` 与 `mcProfiler` 分开运行，分别确认发射顺序和硬件计数器。最终加速比取常规 benchmark 的结果。

[完整实测报告](./fused_moe_metax_perf_report.md) · [完整算子 benchmark](./benchmark/test_fused_moe.py) · [单形状复现入口](./tools/run_moe_shape_once.py) · [IR 导出工具](./tools/profile_fused_moe_metax.py)
