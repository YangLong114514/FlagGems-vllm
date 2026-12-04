# FlagGems-vllm fused MoE(MetaX C550)性能分析报告

- 日期:2026-12-04
- 分支:`feat/fused-moe-metax-opt`(commit `cea5a59`)
- 硬件:MetaX C550(单卡测试,CUDA_VISIBLE_DEVICES 隔离)
- 软件:MACA 3.9.0.31,torch 2.10.0+metax3.9.0.8,vLLM 0.29.0 + vllm_metax(mcOpLib 0.4.14)
- 算子:`flaggems_vllm.fused_experts_impl`(`src/flaggems_vllm/runtime/backend/_metax/ops/fused_moe.py`)
- 基线:vLLM-MetaX 生产路径 `FusedMoEFactory` → mctlass `MacaGemmMoe`(`benchmark/test_fused_moe.py::metax_fused_moe_op`)

## 1. 测试方法

性能用例为 `benchmark/test_fused_moe.py` 中启用的 10 个生产 shape(Qwen3.6-35B-A3B
真实 prefill chunk,num_experts=256、hidden=2048、topk=8,intermediate_size ∈ {128, 512},
num_tokens ∈ {1036, 4108, 4435, 13422, 16384})。

1. 完整 benchmark:
   `pytest -v -s benchmark/test_fused_moe.py --record json --output benchmark_result_fused_moe.json`
   (kernel 模式,comprehensive 级别,bf16 + fp16,共 20 条用例,全部 SUCCESS)
2. Kernel 级 profiling:仓库自带 `tools/profile_fused_moe_metax.py`(triton do_bench +
   torch.profiler 设备侧 kernel 拆解),对全部 10 个 shape 逐一采集(bf16)。

说明:NCU(Nsight Compute)是 NVIDIA 专用工具,不支持 MetaX MACA 平台,因此 kernel 级
分析采用 torch.profiler + do_bench 方案;本次测试中厂商基线侧 vLLM 也提示缺少
`E=256,N=128,device_name=MXC550.json` 调优配置,基线同样跑在默认 config 上。

## 2. 完整 Benchmark 结果(SpeedUp = baseline / gems,>1 为 FlagGems 更快)

bf16(生产 dtype):

| num_tokens | inter | Torch/vLLM (ms) | FlagGems (ms) | SpeedUp |
|---:|---:|---:|---:|---:|
| 1036  | 128 | 0.474 | 0.574 | 0.827 |
| 4435  | 128 | 0.854 | 1.325 | 0.644 |
| 4108  | 128 | 0.776 | 1.238 | 0.627 |
| 13422 | 128 | 1.829 | 2.564 | 0.713 |
| 16384 | 128 | 2.149 | 2.910 | 0.739 |
| 1036  | 512 | 1.230 | 1.463 | 0.841 |
| 4435  | 512 | 2.471 | 4.195 | 0.589 |
| 4108  | 512 | 2.113 | 3.876 | **0.545(最差)** |
| 13422 | 512 | 5.612 | 7.067 | 0.794 |
| 16384 | 512 | 6.098 | 7.811 | 0.781 |

fp16:

| num_tokens | inter | Torch/vLLM (ms) | FlagGems (ms) | SpeedUp |
|---:|---:|---:|---:|---:|
| 1036  | 128 | 0.721 | 0.636 | 1.133 |
| 4435  | 128 | 1.394 | 2.842 | 0.491 |
| 4108  | 128 | 1.221 | 2.495 | 0.489 |
| 13422 | 128 | 3.139 | 2.537 | 1.237 |
| 16384 | 128 | 3.555 | 2.881 | 1.234 |
| 1036  | 512 | 1.784 | 1.681 | 1.061 |
| 4435  | 512 | 3.404 | 4.186 | 0.813 |
| 4108  | 512 | 2.913 | 3.748 | 0.777 |
| 13422 | 512 | 7.647 | 7.069 | 1.082 |
| 16384 | 512 | 8.697 | 7.871 | 1.105 |

要点:bf16(生产 dtype)10 个 shape 全部低于 0.9 验收线,区间 0.545–0.841;fp16 在
≥13422 tokens 的大 batch 上 FlagGems 反超(最高 1.237x),但 4108/4435 中档 shape 同样
塌陷(0.489/0.491)。

## 3. Kernel 级 Profiling(bf16,do_bench)

| idx | shape (T, I) | vendor (ms) | gems (ms) | speedup | vendor 有效算力 | gems 有效算力 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | 1036, 128  | 0.481 | 0.582 | 0.827 | 27.1 TFLOPS | 22.4 TFLOPS |
| 1 | 4435, 128  | 0.818 | 1.279 | 0.640 | 68.2 | 43.6 |
| 2 | 4108, 128  | 0.786 | 1.255 | 0.626 | 65.8 | 41.2 |
| 3 | 13422, 128 | 1.886 | 2.550 | 0.740 | 89.5 | 66.2 |
| 4 | 16384, 128 | 2.135 | 2.908 | 0.734 | 96.6 | 70.9 |
| 5 | 1036, 512  | 1.230 | 1.462 | 0.841 | 42.4 | 35.7 |
| 6 | 4435, 512  | 2.486 | 4.287 | 0.580 | 89.8 | 52.1 |
| 7 | 4108, 512  | 2.116 | 3.745 | 0.565 | 97.7 | 55.2 |
| 8 | 13422, 512 | 5.877 | 7.229 | 0.813 | 115.0 | 93.4 |
| 9 | 16384, 512 | 6.143 | 7.832 | 0.784 | 134.2 | 105.3 |

(有效算力 = 6·T·topk·H·I / 时延,仅 GEMM 部分。)

kernel 构成:

- 厂商基线:两个 mctlass `MacaGemmMoe` GEMM(gemm1 带 silu 融合 epilogue / gemm2 带
  router 权重缩放 epilogue)+ `moe_sum_vec_kernel` + `silu_and_mul` + `moe_align_block_size`。
  GEMM 合计约占设备时间 70–93%,tile 随 M 在 64×128×128 / 128×128×128 间切换。
- FlagGems:`fused_moe_kernel`(Triton)占设备时间 85–97%,`_qwen_moe_sum_kernel`
  与厂商 moe_sum 耗时基本持平(如 16384/128:2.04 ms vs 2.03 ms),align 系列
  4 个 stage 合计 <0.1 ms,可忽略。

关键发现 —— 4108/4435 中档 shape 的 kernel 路径不同:

- 这两个 shape(idx 1/2/6/7)走了 `_metax_pair_fused_moe_kernel` + `fused_moe_kernel`
  **双 GEMM kernel 串行**路径(48.6% + 40.5%),其余 shape 只有单个
  `fused_moe_kernel`。双 kernel 路径恰是 speedup 最低(0.565–0.640)的形状,
  pair kernel 没有带来收益反而多付一次 kernel 开销与更差的占用率。
- 大 token 档(13422/16384) gems GEMM 有效算力已接近厂商(93–105 vs 115–134 TFLOPS),
  差距主要在 GEMM 本身约 15–25%;小 token 档(1036)GEMM 差异不大,差距主要来自
  固定开销占比。

## 4. 结论与建议

1. bf16 生产 shape 全面未达标(<0.9),最差为中档 M(4108/4435)× inter=512 组合。
2. 优先排查 `_is_qwen_tp2_moe_shape` / `_apply_metax_measured_config` 在 M≈4k 档选择
   pair-kernel 路径的依据:profiling 显示该路径比单 kernel 慢约 30–40%,建议在这两个
   shape 上强制单 `fused_moe_kernel` 并重新调 BLOCK_M/BLOCK_N(num_warps/stages),
   或修 pair kernel 的负载划分。可复现命令:
   `python tools/profile_fused_moe_metax.py --index 6 --dtype bf16`
3. 大 M 档(13422/16384)与厂商差距 15–25%,方向是 GEMM tile/stage 调优
   (`tools/tune_fused_moe_metax.py`),以及参考厂商 gemm2 的 router-权重融合 epilogue,
   目前 FlagGems 侧单独的 `_qwen_moe_sum_kernel` 已和厂商持平,收益空间有限。
4. 数据复现:20 条用例的完整记录可用第 1 节的 `--record json` 命令重新生成
   (输出文件在 .gitignore 中,未入库);profiling 原始日志同样用第 1 节命令复现。
