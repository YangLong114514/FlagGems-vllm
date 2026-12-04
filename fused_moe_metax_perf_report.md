# FlagGems-vllm fused MoE(MetaX C550)性能分析报告

- 日期:2026-12-04(同日更新:新增 mcTracer / mcProfiler 硬件级分析,并修正初版中
  关于双 kernel 路径范围的结论)
- 分支:`feat/fused-moe-metax-opt`
- 硬件:MetaX C550(单卡测试,CUDA_VISIBLE_DEVICES 隔离)
- 软件:MACA 3.9.0.31,torch 2.10.0+metax3.9.0.8,vLLM 0.29.0 + vllm_metax(mcOpLib 0.4.14)
- 算子:`flaggems_vllm.fused_experts_impl`(`src/flaggems_vllm/runtime/backend/_metax/ops/fused_moe.py`)
- 基线:vLLM-MetaX 生产路径 `FusedMoEFactory` → mctlass `MacaGemmMoe`(`benchmark/test_fused_moe.py::metax_fused_moe_op`)

> 第 1–6 节保留首轮基线与硬件分析。第六轮 TLE 合入后的当前结果见第 7 节,
> 完整实现和实验决策见 `fused_moe_metax_optimization_plan.md` 第六轮。

## 1. 测试方法

性能用例为 `benchmark/test_fused_moe.py` 中启用的 10 个生产 shape(Qwen3.6-35B-A3B
真实 prefill chunk,num_experts=256、hidden=2048、topk=8,intermediate_size ∈ {128, 512},
num_tokens ∈ {1036, 4108, 4435, 13422, 16384})。

1. 完整 benchmark:
   `pytest -v -s benchmark/test_fused_moe.py --record json --output benchmark_result_fused_moe.json`
   (kernel 模式,comprehensive 级别,bf16 + fp16,共 20 条用例,全部 SUCCESS)
2. Kernel 级 profiling(全 10 shape):`tools/profile_fused_moe_metax.py`
   (triton do_bench + torch.profiler 设备侧 kernel 拆解,bf16)。
3. 时间线分析(mcTracer,对标 Nsight Systems):对代表性 shape
   (idx0=1036/128、idx7=4108/512 最差、idx9=16384/512 大 M 档)分别采集 gems 与
   vendor 的 api+stream trace,复现入口 `tools/run_moe_shape_once.py`:
   `mcTracer -t api,stream python tools/run_moe_shape_once.py --index <i> --impl <gems|vendor>`
4. 硬件计数器分析(mcProfiler,对标 Nsight Compute,位于
   `/data/hyy_mctriton/mcProfiler-ubuntu18.04/`):对 idx7、idx9 的 GEMM kernel
   采集 Summary/ISU/Memory/Workgroup-Memory 全套指标:
   `mcProfiler perf_exec --cmdline "python tools/run_moe_shape_once.py --index <i> --impl <impl>" --kernelname <fused_moe_kernel|MacaGemmMoe> ...`
   注意:mcProfiler 与 mcTracer 不能同时跑(性能计数器独占,dmesg 报
   `failed to alloc all perfcounter`)。

说明:NCU 是 NVIDIA 专用工具,不支持 MACA;沐曦对应工具链为 mcTracer(时间线)、
mcProfiler(kernel 计数器),更深的 cycle-trace 需商务渠道申请。本次测试中厂商基线侧
vLLM 提示缺少 `E=256,N=128,device_name=MXC550.json` 调优配置,基线同样跑在默认
config 上。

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

## 3. Kernel 构成(torch.profiler,bf16,do_bench)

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

- 厂商基线:两个 mctlass `MacaGemmMoe` GEMM(gemm1 带 silu 融合 epilogue / gemm2 带
  router 权重缩放 epilogue)+ `moe_sum_vec_kernel` + 独立 `silu_and_mul` +
  `moe_align_block_size`,GEMM 合计约占设备时间 70–93%。
- FlagGems:每次调用发射 **2 次** GEMM kernel(gemm1/gemm2,同一 kernel 名),
  占设备时间 85–97%;`_qwen_moe_sum_kernel` 与厂商 moe_sum 持平,align 4 个
  stage 合计 <0.1 ms,可忽略。
- **双 kernel 串行路径(`_metax_pair_fused_moe_kernel` + `fused_moe_kernel`)只出现在
  inter=128 且 M≈4k 的 idx1/idx2**(48.6%+40.5%);inter=512 的 idx6/idx7 仍是单个
  `fused_moe_kernel`(~96%)。〔修正:初版报告误将 idx6/7 也归入双 kernel 路径。〕

## 4. mcTracer 时间线分析(稳态迭代,us/迭代)

| shape (T, I) | 实现 | GEMM | moe_sum | silu | align+sort | 迭代总时长 | 设备空闲占比 |
|---|---|---|---:|---:|---:|---:|---:|
| 1036, 128 | gems   | 2×250.5 | 28.3 | (融合) | ~13 | ~545 | 2.6% |
| 1036, 128 | vendor | 205.0 + 151.1 | 32.3 | 19.3 | 17.7 | ~425 | **37.5%** |
| 4108, 512 | gems   | 2×1785.0 | 106.1 | (融合) | ~11 | ~3690 | 0.4% |
| 4108, 512 | vendor | 1089.2 + 750.9 | 113.3 | 80.9 | 38.6 | ~2073 | 1.4% |
| 16384, 512 | gems   | 2×3690.6 | 408.3 | (融合) | ~17 | ~7800 | 0.2% |
| 16384, 512 | vendor | 3055.6 + 2253.0 | 412.3 | 282.2 | 96.6 | ~6100 | 0.3% |

结论:

1. **除小 M 档的 vendor 外,两侧设备空闲均 <3%**,launch 开销与 kernel 间气泡可忽略,
   差距几乎 100% 来自 GEMM kernel 本体的执行效率。
2. 小 M 档(1036)vendor 有 37.5% 空闲(kernel 小、发射密集,host-bound),gems 因
   kernel 数少反而空闲低;这解释了为何该档 do_bench 差距(0.83)小于 GEMM 本体差距。
3. moe_sum 两侧完全一致(408 vs 412 @16384);gems 已把 silu 融合进 GEMM,而 vendor
   单独付 80–282 us 的 silu kernel——但即便如此 gems 仍慢,说明 GEMM 本体差距更大。

## 5. mcProfiler 硬件计数器分析(GEMM kernel 对比)

对最差 shape(idx7)与大 M 档(idx9)的 GEMM kernel 采集计数器。**两侧 MMA 指令数
完全相同**(idx7 均 ~296M,idx9 均 902M),即数学工作量一致,差距全部来自数据搬运
与流水线:

| 指标 | idx7 gems | idx7 vendor | idx9 gems | idx9 vendor |
|---|---:|---:|---:|---:|
| Compute busy duty | 66.7% | **85.4%** | 70.6% | **81.1%** |
| 有效带宽 (GB/s,峰值 1843) | 651 | 729 | 482 | 592 |
| MTE(搬运)指令数 (M) | 1560 | 1163 | 2652 | 2111 |
| BSM(共享内存)指令数 (M) | 202.6 | 76.8(**2.6×差**) | 506.5 | 229.8(**2.2×差**) |
| wsm_stall(共享内存停顿,Mcycles) | 531 | 59(**9×**) | 2047 | 170(**12×**) |
| vls_pipeline_stall (Mcycles) | 894 | 428(2.1×) | 2797 | 1488(1.9×) |
| 全局内存读 (GB) | 23.9 | 16.6(**+44%**) | 32.4 | 30.2 |
| VL1 命中率 | 87.7% | 88.7% | 90.2% | 88.6% |
| L2C 命中率 | 44.3% | 48.0% | 67.9% | 69.6% |

结论:

1. **瓶颈是共享内存子系统**:gems Triton kernel 的共享内存指令数是厂商的 2.2–2.6 倍,
   wsm_stall 高达 9–12 倍,直接导致 compute duty 低 10–19 个百分点。这通常对应
   Triton 侧额外的 smem round-trip(layout 转换 / 多余的 local_alloc-local_load)。
2. idx7 上 gems 全局内存读多 44%(23.9 vs 16.6 GB),权重/激活的 L2 复用更差
   (L2 命中 44.3% vs 48.0%),tile 调度(swizzle/grouped 遍历顺序)有改进空间。
3. 两侧都不是带宽受限(35–40% 峰值带宽),是**流水线停顿受限**;Roofline 上
   算术强度足够高(case_I 800+),提升空间在 compute duty 而非带宽。

## 6. 结论与建议

1. bf16 生产 shape 全面未达标(<0.9),最差为中档 M(4108/4435)× inter=512。
2. **首要优化方向是 Triton GEMM 的共享内存流水线**(第 5 节):减少 smem 指令与
   wsm_stall —— 检查 `fused_moe_kernel` 生成代码中的 `ttg.convert_layout` /
   `ttg.local_alloc` 往返,调整 num_stages 双缓冲,参考厂商 mctlass 的
   MacaMoeMmaMultistage 结构。可复现:
   `mcProfiler perf_exec --cmdline "python tools/run_moe_shape_once.py --index 7 --impl gems" --kernelname fused_moe_kernel`
3. idx1/idx2(inter=128、M≈4k)的 pair-kernel 双 kernel 路径为负收益,建议在该区间
   退回单 kernel 并重新调 BLOCK_M/N;这与第 5 节的 smem 问题是两个独立问题。
4. idx7 的 L2 复用差距(+44% 全局读)可通过 tile swizzle / grouped launch 顺序优化。
5. 大 M 档(13422/16384)差距 15–25%,随 compute duty 提升(66.7→85.4%)有望自然
   收敛;moe_sum/align 等辅助 kernel 已与厂商持平,无优化价值。
6. 数据复现:benchmark 用第 1 节命令;mcTracer trace 与 mcProfiler 报告(Roofline/
   停顿/访存流向 PNG+txt)可用第 1 节命令重新生成(输出在 /tmp,未入库)。

## 7. 第六轮当前结果:TLE fast path(PR1471,GPU2)

第六轮在保留普通 Triton 回退的前提下,合入显式异步拷贝、shared-memory 软件流水、
`iglp/sched_bound` 和 layout tuning。以下为一轮完整 BF16 benchmark,SpeedUp 使用
同轮 vendor / FlagGems;完整 runner 不固定逐 shape 随机种子。

| M/I | vendor(ms) | FlagGems(ms) | SpeedUp |
|---|---:|---:|---:|
| 1036/128 | 0.516864 | 0.663552 | 0.7789 |
| 4435/128 | 0.825344 | 0.971776 | 0.8493 |
| 4108/128 | 0.755712 | 0.855808 | 0.8830 |
| 13422/128 | 1.842688 | 2.141184 | 0.8606 |
| 16384/128 | 2.136832 | 2.407680 | 0.8875 |
| 1036/512 | 1.217792 | 1.328256 | 0.9168 |
| 4435/512 | 2.476544 | 2.686976 | 0.9217 |
| 4108/512 | 2.093056 | 2.174080 | 0.9627 |
| 13422/512 | 5.719424 | 5.477120 | **1.0442** |
| 16384/512 | 6.102528 | 6.279168 | 0.9719 |

- Qwen 平均 SpeedUp:第五轮 **0.7539** → 第六轮 **0.9077**。
- I=512 五档全部 ≥0.9,13422/512 超过厂商;I=128 仍全部低于 0.9。
- 固定 seed 42 的 `4108/512`:旧路径 2.934 ms / 0.717×,TLE 多进程为
  2.182–2.222 ms / 0.945–0.962×;来源实现为 2.190 ms / 0.965×。
- `1036/128` 固定 seed 下旧路径 0.657 ms、TLE 0.662 ms,基本持平;来源实现
  0.624 ms,仍存在未定位差距。
- 在 TLE 上重试前五轮方法后,只有 `13422/128` GEMM1 GROUP8→4 稳定快约
  0.46%;w8/s4 超 64 KiB shared memory,unfuse 和第五轮 GEMM2 宽 tile 均回退。

验收:PR1471 与默认环境精度各 20 项通过;PR1471 BF16、默认环境 BF16+FP16 完整
benchmark 均通过。默认环境 BF16 平均 0.7543,回退路径保持原性能水平。当前结论
不声称所有生产 shape 已达到 0.9,后续重点是 I=128。
