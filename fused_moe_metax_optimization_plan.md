# MetaX C550 Fused MoE 优化建议

基于 `feat/fused-moe-metax-opt` 分支 `a0ec0e3` 的[实测性能报告](./fused_moe_metax_perf_report.md)。分析对象为 BF16 `fused_experts_impl`，硬件为沐曦 C550，生产形状固定 `E=256、H=2048、topk=8`。加速比按「vLLM-MetaX 完整算子耗时 ÷ FlagGems-vllm 完整算子耗时」计算。

第三轮生产配置的 BF16 完整 benchmark 为 `4108/512 = 0.719×`、`4435/512 = 0.784×`。第四轮两个实验已执行完毕(计数器定位延迟掩盖机制、尾块路线被缩放探针证伪),见[第四轮实验结果](#第四轮实验结果2026-12-04-实机gpu2-独占seed-42)。

## 首轮优化目标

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

## 首轮实验结果(2026-12-04 实机,C550)

按 P0→P2 全部实机执行,工具:`tools/tune_fused_moe_metax.py`(新增 `--seed` 固定路由输入)、
`tools/profile_fused_moe_metax.py --dump-ir`、mcTracer/mcProfiler。

### 已落地:P0+P1 合并产出新配置,覆盖 `M∈[4097,8191]、I=512`(bf16)

44 个候选全量 sweep(流水线/stages/scenario/GROUP_M/BLOCK tile/SDK 系)中,唯一稳定胜出者:

```
gemm1/gemm2: BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_M=1, warps=4, stages=2
gemm1: UNFUSE_SILU=True(silu 交还给独立 kernel,与厂商结构一致)
```

已写入 `_apply_metax_measured_config`(`src/flaggems_vllm/runtime/backend/_metax/ops/fused_moe.py`),
只作用于 bf16、E=256、topk=8、I=512、M∈[4097,8191];区间外(如 M=16384)实测该配置
有害(9.78 vs 7.93 ms),故严格限定区间。

完整 benchmark 前后对比(bf16,SpeedUp = 厂商/FlagGems):

| shape | 改动前 | 改动后 | 变化 |
|---|---:|---:|---|
| 4108/512(首要目标) | 0.545(3.876 ms) | **0.611(3.376 ms)** | GEMM 提速 13% |
| 4435/512(相邻验证) | 0.589(4.195 ms) | **0.635(3.864 ms)** | 提速 8% |
| 其余 8 个 bf16 shape | — | 变化 <±2% | 无回归 |
| 10 个 fp16 shape | — | 变化在运行间噪声内 | 无回归(改动仅 bf16 分支) |

精度:`tests/test_fused_moe.py` 20 项通过(`test_quant_offsets_promote_past_int32`
在本机基线上同样 Aborted,属既有平台问题,与本次改动无关,已排除)。

距 0.9× 目标(≤2.35 ms)仍差 1.03 ms,共享内存停顿(P0 的 wsm_stall 9×)只收敛了一部分,
需要 kernel 结构级改动(见下文"遗留")。

### P0.2 IR 检查结论

idx7 两次发射的 TTGIR:gemm1 含 4 处 `ttg.local_alloc`/`ttg.local_load` + 1 处
`ttg.convert_layout`,gemm2 各 2 处;shared 用满 64 KB,regs 206–208、无 spill。
额外的共享内存往返确实存在,与 mcProfiler 的 BSM 指令 2.6×/wsm_stall 9× 相互印证。

### P0.3 num_stages/流水线对比结论

固定 tile 与 warps 的对比:`single_stage`、pipeline `cpasync/cpasync-mixed`、
`pipeline_load1`、`scenario_reduceSmemUsage/fullstage/roll` **全部持平或更差**;
`GROUP_SIZE_M=2/4/8` 无稳定收益。即停顿不是简单调 stages 能解决的。

### P2 结论:pair 路径是正收益,保留

`M=4108/4435、I=128` 上 `no_pair` 明显更差(idx1:0.46× vs 0.64×;idx2:0.48× vs 0.64×)。
文档原假设( pair 为负收益)不成立,该区间分派维持现状。

### 测量注意事项(重要)

- `current` 配置在同 seed、同输入下跨进程波动可达 3.67–5.43 ms(疑与分配地址/L2 状态
  有关),而 sdk 系配置与厂商基线跨进程稳定(±0.3%)。**结论只采纳跨进程可复现的差值**,
  单次 sweep 排名不可信。
- mcTracer 与 mcProfiler 不可并发(计数器独占,并发会杀掉被测进程)。
- tune 脚本已加 `--seed`;对比实验建议固定 seed 且每个候选跨进程复测。

## 第二轮优化建议

**先在首轮胜出配置上重新分解耗时，再决定改哪一个 GEMM。** 以 `2b4ffe4` 为代码基线，保留 BF16、`I=512`、`4097 ≤ M ≤ 8191` 的 `128×128×64 / 4 warps / 2 stages` 配置和独立 SiLU。`I=128` 的 pair 路径已经通过 A/B 验证，应作为回归项。首轮对 stages、pipeline 和 `GROUP_SIZE_M` 的扫描已有结果，第二轮优先测试内核结构。

| 角色 | BF16 形状（M/I） | 首轮完整算子 | 第二轮判断依据 |
|---|---|---|---|
| 主目标 | 4108/512 | 3.376 ms，0.611× | 按原目标 2.35 ms 仍需节省约 1.03 ms（30%）。以当轮同机厂商耗时除以候选耗时，验证能否达到 0.9× |
| 相邻验证 | 4435/512 | 3.864 ms，0.635× | 相同改动能否在另一个路由分布上复现收益 |
| 区间外回归 | 16384/512 | 原配置约 7.8 ms | 首轮胜出配置外推到此形状时曾变慢。保留原分派，与当轮基线复测 |

### 实验一：按真实发射拆开 GEMM1、SiLU 和 GEMM2

1. 用同一份输入分别跑当前 FlagGems 和厂商生产入口，按稳态迭代记录 GEMM1、独立 SiLU、GEMM2、归约及整次前向。通过发射顺序和权重形状识别阶段：GEMM1 为 `[256,1024,2048]`，GEMM2 为 `[256,2048,512]`。拆出 SiLU 后，两段 GEMM 都可能显示 `FUSE_SILU=False`；仅按 kernel 名称或该标志会混淆两段耗时。
2. 分进程运行 mcTracer 与 mcProfiler。给每段记录每次发射的耗时、MMA/BSM 指令数、`wsm_stall`、compute busy duty、全局读量和 L2 命中率，并保存配置、TTGIR、寄存器数和共享内存用量。计数器按相同数量的稳态发射对齐，同时看 BSM/MMA，避免把累计次数差异当成优化收益。
3. 原报告的 **9× 共享内存停顿**及 **+44% 全局读量**来自此前的对照，文档尚无首轮改动前后逐阶段计数器表。用本轮实测填上这两项再归因。将 GEMM1 与独立 SiLU 的合计耗时也列出，避免把工作移到另一个 kernel 误判为整算子提速。

固定输入的当前配置和 IR 可分别用以下命令复查。只有调优脚本已有 `--seed`；跨工具严格对照时，应让采集入口加载同一份输入，或在生成路由前显式设相同种子并核对每个专家的路由计数。

~~~bash
python tools/tune_fused_moe_metax.py --index 7 --dtype bf16 --candidate current --seed 42 --print-config
python tools/profile_fused_moe_metax.py --index 7 --dtype bf16 --dump-ir /tmp/metax_moe_round2_idx7
~~~

### 实验二：消除耗时最大阶段的一次共享内存往返

优先检查 GEMM1。首轮 idx7 的 IR 中，GEMM1 有 4 处 `local_alloc/local_load`，GEMM2 有 2 处；静态出现次数不能直接换算为延迟。若实验一显示 GEMM2 的可回收耗时更大，就先处理 GEMM2。

- **定位。** 从目标阶段的 `tl.dot` 向前追踪 A、B 的 load、转置和布局转换，标清哪些操作在 K 循环内重复，哪些只发生在输出阶段。选一处可消除的往返，记录对应的 TTGIR 和机器指令。
- **对照。** 保持 tile、路由、2 stages、SiLU 位置和另一阶段不变，只调整一个操作数的加载布局，使其直接满足 dot 所需布局，或把循环不变量移出 K 循环。比较转换是否实际消失，以及 BSM/MMA、停顿和阶段耗时是否一起下降。同步检查 64 KB 共享内存约束与寄存器溢出。
- **取舍。** 若阶段提速而完整 MoE 持平，检查独立 SiLU、中间结果读写和其他阶段的耗时变化。按完整算子收益决定是否保留。若该阶段即使追平厂商也补不齐目标差额，将剩余毫秒数分配给下一阶段。

### 实验三：读量差距仍大时，再试按专家复用权重

固定上一步胜出的布局。先记录每个专家的有效路由数、对齐后行数和实际 tile 数，区分填充带来的工作量与相同权重 tile 的重复读取。随后只改变程序块遍历顺序，尝试让同一专家、同一 N tile 的相邻 M 块复用权重。用全局读取字节数、每条有效路由读量、L2 命中率和完整延迟作对照。首轮普通 `GROUP_SIZE_M=2/4/8` 未获稳定收益；仅在新顺序确实降低读量且还有明显调度开销时，再评估 persistent GEMM2。

### 复测与交付

- 每个候选在相同种子和输入下与 `2b4ffe4` 交替运行，使用多个独立进程报告中位数和波动范围；确认后再换种子检查路由敏感性。用常规 benchmark 计算完整算子加速比，另外保存 profiler 数据用于解释变化。
- 对候选运行完整算子的精度用例 `test_fused_moe_vs_ref` 和 `test_fused_moe_vs_vllm`，并覆盖两个目标形状。全量回归 10 个 BF16 和 10 个 FP16 生产用例，单列 `I=128` 的 pair 形状及大 M。已有 `test_quant_offsets_promote_past_int32` 平台中止独立记录。
- 结果表每行标明 shape、dtype、提交、候选、同轮厂商耗时、GEMM1/SiLU/GEMM2 分项、完整耗时及加速比。阶段归因和端到端收益都能跨进程复现后，再更新生产分派。

[计数器与时间线报告](./fused_moe_metax_perf_report.md) · [MetaX 实现](./src/flaggems_vllm/runtime/backend/_metax/ops/fused_moe.py) · [完整算子精度用例](./tests/test_fused_experts_impl.py)

## 第二轮实验结果(2026-12-04 实机,代码基线 `2b4ffe4`)

三个实验已执行。对主目标 BF16 `4108/512`，已测候选未取得可复现的进一步收益，保留首轮生产分派。共享内存写入路径是优先核查的后端差异，证据见实验二。tune 脚本新增 `--set [STAGE.]KEY=VALUE`
即席覆盖参数。

### 实验一:逐阶段耗时与计数器(idx7 = 4108/512,bf16,seed 42)

mcTracer 稳态分解(us/迭代,多进程复测):

| 阶段 | FlagGems(首轮配置) | 厂商 | 比值 |
|---|---:|---:|---:|
| GEMM1(N=1024,K=2048) | 1859.5 | 1111.0 | 1.67× |
| SiLU(独立 kernel) | 84.2 | 81.7 | 1.03× |
| GEMM2(N=2048,K=512) | 1336.8 | 762.3 | 1.75× |
| moe_sum | 105.5 | 112.8 | 0.94× |
| align/fill | 12.8 | 38.3 | 0.33× |
| **完整算子** | **3399** | **2106** | 1.61× |

mcProfiler `--per-kernel` 逐发射计数器(gems 与厂商各 4+ 稳态实例取均值;两段 GEMM 按
MMA 数区分,GEMM1 ≈ 25M、GEMM2 ≈ 12.4M,两侧 MMA 相同):

| 指标 | gems GEMM1 | 厂商 GEMM1 | gems GEMM2 | 厂商 GEMM2 |
|---|---:|---:|---:|---:|
| compute busy duty | 53.6% | **75.0%** | 45.8% | **64.1%** |
| 有效带宽 GB/s | 594 | **984** | 434 | **769** |
| wsm_stall (M cycles) | 37.8 | **4.0(9.5×)** | 19.5 | **3.0(6.6×)** |
| vls_pipeline_stall (M) | 19.0 | 17.6 | 29.2 | 21.8 |
| BSM 指令 (M) | 9.9 | 6.2(1.6×) | 5.7 | 3.1(1.8×) |
| 全局读 GB | 1.28 | 1.27(持平) | 0.58 | 0.60(持平) |
| L2 命中率 | 51% | 52% | 53% | 56% |

要点:首轮的「+44% 全局读量」在新配置下**已消失**(两段读量与厂商持平);剩余差距
集中在 wsm_stall(6.6–9.5×)与 compute duty(低 18–21 个百分点)。

### 实验二：已测变体未改善完整延迟，共享内存写入路径差异突出

TTGIR 确认 K 循环已是标准流水(cp → smem 双缓冲 → local_load 直达 dot_op → dot),
唯一的 `convert_layout` 在 epilogue(mma→blocked,每 program 一次,非热点)。在此之上
尝试的 12 个结构变体(seed 42,与同进程 current 交替测量,current 跨 12 进程稳定于
3.414–3.423 ms):

| 候选 | 完整算子 ms | 结论 |
|---|---:|---|
| warp_specialize(两段/仅 gemm2) | 3.416 / 3.412 | 持平 |
| no_swap / persistent / persistent_group4 | 3.416 / 3.712 / 3.711 | 持平或更差 |
| num_warps=8 | 3.570 | 更差 |
| bk32_s3 / bk32_s4(两段) | 12.57 / 9.77 | 显著更差 |
| gemm2 单独 bk32_s3 / s4 | 5.41 / 5.30 | 显著更差 |
| bn64_bk32_s4 / bn256_bk32_s2 | 21.8 / 16.5 | 显著更差 |
| gemm1 bk128_s1 | 4.91 | 更差 |
| persistent_flatten | OOM(smem 98KB>64KB) | 不可用 |

Workgroup Memory 计数器显示，两侧 smem load 均为 7.9 cycles/条，采集到的 bank conflict 均为 0。厂商的 WG-store 计数为 0，Triton 侧则记录到显式 store，平均为 7.7 cycles/条。这与两条实现采用不同的数据搬运指令路径相符。确定厂商实际使用的指令需要核对 ISA 和计数器事件定义；量化显式 store 对总延迟的贡献需要受控 A/B。首轮的 `pipeline=cpasync` 候选实测更慢，单靠开关名称也无法判定生成了哪种指令。

### 实验三：当前主目标的全局读量已接近厂商

新配置下 idx7 两段 GEMM 的全局读量分别为 1.28/1.27、0.58/0.60 GB（FlagGems/厂商），L2 命中率相近。当前证据支持降低 idx7 上 L2 遍历顺序的优先级。已测 persistent GEMM2 完整耗时为 3.71 ms，current 为 3.42 ms。

### 验收与回归

idx7 专项实验沿用首轮生产分派，调优工具新增 `--set`。其他形状随后落地的配置见下节。首轮已通过 20 项精度检查及 10×bf16 + 10×fp16 回归。`I=128` pair 形状未触碰。`test_quant_offsets_promote_past_int32`
平台中止维持既有记录。

### 结论与下一步

1. 分阶段 trace 中，`4108/512` 两段 GEMM 分别落后厂商 748.5 和 574.5 µs，合计 1.323 ms；完整算子差距为 1.293 ms。辅助阶段的差异很小。
2. 在该 shape 保留首轮配置。后续实验以逐阶段计数器和完整延迟为验收依据，优先验证显式共享内存写入的代价。
3. GEMM2 的 K=512，比 GEMM1 的 K=2048 短。若消除写入路径差异后 GEMM2 仍偏慢，再检查流水线启动、收尾及路由权重写回各占多少时间。

## 其余 shape 推广(2026-12-04 实机,同日第二轮追加)

对剩余 7 个 bf16 shape 并行跑全候选 sweep(seed 42),候选收益普遍 ≤1.3%,逐项做跨进程
复测 + **空操作对照**(配置不变的 adhoc 候选排同一位次,测得位次效应 ≤0.2%),仅落地
跨进程可复现且超过噪声底的三项:

| 落地项 | 范围(bf16,E=256,topk=8) | 收益 |
|---|---|---|
| GROUP_SIZE_M=4 | I=128,M==4108 或 M≥8192 | 4108/128 延迟 1.238→1.206 ms;16384/128 2.910→2.893 ms |
| UNFUSE_SILU(gemm1) | I=512,8192≤M≤16383(16384 实测有害,排除) | 13422/512 7.067→6.983 ms |

未落地项及原因:`scenario_roll`(idx3 有效但 idx1 上剧烈不稳定)、idx0 `no_pair`
(配置等价于 current,差异无法对应代码变化,判为测量噪声)、idx1/idx9 各候选
(≤0.7%,未过噪声底)、I=512 的 GROUP_M(idx8 实测有害 7.46 vs 7.16)。

落地后全量 bf16 benchmark(GPU2 干净复测,20 项精度通过,fp16 无变更):

| shape | 首轮后 | 本轮后 | 备注 |
|---|---:|---:|---|
| 1036/128 | 0.827 | 0.818 | 未改配置,噪声 |
| 4435/128 | 0.644 | 0.625 | 未改配置,噪声(pair 路径保留) |
| 4108/128 | 0.627 | 0.624(延迟 1.238→1.206 ms) | GROUP4 生效,vendor 同轮也快了 |
| 13422/128 | 0.713 | 0.728 | GROUP4 |
| 16384/128 | 0.739 | 0.739(延迟 2.910→2.893 ms) | GROUP4 |
| 1036/512 | 0.841 | 0.832 | 未改配置,噪声 |
| 4435/512 | 0.635 | 0.654 | 首轮配置 |
| 4108/512 | 0.611 | 0.606(延迟 3.376→3.400 ms) | 首轮配置,噪声 |
| 13422/512 | 0.794 | **0.800**(延迟 7.067→6.983 ms) | UNFUSE_SILU |
| 16384/512 | 0.781 | 0.776 | 未改配置(该区间配置实测有害) |

**测量环境警告**:本机 GPU1 上厂商基线自身会退化 25–30%(4435/512 厂商 2.49→3.20 ms),
疑似被其他负载占用或降频;正式数字一律以 GPU2 复测为准。并行跑多个 benchmark/调优
进程也会互相污染(曾把 idx2 测成 2.13 ms,单独复测 1.236 ms),验收测量必须独占设备。

## 调参收敛后的决策

**暂停 C550 上同一批 tile、warps、stages 和调度开关的全量扫描，保留已验证配置。** GPU2 最新完整 BF16 benchmark 为 `4108/512 = 0.606×`、`4435/512 = 0.654×`。其他形状仍有过可复现的小收益，例如 `4108/128` 从 1.238 降到 1.206 ms。不同形状应分别作决策。逐阶段 WG-store 数据来自 `4108/512`，对 `4435/512`、`I=128` 和 FP16 的归因仍需各自验证。

### 4K 档需要从 GEMM 节省多少时间

同一次 `4108/512` BF16 trace 中，GEMM1 和 GEMM2 共耗时 **3.1963 ms，占完整 3.399 ms 的 94.0%**。其余阶段合计约 0.203 ms。即使假设其余阶段全部免费，只要两段 GEMM 耗时不变，完整算子相对同轮厂商的上限也只有 **2.106 / 3.1963 ≈ 0.659×**。从当前水平追到 0.9×，必须减少 GEMM 阶段的实耗。这一预算包括影响 GEMM 的输入布局、有效 tile 数和输出写回。

| 按同轮 trace 估算 | 可节省时间 | 完整算子预计达到的加速比 |
|---|---:|---:|
| 仅 GEMM1 追平厂商，其他阶段保持当前耗时 | 0.749 ms | 0.79× |
| 仅 GEMM2 追平厂商，其他阶段保持当前耗时 | 0.575 ms | 0.75× |
| 达到 0.9× 的目标 | 1.059 ms | 完整延迟需降至 2.340 ms |

GEMM1 的绝对差距最大，适合先动。若辅助阶段耗时维持当前水平，两段 GEMM 合计需降低约 **33%**，相当于收回两段与厂商差距（1.323 ms）的约 **80%**。共享内存写入与等待是首要候选原因。WG-store 和 `wsm_stall` 计数无法单独说明有多少等待处于关键路径。对 `4435/512` 先补同样的逐阶段 trace，再制定该形状的预算。

### 下一轮只优化 Triton GEMM

所有候选都通过 FlagGems 的 Triton 路径执行，固定 `FLAGGEMS_METAX_NATIVE_MOE_MODE=off`，用 trace 确认两段 GEMM 的实际发射。厂商实现只在独立基线运行中计时，供同轮归一化及计数器对照。

1. **先做 GEMM1 的源码对照。** 在当前独立 SiLU 配置下，把通用 Triton GEMM1 和 MetaX Triton GEMM1 接入相同的路由、对齐及输出布局，保持 SiLU 和 GEMM2 相同。早期通用实现的单段微测发生在首轮优化之前，需与当前版本重测。若完整延迟稳定下降，比较两版 K 循环的操作数加载、dot 和写回，只把验证有效的源码改动引入 MetaX 实现。
2. **针对 GEMM1 的数据搬运写一个单变量变体。** 先将 A 的路由行加载、B 的专家权重加载分别映射到 TTGIR 和 ISA，确认显式共享内存写入来自哪一侧。优先在可定位的一侧修改加载方式。例如对 K 连续的权重，以物理 `[N,K]` 顺序加载后用 Triton 转置送入 dot，与当前按逻辑 `[K,N]` 加载的路径对照。保持权重存储、tile、路由和累加精度一致。比较两版生成指令、WG-store、BSM/MMA、stall、寄存器和阶段耗时。若生成相同机器码，结束这个变体。
3. **为 GEMM2 单独做短 K 路径。** 当前 K=512、BLOCK_K=64，每个 tile 只有 8 个 K 步。先用 ISA 区分主循环内的搬运等待和末尾 drain、路由权重乘法及写回。若等待集中在循环尾，试验显式分开最后一个 K 步的 Triton 写法；若指令差异集中在写回，则只调整累加器到输出 tile 的布局。每次只改一处，保持路由加权语义和输出精度，记录 GEMM2 与完整算子延迟。

在独占 GPU2 上固定输入与 seed，交替运行当前版、候选版并跨进程复测，随后换 seed 检查路由敏感性。以完整 BF16 算子可重复提速为准，同时检查两段耗时、数值精度及区间外回归。某个变体若只降低计数器，就记录结果并回到仍占绝对耗时的阶段。

## 第三轮：GEMM 层正面优化(2026-12-04 实机,代码基线 `90b1745`)

按「下一轮只优化 Triton GEMM」的三个方向执行。本轮**推翻了第二轮"调参空间已穷尽"的结论**:
差距的主要来源之一是扫描网格漏掉了 `128×128×64 + 8 warps + 4 stages` 这个组合。
`4108/512` 从 0.618× 提升到 **0.717×**,`4435/512` 从 0.667× 提升到 **0.774×**,
`4435/128` 从 0.659× 提升到 **0.685×**(均 GPU2 独占、seed 42、跨进程两轮确认)。

### 实验一：通用 vs MetaX Triton GEMM1 源码对照

三层结论:

1. **仓库内通用 kernel 与 MetaX kernel 在 bf16 普通路径上逐行一致**(diff 仅
   `INT32_DOWN`(int8 专用)与 `WARP_SPECIALIZE`(仅 pair 路径生效)),不存在可移植的源码差异。
2. **vLLM 上游通用 kernel 的唯一实质差异是 `USE_TD` tensor-descriptor 路径**
   (A 行走 `desc.gather`,B 按物理 `[N,K]` 序 `desc.load` 后 `.T` 送入 dot)。
   实测 MetaX Triton 3.6.0 后端**不支持 `tl.make_tensor_descriptor`**:最小复现中
   描述符 load 与 gather 两种形式均在 `make_mlir` 阶段 `PassManager::run failed`。
   该路径在 C550 上不可编译,与 kernel 写法无关,属后端能力缺口。
3. **但整体对照暴露了配置漏洞**:通用 vLLM Triton 完整实现(默认配置)idx7 全程
   3020 µs,比当时 tuned 的 MetaX 路径(3415 µs)快 12%。逐 kernel 对比
   (torch profiler)定位到两段 GEMM(2784 vs 3204 µs),辅助 kernel 互有胜负、
   合计相当。转储双方实际生效配置:通用实现两段均为 `128×128×64/w8/s3`,
   而我们 tuned 的是 `w4/s2`——**历轮扫描网格从未包含 128×128×64 的 w8/s3+ 组合**。

### 配置发现:w8/s4(本轮主要收益)

在同一 seed、同一测量流程下对 idx7 扫描 warps×stages:

| 配置(两段同参,gemm1 保持 UNFUSE_SILU) | 完整耗时 | 加速比 |
|---|---:|---:|
| 128×128×64 w4 s2(原生产) | 3.409–3.428 ms | 0.616–0.619× |
| 128×128×64 w8 s3 | 3.126 ms | 0.674× |
| **128×128×64 w8 s4(新生产)** | **2.935–2.948 ms** | **0.716–0.719×** |
| 128×128×64 w8 s5 | 3.045 ms | 0.693× |
| 128×128×64 w4 s4 | 8.605 ms | 寄存器溢出,崩溃性回退 |

分阶段:w8/s3 时 gemm1 单独贡献 −0.20 ms、gemm2 单独 −0.08 ms;s4 在两者之上再 −0.18 ms。
w8/s4 已超过通用 vLLM Triton 实现(3.018 ms)。

同批证伪的变体(idx7,均带正确性校验):`no_defer`(3.150 ms,略差)、
`GROUP_SIZE_M=2/4`(2.996/3.045 ms,差)、gemm1/gemm2 分级 stages(s4/s3、s3/s4 均差于同 s4)、
gemm1 `BN=256/BK=32`(3.826 ms)、gemm1 `BN=64`(3.458 ms)、`pipeline=cpasync`(6.359 ms)、
`WARP_SPECIALIZE`(2.932 ms,普通路径不生效,与 w8/s4 同二进制的噪声对照,±0.5%)。
BM=256、gemm1 BK=128、gemm2 BN=256、w16 均超出 64KB 共享内存或 512 线程上限,不可编译。

### 实验二：物理 [N,K] 装载 + 转置变体(B_TRANS_LOAD)

在 MetaX kernel 普通路径加入 `B_TRANS_LOAD` 开关(按物理 `[N,K]` 序装载 B 后
`tl.trans` 送入 dot,权重存储/tile/路由/累加精度不变):

| 变体(w8/s4 之上) | 完整耗时 |
|---|---:|
| 基线 w8/s4 | 2.948 ms |
| gemm1 B_TRANS_LOAD | 4.297 ms |
| gemm2 B_TRANS_LOAD | 3.422 ms |
| 两段 B_TRANS_LOAD | 4.604 ms |

三组转置变体均使完整算子变慢，生产配置继续关闭 `B_TRANS_LOAD`。要分解其中的布局转换开销，还需对照生成指令与阶段计时。

### 实验三:GEMM2 短 K 路径

GEMM2(K=512,BK=64,8 个 K 步)的候选:`BK=128`(4 步)与 `BN=256` 超共享内存
不可编译;`BK=32 s6` 4.369 ms(大幅回退);分级 stages 均差于两段同 s4;
`no_defer` 把路由权重乘法从归约移回 GEMM2，完整耗时从 3.126 变为 3.150 ms。两组 `DIRECT_SUM` 都关闭，生产阈值为 `1 << 60`，因此这次对照只评估了加权位置。
GEMM2 维持与 GEMM1 同参的 `128×128×64/w8/s4`。

### 新预算(w8/s4 后,idx7,per-launch 计时)

| 阶段 | FlagGems | 厂商 mctlass | 差距 |
|---|---:|---:|---:|
| GEMM1 | 1578 µs | 1110 µs | +468 µs |
| GEMM2 | 1139 µs | 766 µs | +373 µs |
| 辅助(silu/moe_sum/align) | ~210 µs | ~230 µs | −20 µs |

两段 GEMM 合计差距从第二轮的 1323 µs 缩至 **841 µs**，辅助阶段合计已快约 20 µs。第三轮分段计时将差距定位到 GEMM。共享内存写入仍是候选原因，已有 WG-store 与 `wsm_stall` 详细计数来自旧配置 `w4/s2`。

### 推广与生产变更

w8/s4 按形状逐一验证(不与 4K I=512 区间外共享):

| shape | 原配置加速比 | w8/s4 | 决策 |
|---|---:|---:|---|
| 4108/512 | 0.617–0.619× | **0.717–0.719×** | 落地 |
| 4435/512 | 0.667× | **0.774–0.775×** | 落地(同一 4K 区间) |
| 4435/128 | 0.659× | **0.685×** | 落地(M==4435 专用,两段 w8/s4) |
| 1036/512 | 0.844× | 0.841× | 维持原配置 |
| 13422/512 | 0.822× | 0.770× | 维持原配置 |
| 16384/512 | 0.780× | 0.731× | 维持原配置 |
| 1036/128 | 0.816× | 0.820× | 维持原配置(噪声内) |
| 4108/128 | 0.634× | OOM(BK=128 s4 超 smem) | 维持原配置 |
| 13422/128 | 0.745× | 0.593× | 维持原配置 |
| 16384/128 | 0.742× | 0.596× | 维持原配置 |

生产变更(`_apply_metax_measured_config`,仅 bf16/E=256/topk=8):
1. I=512、M∈[4097,8191] 两段 `128×128×64/w4/s2` → `128×128×64/w8/s4`,gemm1 保持 UNFUSE_SILU;
2. I=128、M==4435 两段 warps/stages → w8/s4(tile 不变)。

调优工具新增 `--candidate adhoc_no_defer`(adhoc 覆盖 + 关闭 router-weight defer 的组合对照)。
kernel 新增 `B_TRANS_LOAD` 实验开关(默认关闭,见实验二)。

### 验收(生产配置落地后,GPU2 独占,2026-12-04)

精度 20 项通过(`test_quant_offsets_promote_past_int32` 平台中止维持既有排除)。
完整 benchmark(`benchmark/test_fused_moe.py --record json`):

| shape | bf16 加速比(本轮前 → 后) | fp16 加速比 |
|---|---|---|
| 1036/128 | 0.82 → 0.793 | 1.116 |
| 4435/128 | 0.63 → **0.683** | 0.610 |
| 4108/128 | 0.62 → 0.632 | 0.570 |
| 13422/128 | 0.73 → 0.745 | 1.254 |
| 16384/128 | 0.74 → 0.745 | 1.245 |
| 1036/512 | 0.83 → 0.840 | 1.059 |
| 4435/512 | 0.65 → **0.784** | 0.810 |
| 4108/512 | 0.61 → **0.719** | 0.776 |
| 13422/512 | 0.80 → 0.809 | 1.061 |
| 16384/512 | 0.78 → 0.777 | 1.108 |

区间外形状全部在噪声内持平,无回归。fp16 路径本轮未触碰(w8/s4 改动仅在 bf16 分支生效),
4435/128、4108/128 的 fp16(0.61/0.57)是既有差距,可复用本轮方法单独扫一轮。

### 后端能力记录

MetaX Triton 3.6.0 的 tensor descriptor load/gather 最小复现在 `make_mlir` 失败，可独立反馈编译器团队。已测的转置、短 K 分块和流水线候选未超过生产配置。保留 `128×128×64/w8/s4` 作为两个 4K、I=512 形状的对照，暂停重复扫描已有组合。

## 第四轮优化建议

**目标是减少两段 Triton GEMM 的实际耗时。** 按第三轮 `4108/512` 的单次发射均值求和，FlagGems 约 2.927 ms，厂商约 2.106 ms。达到 0.9× 需要降到约 2.340 ms，还差约 **587 µs**。辅助阶段总共约 210 µs，主要收益必须来自 GEMM。这个预算来自阶段计时，最终加速比仍按同轮完整算子 benchmark 计算。对 `4435/512` 单独采集并计算预算。

### 实验一：测清新配置改变了什么

在同一 C550 上用同一份 BF16 输入、权重和路由，比较 `w4/s2`、`w8/s4` 和厂商基线。两组 Triton 保持 tile、SiLU 位置和路由加权方式相同。先用 mcTracer 按真实发射分别记录 GEMM1、GEMM2 和完整延迟；另起进程用 mcProfiler 采集同等数量的稳态发射。按每次发射列出 MMA、WG-store、BSM/MMA、`wsm_stall`、计算忙碌率，与两版 Triton 的 K 循环 ISA 对齐，核对加载、共享内存写入和等待指令。

若写入指令数相近而阶段耗时下降，检查新流水线是否减少等待或改善计算与搬运的重叠。若新配置仍有明显等待，先在耗时差距较大的 GEMM1（468 µs）定位对应指令，再做单变量源码对照。计数器用来选实验，能回收多少微秒以阶段耗时和完整延迟为准。

### 实验二：先数专家尾块，再决定是否缩小尾块

`4108×8/256 ≈ 128.4` 是每个专家的平均路由数。当前 M tile 为 128，部分有效的尾块会屏蔽无效行的 A 加载，仍按整块执行 dot。例如一个专家有 129 条路由，第二块只有 1 条有效行。该例说明值得检查的边界；实际发生频率要从路由数据读取。

1. 对 `4108/512`、`4435/512` 用多个 seed 统计每个专家的路由数 `n_e`、尾块有效行数直方图和填充行数。以 `Σ(128 × ceil(n_e / 128) − n_e)` 核对总填充量，估算缩小短尾块能少算多少行。若短尾块罕见或可省计算量很小，结束该实验。
2. 若短尾块集中，先只为 GEMM1 实现 Triton 对照：满块沿用当前 128 行 kernel，短尾块按统计结果选择较小 M tile。显式传递匹配的专家、块偏移和有效行元数据，保持输出路由顺序，GEMM2 继续用原分派。记录实际 MMA 数及耗时，把元数据准备和额外 kernel 发射计入完整延迟。只有 GEMM1 的净收益可重复，才在 GEMM2 验证同一方案。

两项实验均固定 `FLAGGEMS_METAX_NATIVE_MOE_MODE=off` 并核对实际发射，厂商路径只用于独立基线。独占 GPU2，交替运行当前版与候选版，跨进程报告完整延迟中位数和波动。候选须在目标形状上通过现有精度测试，收益跨 seed 可复现，并完成区间外 BF16 和既有 FP16 回归后再改生产分派。

[MetaX Triton GEMM 与生产分派](./src/flaggems_vllm/runtime/backend/_metax/ops/fused_moe.py) · [单形状调优入口](./tools/tune_fused_moe_metax.py) · [完整算子 benchmark](./benchmark/test_fused_moe.py)

## 第四轮实验结果(2026-12-04 实机,GPU2 独占,seed 42)

两个实验均执行完毕。本轮无生产配置变更;`run_moe_shape_once.py` 新增
`--seed` / `--set KEY=VALUE`,mcTracer 与 mcProfiler 三组对照(w8/s4、w4/s2、厂商)
使用完全相同的输入与路由。

### 实验一：新配置改变了什么——延迟掩盖,而非路径消除

mcTracer 稳态 per-launch(µs/迭代,与 torch profiler 一致):

| 阶段 | w4/s2 | w8/s4 | 厂商 mctlass |
|---|---:|---:|---:|
| GEMM1+GEMM2 合计 | 3203 | 2737 | 1885(1116+768) |
| 辅助合计 | ~220 | ~220 | ~230 |

mcProfiler per-kernel(gemm1,三方 grid 均为 4088 WG、MMA 指令数均 24.99M、
全局读均 ~1.27 GB——工作量与访存量完全一致):

| 计数器(gemm1) | w4/s2 | w8/s4 | 厂商 |
|---|---:|---:|---:|
| AP MMA Duty | 38.3% | 44.8% | 63.6% |
| wsm_stall | 37.5M | 54.1M | **4.1M** |
| vls_pipeline_stall | 19.3M | 63.3M | 17.4M |
| WG-store 指令 | 3.42M | 3.61M | **0** |
| BSM 指令 | 9.86M | 13.37M | 6.25M |
| Compute busy Duty | 53.0% | 59.6% | 75.2% |

结论:w8/s4 的 −466 µs 来自**延迟掩盖**(8 warps + 更深的装载发射重叠把
MMA duty 抬高 6.5 个百分点),而不是消除显式 smem store——store 指令数反而
略增,wsm_stall 绝对值更高,只是被并行度盖住了。厂商在同工作量下 wsm_stall
只有我们的 1/13,WG-store 为 0(硬件异步拷贝直通 smem)。

ISA/TTGIR 对齐(两版配置的 gemm1):均无 async-copy 类指令;装载路径均为
`ldg`(全局)→ 寄存器 → 显式 `store addrspace(3)`;TTGIR `local_alloc` 均为
`2×128×64 + 2×64×128` 双缓冲——**num_stages=4 并未加深 smem 缓冲(后端钳制
为 2 缓冲)**,这同时解释了 s4 为何不超 64KB 共享内存。w8/s4 与 w4/s2 的
差别只在调度/发射重叠,装载指令路径同构。

含义:配置层可挤的"延迟掩盖"空间已基本到位;mma_duty 44.8% → 63.6% 的剩余
差距与 WG-store 路径一一对应,只能由后端修复(异步拷贝 lowering 或
tensor-descriptor 支持)收回。

### 实验二：专家尾块——统计显著,但缩放探针证伪缩小路线

尾块统计(idx6/idx7,4 个 seed):`4108/512` 的 EM=49280 中 16416 行(**33%**)
是填充,`4435/512` 为 **40%**;尾块呈双峰——约 55% 专家 `n_e∈(128,160]`,
尾块仅 1–32 有效行,其余专家尾块 98–128 行。按文档标准属于"值得做"的情形。

但 EM-缩放探针(合成路由、同权重、同卡 A/B)证伪了缩小尾块的前提:

| 合成路由(idx7) | EM | 块数 | 完整耗时 |
|---|---:|---:|---:|
| 真实路由(seed 42) | 49280 | 385 | 2.934 ms |
| 平衡 128/129(总对数相同) | 45056 | 352 | 2.994 ms |
| 半数 token | 32768 | ~330 | 2.857 ms |
| 集中尾块 | 32896 | 257 | 2.631 ms |

行数 −9%(平衡)时间不变、行数 −33%(半数 token)仅 −3%:两段 GEMM 是
**权重装载/延迟约束**,不是 MMA 行数约束。缩小尾块不减少块数,每块仍流式
读整个专家权重,预期收益 ≈0,按停止条件结束该实验。唯一有效变量是块数
(集中尾块 −33% 块数 → −10%,来自 L2 权重重读减少),但反向验证
`BM=256` 统一块(块数减半)实测 14.1 ms,寄存器压力导致灾难性回退,
合并块方向不可行。

附带确认:厂商 mctlass 的 grid、MMA 指令数、全局读量与我们的 kernel 完全
一致(4088 WG / 24.99M / ~1.28 GB),差距全部在流水线效率,不在工作量。

### 本轮结论

1. 生产配置维持 `128×128×64/w8/s4`(4K I=512 区间),无变更、无回归风险。
2. 剩余 841 µs GEMM 差距的两个充分条件都已钉死:同一工作量下 wsm_stall 13×
   与 WG-store 0-vs-3.6M;配置与 Triton 源码手段已收敛。
3. 给编译器团队的输入新增两条硬数据:tensor-descriptor 在 make_mlir 崩溃的
   最小复现;`num_stages>2` 时 smem 缓冲被钳制为 2(local_alloc 不随 stages
   增长),流水加深只发生在调度层。
4. 下一步可选:fp16 的 4K 形状(0.57–0.61×)按本轮方法扫一轮;或推动
   mctlass/native GEMM 封装路线。

## 第五轮：FlagTree PR1471(TLE/CommonIR)评估(2026-12-04 实机,GPU2 独占)

评估环境 `/workspace/FlagGems-vllm/.ci/flagtree-pr1471-venv`(flagtree
0.7.0+metax.git1add122d,triton 3.6.0,venv 未做任何改动;其中 flaggems_vllm
为 editable 安装,指向本仓库当前分支)。

### PR 与本算子相关的功能

MetaX CommonIR(tile dialect)与 TLE 显式原语:`tle.gpu.alloc/copy/set_layout`、
`tle.gpu.metax.async_copy_global_to_local`(硬件异步拷贝)、`gvm_arrive`/
`barrier_shared`(显式同步)、`iglp`/`sched_bound`(指令调度控制)、autolayout。

### 直接验证结果

1. **现有生产 kernel 在新编译器下性能不变**:idx7 完整算子 2.943 ms(conda
   Triton 2.942 ms);`tl.make_tensor_descriptor` 依旧 `make_mlir` 失败。
   PR 不改变 `tl.load` 路径的 codegen,autolayout 对存量 kernel 无影响。
2. **TLE 异步拷贝首次在 Triton 层可用**:手写双缓冲 MoE GEMM1 数值正确
   (rel 1.66e-3,与基线一致),TTGIR 生成 `ttg.async_copy_global_to_local`,
   LLIR 生成 `llvm.mxc.ldg.bsm.v8i16` + `gvm_arrive`。两个关键坑:
   带 mask 的拷贝被标量化为 i16(需改用钳位行号替代掩码);B 物理 `[N,K]`
   布局必须给 smem buffer 显式 K 连续 swizzle 布局才能向量化——这正是
   `B_TRANS_LOAD` 在纯 Triton 里无解的转置问题,TLE 的显式布局可以表达。
3. **但手写流水性能未达标**:BK=64 双缓冲超出 64KB 共享内存(后端在显式
   buffer 之外多分配 16KB);BK=32 与 A/B 混合版本(4.6 ms)均远慢于生产
   kernel(1.58 ms)。手动 barrier 放置与级数轮换需要 `iglp`/`sched_bound`
   级别的调度调优,属于编译器团队的 kernel 编写工作,不是配置级改动。
4. **编译器团队的 TLE fused MoE 参考实现**(PR 分支
   `KernelLLM/FlagTree@commonir-tle-layout-autotune` 的
   `test/CommonIR/tle/17-fused_moe.py`)在同 venv 下 I=128 4K 档达 0.74×;
   **在 conda Triton 下数字完全一致**(1.035 vs 1.030 ms)→ 其收益全部来自
   档位表与流水线结构,与 PR 编译器特性无关。

### 落地:参考档位移植(bf16,4108/128)

移植参考实现的 M∈(3072,4096] 档:gemm1 pair `128×64×64/w8/s3` +
gemm2 `128×256×32/w8/s3`(替代 pair `w4/s2` + gemm2 `128×128×128/w8/s1`):

| shape | 原配置 | 参考档位 | 决策 |
|---|---:|---:|---|
| 4108/128 | 0.627–0.633× | **0.731–0.734×**(4 进程复测) | 落地 |
| 4435/128 | 0.685×(现 w8/s4) | 0.683–0.693× | 维持(噪声内) |
| 13422/128 | 0.741× | 0.618× | 维持 |
| 16384/128 | 0.745× | 0.631× | 维持 |
| 1036/128 | 0.813× | 0.814× | 维持 |
| 4108/512(gemm2 换 128×256×32) | 0.719× | 0.625× | 维持 |

分解(4108/128):gemm1 单独换档 0.665×、gemm2 单独换档 0.685×,近似可加。

### 结论

1. PR1471 解决的是**能力**问题——Triton 层首次能表达异步拷贝与显式 smem
   布局(第四轮确认的两个后端缺口的正面回应);尚未解决**性能**问题——
   手写流水距自动流水 3–7×,需要编译器团队的调度经验,建议将本实验的
   微基准(BK=64 smem 超额 16KB、barrier 开销、mask 标量化)反馈给
   FlagTree 团队。
2. 本轮实际性能收益来自其参考实现的档位表:`4108/128` 0.63× → **0.73×**。
3. 精度与全量回归见下节验收;生产变更仅 `_apply_metax_measured_config`
   的 M==4108 I=128 分支。

### 验收(生产配置落地后,GPU2 独占)

精度 20 项通过。完整 benchmark:bf16 `4108/128 = 0.737×`(上一轮 0.632×),
其余 bf16 形状与上轮持平(噪声内);fp16 未触碰,`4108/128`、`4435/128`
本轮观测为 0.684/0.669(上轮 0.570/0.610,配置未变,波动原因未查明,
倾向于厂商基线侧波动,后续以多轮中位数为准)。

## 第六轮：TLE 手写流水合入与旧优化方法复测(2026-12-04 实机,GPU2 独占)

> 本节保留第六轮历史决策。第七轮已按要求撤回本节唯一保留的 `13422/128` GROUP4
> 微调,恢复来源实现的 GROUP8;当前代码与后续实验见第七轮。

代码基线为 `f45b361`。TLE 实现来自 `/workspace/FlagGems-vllm` 的
`643a1cc` + `fused_moe_metax_optimization_20261204.patch`(SHA-256
`07934109ce94dc10c6805fb54fd1532d0b2e8b7cf4e21c3d129a7a1f4aa12cc0`)。
测试继续使用第五轮的 PR1471 venv,未修改该环境。

### TLE fast path 合入方式

1. 移植 `_metax_tle_gemm1/_metax_tle_gemm2`、异步拷贝、显式 shared-memory
   slot、`iglp/sched_bound` 和 `layout_tune` launcher。AST 对照确认 10 个移植函数
   与来源实现一致。
2. 在原 `_apply_metax_measured_config` 之后增加 Qwen BF16 专用覆盖,只处理本轮
   10 个生产 shape。普通编译器下 `fused_moe_tle_available()` 为 False,第一至五轮
   配置原样保留;FP16 不进入 TLE 路径。
3. dispatch 保留 `DIRECT_SUM`、persistent 和普通 Triton kernel。GEMM1/GEMM2 的
   `BLOCK_SIZE_M` 不同时,GEMM2 重新执行 `moe_align_block_size_no_tle`,避免复用
   不匹配的 token sort。
4. 没有采用来源仓库删除 native/persistent、关闭 FP16 benchmark 等无关改动。

### 最终 BF16 完整 benchmark

下表为 GROUP4 微调落地后的完整一轮;SpeedUp = 同轮 vendor / FlagGems。原版本延迟
来自第五轮 `bench_r5_bf16.json`,只用于观察各 shape 的变化;完整 runner 不固定逐
shape 随机种子,严格 A/B 见后文。

| M/I | 原 FlagGems(ms) | 第六轮 vendor(ms) | 第六轮 FlagGems(ms) | SpeedUp |
|---|---:|---:|---:|---:|
| 1036/128 | 0.604416 | 0.516864 | 0.663552 | 0.7789 |
| 4435/128 | 1.206016 | 0.825344 | 0.971776 | 0.8493 |
| 4108/128 | 1.066496 | 0.755712 | 0.855808 | 0.8830 |
| 13422/128 | 2.507008 | 1.842688 | 2.141184 | 0.8606 |
| 16384/128 | 2.895872 | 2.136832 | 2.407680 | 0.8875 |
| 1036/512 | 1.461760 | 1.217792 | 1.328256 | 0.9168 |
| 4435/512 | 3.319808 | 2.476544 | 2.686976 | 0.9217 |
| 4108/512 | 2.942848 | 2.093056 | 2.174080 | 0.9627 |
| 13422/512 | 7.059712 | 5.719424 | 5.477120 | **1.0442** |
| 16384/512 | 7.848320 | 6.102528 | 6.279168 | 0.9719 |

Qwen 10-shape SpeedUp 算术平均由第五轮 **0.7539** 提升至 **0.9077**。I=512 五档
全部达到 0.9,13422/512 反超厂商;I=128 仍未达标,范围为 0.7789–0.8875。

### 固定 seed 42 对照与来源实现差距

- `4108/512`:旧路径 2.934170 ms / 0.7168×;初合 TLE 2.221632 ms / 0.9454×,
  后续进程为 2.182–2.189 ms / 0.9597–0.9624×。来源实现同卡同 seed 为
  2.190438 ms / 0.9648×,已处于同一水平。
- `1036/128`:旧路径 0.656873 ms,合入版 0.662227 ms,差约 0.8%,即完整表中的
  表面回退不是稳定代码回退。来源实现同 seed 为 0.624491 ms,仍有约 6% 的绝对
  延迟差距;双方 TLE 函数和有效配置一致,原因尚未定位,不宣称该 shape 已对齐。

### 第一至五轮有效方法在 TLE 基线上复测

| shape | 方法 | TLE 基线 | 候选结果 | 决策 |
|---|---|---:|---:|---|
| 4108/512 | TLE GEMM1 w8/s4 | 2.182 ms | 所有 layout 候选需 96 KiB smem | 不可编译 |
| 4108/512 | TLE GEMM2 w8/s4 | 2.185 ms | 所有 layout 候选需 96 KiB smem | 不可编译 |
| 4108/512 | 普通 unfuse GEMM1 + TLE GEMM2 | 2.189 ms | 5.526 ms | 回退 |
| 4108/128 | 两段 GROUP4 | 0.858148 ms | 0.857501 ms | 0.08%,噪声 |
| 4108/128 | 第五轮 GEMM2 128×256×32/w8/s3 | 0.857374 ms | 0.984941 ms | 回退 14.9% |
| 13422/128 | TLE GEMM1 GROUP8→4 | 2.239 ms | 2.229 ms | **保留** |
| 16384/128 | TLE GEMM1 GROUP1→4 | 2.379591 ms | 2.379628 ms | 持平 |
| 13422/512 | 普通 unfuse GEMM1 + TLE GEMM2 | 5.474 ms | 9.003 ms | 回退 |

`13422/128` GROUP4 在三个独立进程均快约 0.46%:2.2397→2.2294、
2.2395→2.2292、2.2390→2.2284 ms,因此只落地这一处。结论是普通 Triton 时代的
w8/s4、宽 GEMM2 tile 和 unfuse 收益不能叠加到 TLE 手写流水;TLE 下 w8 还会把
shared-memory 需求从 64 KiB 推至 96 KiB。

### 验收与残余问题

1. PR1471 环境精度 20 项通过,BF16 完整 benchmark 1 passed;默认 conda 环境精度
   20 项和 BF16+FP16 benchmark 也通过。默认环境 BF16 平均 0.7543、FP16 平均
   0.9429,确认旧编译器回退路径有效。FP16 配置未修改,既有 4K I=128 波动仍需多轮
   中位数观察。
2. AST 解析与 `git diff --check` 通过;环境未安装 pre-commit/black,未为此安装依赖。
3. 最终代码只改 `fused_moe.py`,未跟踪 benchmark 输出、日志和用户工具。
4. 当前仍非全 shape 达标:I=128 是后续重点,尤其 `1036/128` 需用同进程、同输入的
   逐 GEMM kernel 对比定位与来源实现的差距。第六轮未重新采集 mcProfiler。

## 第七轮：回到来源 TLE 基线并验证新优化方向(2026-12-05 实机,GPU2)

本轮按要求撤回我们在来源实现上额外保留的调参。第六轮唯一落地的
`13422/128` TLE GEMM1 `GROUP_SIZE_M=4` 已恢复为来源值 **8**。普通编译器回退、
FP16、persistent/direct-sum 和两段 GEMM block-M 不匹配时重新对齐属于整合所需逻辑,
不属于性能调参,继续保留。后续内核实验中,64×32 dot 和继续合并 next-K 等待均被否决;
BM64 提前读取 B2/B3、减少两次 barrier 的方案通过验证并保留。

### 固定 seed 定位与 layout 核查

`1036/128`、seed 42 的 mcTracer 稳态结果(每次 20 个迭代,时间单位为 us)如下:

| 实现 | GEMM1 | GEMM2 | 激活 | sum | 结论 |
|---|---:|---:|---:|---:|---|
| 来源 TLE 基线 | 338.202 | 151.219 | 已融合 | 28.595 | GEMM1 是主瓶颈 |
| 第七轮 BM64 流水 | 260.160 | 151.002 | 已融合 | 28.685 | GEMM1 快 23.1% |
| mctlassEx vendor | 208.499 | 151.539 | 24.320 | 37.722 | 两段 GEMM 中差距集中在 GEMM1 |

来源 TLE GEMM1 比 vendor 对应 GEMM 慢约 130 us;第七轮将差距缩小到约 52 us,
GEMM2 基本持平。融合激活和较快的 sum 只能抵消一部分差距,优化重点是 GEMM1 本体。

CommonIR layout autotune 在该 shape 生成 40 个候选。固定同一输入,强制切换独立
kernel 调优中最快的 4 个候选,并做 7 轮完整算子交错测量:

| layout 独立测量(us) | 完整算子 7 轮中位数(ms) | 决策 |
|---:|---:|---|
| 341.760(默认选中) | 0.542720 | 保留 |
| 341.888 | 0.542208 | 仅快 0.09%,属于噪声 |
| 349.952 | 0.550912 | 更差 |
| 350.464 | 0.551168 | 更差 |

默认选择已经处于最佳档,不能通过固定另一个现成 layout 获得实质收益。

### 新候选 keep/revert 记录

除 layout 使用上述交错测量外,首轮候选使用仓库 tune 工具,同进程、同输入、
seed 42;每个候选都做数值检查。

| shape | 唯一主要变化 | 基线(ms) | 候选(ms) | 决策 |
|---|---|---:|---:|---|
| 1036/128 | GEMM2 改为 128×128×128 TLE,并重新对齐 | 0.618739 | 0.836221 | 回退,慢 35.1% |
| 1036/128 | TLE GEMM1 BK 128→64 | 0.629145 | 0.629266 | 持平 |
| 1036/128 | TLE GEMM1 w4→w8,BK=128 | 0.621387 | 所有候选需 80 KiB smem | 不可编译 |
| 1036/128 | TLE GEMM1 w8,BK=64 | 0.607223 | 1.191394 | 回退,慢约 96% |
| 1036/128 | shared-memory slot 改为只读 load | 0.607–0.630(历史进程范围) | 0.623243 | 无稳定收益,回退 |
| 1036/128 | BM64 禁用手写 `iglp` | 0.542720(9 轮中位数) | 0.555520 | 回退,慢 2.36% |
| 1036/128 | 32×32 dot 改为 64×32 dot | 0.541952(9 轮中位数) | 0.584704 | 回退,慢 7.9% |
| 1036/128 | 提前读 B2/B3,删除前两次 barrier | 0.541568(7 轮长 warmup 中位数) | **0.462080** | **保留,快 14.7%** |
| 1036/128 | 再把 next-K 两次等待合为一次 | 0.462336 | 0.438272 | rel_l2=0.709,立即回退 |

`iglp` 和 64×32 dot 对照分别执行了 9 轮完整算子交错测量;原调度优于禁用版本,
64×32 的独立 GEMM1 最优 layout 也由约 341.5 us 增至 384.5 us,vendor 的 warp tile
不能直接照搬到当前流水。只读 load 数值正确,但只落在原实现波动范围内,不保留。

最终保留项只在 Qwen `M=1036` 的两条 BM64 GEMM1 路径启用。每个 K tile 在发起下一轮
拷贝前把当前 B2/B3 读入寄存器,删除这两次读取前的 `gvm_arrive+barrier_shared`;后续
next-K 同步保持不变。输出与原路径逐位一致。`1036/512` 的 7 轮交错中位数为
1.325568→1.324416 ms,约快 0.09%,无回退。继续删除第三次等待虽然更快,但结果错误,
不属于有效优化。

本轮 mcProfiler 使用 `--kernelname _metax_tle_gemm1` 时,生成的 `mcProfiler.json`
中 `kernelnames=[]`,实际采到的是输入初始化 kernel;这些计数器已全部弃用,不能用于
判断 TLE GEMM1。mcTracer 时间线和完整算子测量不受该问题影响。

### 最终回归与当前结果

PR1471 venv 保持只读,测试命令为:

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=src:. FLAGGEMS_METAX_NATIVE_MOE_MODE=off \
  python -m pytest -q tests/test_fused_moe.py -k "not quant_offsets_promote_past_int32"
# 20 passed, 1 deselected

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=src:. FLAGGEMS_METAX_NATIVE_MOE_MODE=off \
  python -m pytest -q benchmark/test_fused_moe.py --dtypes bfloat16 \
  --record json --output /tmp/moe_context_fix/bench_bf16.json
# 1 passed
```

下表使用修复 DeviceContext 泄漏后的 runner,vendor 和 FlagGems 均在无残留
DeviceContext 的相同环境下计时:

| M/I | vendor(ms) | 当前 FlagGems(ms) | SpeedUp |
|---|---:|---:|---:|
| 1036/128 | 0.427264 | 0.462336 | **0.9241** |
| 4435/128 | 0.818944 | 0.977152 | 0.8381 |
| 4108/128 | 0.758272 | 0.858880 | 0.8829 |
| 13422/128 | 1.824640 | 2.177280 | 0.8380 |
| 16384/128 | 2.137472 | 2.396928 | 0.8918 |
| 1036/512 | 1.218304 | 1.330560 | 0.9156 |
| 4435/512 | 2.558464 | 2.712576 | 0.9432 |
| 4108/512 | 2.091264 | 2.175744 | 0.9612 |
| 13422/512 | 5.766528 | 5.499392 | **1.0486** |
| 16384/512 | 6.096384 | 6.291456 | 0.9690 |

Qwen 10-shape 平均 **0.9212**,修复前受污染口径为 0.9067;两者差异包含测试口径修正,
不能全部归为 kernel 收益。`1036/128` 的 FlagGems 延迟为 0.462336 ms,与同进程受控
结果一致;SpeedUp 由污染口径的 0.7763 修正为 0.9241。BM64 GEMM1 的独立 kernel 收益
仍由长 warmup 交错测量和 mcTracer 证明:338.202 us 降至 260.160 us。其余 shape 的
来源 TLE 配置保持不变。

### 标准 runner 与固定 seed 结果矛盾的根因

后续受控实验确认,差异不是 `do_bench` 参数、输入是否被 vendor 修改或持续运行导致的
降频,而是 MetaX vendor 入口泄漏了 PyTorch 全局设备模式:

- `benchmark/base.py` 对每个 shape 先测 vendor,再测 FlagGems。
- `benchmark/test_fused_moe.py::metax_fused_moe_op` 调用
  `torch.set_default_device(hidden_states.device)` 后没有退出该 DeviceContext。
- `_build_metax_layer` 的 `finally` 用 `set_default_device(previous)` 恢复到 CPU 也不等价于
  退出模式;只有 `torch.set_default_device(None)` 或正确嵌套的 `with torch.device(...)`
  才能恢复原执行方式。

同一输入、同一进程中,不运行 vendor,只切换设备模式即可完全复现并恢复:

| 状态 | 原 BM64 路径(ms) | 优化 BM64 路径(ms) |
|---|---:|---:|
| 初始,无 DeviceContext | 0.541696 | 0.462592 |
| `set_default_device("cuda")` | 0.626048 | 0.620672 |
| `set_default_device(None)` | 0.541952 | 0.462592 |

DeviceContext 给后续 torch 调用增加 host 开销,掩盖了 78 us 的 GEMM1 收益。一次 vendor
调用即可触发,不需要完整跑完 vendor benchmark;输入 tensor 的 version 均未变化。

修复仅修改 MetaX 测试适配代码,不改 `benchmark/base.py` 公共计时逻辑:删除 MetaX 入口的
全局 default-device 设置,将 `_build_metax_layer` 的 layer 构建和权重处理放入局部
`with torch.device(...)`;正式 vendor `apply` 与 FlagGems 均在无残留 DeviceContext 下
计时,保证两侧口径一致。

真实 vendor 调用前,原/优化路径为 **0.541440/0.462336 ms**;调用后为
**0.541696/0.462336 ms**,默认设备保持 CPU。泄漏已消除,优化收益在标准 runner 中也能
体现。修复后的完整 BF16 结果即本节上表,原始 JSON 为
`/tmp/moe_context_fix/bench_bf16.json`;完整 benchmark 1 passed,精度 20 passed、
1 deselected。修复前的跨进程完整表不再作为该优化的最终验收依据。


## 第八轮：BM64 数据依赖导向的选择性等待(2026-12-07,GPU2)

本轮从 `c55a007` 新建 `exp/fused-moe-metax-bm64-pipeline`,按 Slot 的 RAW/WAR
依赖重新检查 Prologue 和稳态 K 循环。最终只保留 `SELECTIVE_GVM_WAIT`,在 Qwen
`M=1036` 的 BM64 `EARLY_B_LOAD` 路径启用;BM128、GEMM2 和其他 shape 不变。

### 独立 modulo 与部分双缓冲实验

先实现独立 BM64 modulo kernel:当前轮 A0/A1/B0–B3 全部保存在寄存器,集中发起
下一轮拷贝,稳态使用一次 RAW 等待和一次 WAR barrier,不增加 Shared Memory。数值正确,
但完整 `1036/128` 为 0.470 ms,慢于当前 0.462 ms;移除旧 `iglp/sched_bound` 后约
0.4695 ms,仍未反超,因此独立 kernel 未保留。

随后尝试 B2/B3 部分双缓冲。BK128 下逻辑 Shared Memory 从 48 KiB 增至 64 KiB,但后端
实际要求 80–96 KiB,超过 64 KiB 硬件上限,所有 layout 候选均不可编译。BK64 虽能容纳,
但运行时 Slot 版本即使改为全量 `gvm_arrive(0)` 仍有错误结果,早期低延迟和 NaN/错误
数据全部作废。最终不保留任何双缓冲或 BK64 改动,也不把错误同步方案计为收益。

### 最终保留的 DAG 调整

BK128 下每次 async copy 对应两个 outstanding 请求。Prologue 共六次拷贝,首次等待由
`gvm_arrive(0)` 改为 `gvm_arrive(8)`:只等待最早的 A0/B0 两个拷贝完成,允许
A1/B1/B2/B3 的八个请求继续执行;原有第二次等待仍保证其余数据在使用前完成。

稳态第一次 next-K 等待前,A0(next)、B0/A1/B1/B2(next) 共十个请求。等待阈值由 0
改为 2,只等待 A0/B0/A1/B1 所需的八个请求,让 B2 的最后两个请求与后续 Dot 重叠。
第二次 `gvm_arrive(0)+barrier_shared` 完全保留,保证 B2/B3 在下一轮提前读取前完成,
A1/B1 的可见性也由两次 barrier 覆盖。该方案没有删除必要同步,也没有改变 Slot 生命周期。

### 控制变量结果

`1036/128`、seed 42、1000 ms warmup/100 ms rep、同进程交错测量:

| 版本 | 轮数 | 中位数(ms) | 相对上一版 |
|---|---:|---:|---:|
| 第七轮 EARLY_B_LOAD | 7 | 0.462336 | 基线 |
| 仅稳态选择性等待 | 7 | 0.446208 | 快 3.49% |
| 再加 Prologue 选择性等待 | 5 | **0.445440** | 快 0.17%,累计快 3.65% |

同进程原/新路径输出逐位一致。`1036/512` 五轮中位数为 1.323008→1.322496 ms,
约 0.04%,属于持平,无明显回退。

mcTracer 对开关两侧分别采集 20 个稳态迭代。GEMM1 中位数由 715.776 us 降至
695.936 us,减少 19.84 us(2.77%),与完整算子约 16.9 us 的收益一致。两侧均为
254 registers/thread、65536 bytes Shared Memory、49% mtreg occupancy,资源占用未增加。
trace 环境下的绝对时间不与 do_bench 混用;此前会误命中初始化 kernel 的 mcProfiler
数据未用于本轮结论。

### 完整验收

PR1471 venv 保持只读,精度测试 **20 passed,1 deselected**,完整 BF16 benchmark
**1 passed**。完整 runner 的 `1036/128` 为 0.447232 ms、SpeedUp **0.9519**,第七轮
修复 DeviceContext 后为 0.462336 ms、0.9241。十档平均 SpeedUp 为 **0.9257**,上一轮
为 0.9212;其他未改 shape 存在跨进程波动,不把其延迟差异归因于本优化。原始数据为
`/tmp/moe_pipeline/bench_bf16.json`,有效 trace 位于
`/tmp/moe_pipeline/mctracer/trace_{before,after}_valid`。
