# MetaX C550 Fused MoE 优化建议

基于 `feat/fused-moe-metax-opt` 分支 `a0ec0e3` 的[实测性能报告](./fused_moe_metax_perf_report.md)。分析对象为 BF16 `fused_experts_impl`，硬件为沐曦 C550，生产形状固定 `E=256、H=2048、topk=8`。加速比按「vLLM-MetaX 完整算子耗时 ÷ FlagGems-vllm 完整算子耗时」计算。

第二轮从提交 `2b4ffe4` 起步。最新决策基于 `9854c3a` 的实机记录，见[调参收敛后的决策](#调参收敛后的决策)。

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

**还有多少值得追？** 用同一次 idx7 trace 的厂商 2.106 ms 和 FlagGems 3.399 ms 估算，达到 0.9× 需降到 2.340 ms，即节省 1.059 ms。若只把 GEMM1 提到厂商速度，其余阶段原样，推算约为 2.651 ms（0.79×）；只追平 GEMM2 约为 2.825 ms（0.75×）。要靠两段 GEMM 达标，约需收回已观测 GEMM 差距的 80%。这是对照预算，不是 native 或编译器改动的实测收益。

| 决策 | 下一项有区分力的实验 | 如何决定是否继续 |
|---|---|---|
| **验证编译器归因** | 提取 idx7 两段 GEMM 的最小复现，固定输入、路由、布局、tile、输出语义及工具链版本。交付 TTGIR、两侧 ISA 和逐发射计数器；确认 WG-store、全局到共享内存搬运以及相应 wait/barrier 的实际指令。让后端团队比较原 lowering 与仅改变搬运路径的版本。 | 观察 WG-store、BSM/MMA、`wsm_stall`、阶段时间和完整延迟是否同步下降。厂商的 WG-store 事件计数为零，具体的搬运指令仍需查 ISA。stall cycles 与其他管线可重叠，不能逐周期折算成可回收的毫秒数。若 store 消失但耗时持平，转查同步和流水线尾部。 |
| **现有 Triton 实现做一次有边界的对照** | 之前独立 GEMM1 微测中通用 Triton 曾快于 MetaX 专用实现；使用首轮已拆出 SiLU 的当前配置，在相同路由、对齐和输出布局下只替换 GEMM1，保留同一个 SiLU 和 GEMM2。同时复测 idx7、idx6 的完整结果。 | 通用 GEMM1 若保留显式 store 且仍能稳定提速，说明即使保持当前后端也有可回收的实现差距；若独立计时优势在完整路径消失，就结束这条实验。此前通用 GEMM2 在 4K 档有共享内存超限记录，因此单阶段替换更适合回答这个问题。 |
| **立即用已有 native 原型估算集成收益** | [native 分派入口](./src/flaggems_vllm/runtime/backend/_metax/ops/qwen_bf16_moe_native.py) 已支持 `FLAGGEMS_METAX_NATIVE_MOE_MODE=off/gemm1/gemm2/both` 四组对照，底层使用[仓内 mctlass 原型](./src/flaggems_vllm/runtime/backend/_metax/native/qwen_bf16_moe.cu)。用同一路由分别测 idx7、idx6，预热扩展，并用 trace 确认各模式实际命中的 kernel、SiLU 和加权归约位置。 | 验收完整 MoE 延迟和数值精度，包含真实分派、临时缓冲和写回开销。native 同时改变多项实现细节，这个实验估算可交付收益；单独检验 store 的因果贡献仍靠第一项 lowering 对照。 |

实验采用独占 GPU2、固定 seed、对照交替顺序和跨进程复测，额外换 seed 验证路由敏感性；同轮复测厂商基线。对 `4435/512` 补采一次分阶段计数器，再判断是否共享 idx7 的瓶颈。只有超出空操作噪声、可重复并通过完整算子精度与区间外回归的改动才进入生产分派。若上述有限对照均未带来完整算子收益，可冻结本版 Triton 路径，等后端或 native 有具体变更时再复测。
