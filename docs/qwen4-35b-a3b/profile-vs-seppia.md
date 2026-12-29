# 单卡 tinyinfer（5070 Ti + DFlash2）与 seppia 性能 profile 对比分析

> 日期：2026-12-29
> 对比对象：
> - **tinyinfer**：`D:\work2027\tinyinfer`，`--expert-cache --preload-ple` + DFlash2（k=3），单张 5070 Ti（torch `cuda:1`）
> - **seppia**：`D:\work2026\seppia\build\sm120\seppia.exe bench`（`--device 1`，CUDA ordinal 1 = 5070 Ti），`--effort off --draft-tokens 3 --ple-io mmap`
>
> 两个 prompt 均取自 seppia `src/cli/bench.cpp` 的 smoke suite（38 / 47 token），贪心解码 128 token，各跑 2 次取第 2 次为 warm。
> 本机同时有 3080 Ti（`cuda:0`），所有数据均在 5070 Ti 上采集，同一时间只跑一个推理进程。

---

## 1. 结论摘要

| 指标（warm，128 token decode） | tinyinfer 单卡 DFlash2 | seppia（GGUF，effort off） | 差异 |
|---|---:|---:|---:|
| chat tok/s | **163.6** | **205.3** | −20% |
| code tok/s | **182.5** | **258.1** | −29% |
| chat ms/round | 16.64 | 12.72 | **+3.92 ms** |
| code ms/round | 15.58 | 12.10 | **+3.48 ms** |
| tok/verify（chat / code） | 2.72 / 2.84 | 2.57 / 3.07 | 基本同级 |
| 每轮 GPU kernel 数 | **2456** | **908–913** | **2.7×** |
| 单 kernel 平均时长 | 6.5 µs | 13.1–13.7 µs | — |
| GPU busy / wall | 96.4%（chat） | 98.3% / 97.9% | 两边都 GPU-bound |
| warm prefill（chat / code） | **86 / 78 ms** | 175 / 162 ms | tinyinfer **快约 2×** |
| 显存（5070 Ti 15.92 GiB） | 14.05 alloc / 14.26 reserved / 14.32 peak | 14.50 GiB（layout owned 14.26 GB） | 接近 |
| 宿主机内存 | RSS 18.67 GiB + PLE 表约 21.5 GB page cache | 16.70 GiB pinned + PLE mmap 10.73 GiB | — |

**核心结论**：两边都是 GPU-bound，差距不是 host 调度，而是 **verify 图内的 kernel 效率/融合度** 和 **draft/commit 开销**：

1. **专家缓存填充（FillKernel）**：tinyinfer 4.21 ms/round vs seppia 2.11–2.84 ms → **+1.3–2.0 ms**，是最大单项差距。
2. **mHC**：tinyinfer 6 个 kernel/层（MixDown + Reduce、MixUp + Reduce、Combine×2）共 **1.59 ms / 404 kernels** vs seppia 融合 `hc_post_combine` **0.24–0.25 ms / 80 kernels** → **+1.35 ms**。
3. **独立量化/逐元素/批量拷贝 kernel**：tinyinfer `quant_act_misc` **1.45 ms / 895 kernels** vs seppia **0.03 ms / 26 kernels**（seppia 把 SiLU/SwiGLU/gated-mix 与量化融进 dense GEMM 内核）。
4. **MoE expert GEMM**：2.87 ms（含 permute/sum-reduce/shared gate 120 个额外 kernel）vs 2.13 ms（仅 up/down 两个 persistent kernel）→ **+0.74 ms**。
5. **draft/commit/rollback**：tinyinfer draft graph ~1.5–1.65 ms + commit ~0.5–0.9 ms；seppia draft 相关 kernel 约 0.6 ms + commit 约 0.1–0.2 ms → **约 +1.3 ms**（大量 torch elementwise / foreach / 小 kernel）。
6. **tinyinfer 的优势项**：prefill 快 ~2×；dense GEMM + lm_head + attention 合计略优于 seppia（约 −0.3 到 −0.5 ms）；KV 用 bf16（精度更高，但上下文上限仅 2051，见 §9）。

按已测分类差值累加，若把上述结构性问题补齐，单轮 GPU 时间有望从 16.0 ms 降到 **~11.5–12.0 ms**，与 seppia 持平；结合 tinyinfer 更高的 prefill 速度和略优的 dense 路径，单卡 decode 可看向 **210–250 tok/s**（取决于 draft 接受率，见 §7）。

---

## 2. 测试环境与口径

### 2.1 硬件 / 软件

- GPU：RTX 5070 Ti 16GB（`torch.cuda:1`，seppia `--device 1`）；另一张 3080 Ti 12GB 未参与。
- 主机内存 96GB；Windows + PowerShell 5。
- torch profiler（tinyinfer）与 nsys 2025.6.3（两边）。
- tinyinfer 加载 `D:\models\Qwen4-35B-A3B-w4a8`；DFlash2 drafter 为 `D:\work2026\seppia\work\modelscope\Qwen4-35B-A3B\DFlash2`。
- seppia 加载 GGUF `D:\work2026\seppia\work\modelscope\Qwen4-35B-A3B\UD-IQ4_XS`。

### 2.2 两边配置与口径差异（重要）

| 项 | tinyinfer（单卡 expert-cache） | seppia（bench） |
|---|---|---|
| 权重格式 | msModelSlim W4A8 safetensors：专家 int4 AWQ（`grouped_gemm_w4a8`），dense 线性 per-row int8 W8A8，lm_head int8 | GGUF UD-IQ4_XS：专家 IQ4_XS/Q4_K（`s8tc_*_persistent`），dense int8，head 走 pruned top-k |
| 专家缓存 | GPU LRU **183/256 槽位/层**；host pinned 备份（miss 时 `FillKernel` 从 pinned host 搬入） | GPU **152–153/256 槽位/层**（layout 152–153），pinned host 16.70 GiB；`spill_hit=0%` |
| KV | **bf16**，序列上限 **2051**（QSA sparse 路径未实现） | **fp8**，bench ctx=655360（`kv_res=ON(W=1024, hit=98.0%)`） |
| PLE | 表约 21.5 GB host mmap，`--preload-ple` 预读 page cache；host gather 后 bf16 H2D | `--ple-io mmap`，10.73 GiB；GPU 侧 `ple_gather_dequant_indexed` kernel |
| DFlash2 drafter | 5 层，block=8，W8A8 int8 | 5 层，block=8，`format=int8 (proj=int4, ctx=fp8)` |
| 启动 | load+preload PLE **89.0 s**（含 21.5 GB 顺序读 + int4 重打包 + dense 转 W8A8），首次 capture 0.5 s / 稳态 0.09 s | `load+capture` **12.9 s** |
| 采样 | 贪心；`reasoning_effort=off` | 贪心；`--effort off` |
| Prompt / 长度 | chat 38 tok、code 47 tok；128 new tokens；每 prompt 跑 2 次，第 2 次为 warm | 相同 prompt、128 tokens、2 runs、第 2 次 warm |

> 注意：**权重格式不同**（AWQ int4 + W8A8 vs GGUF IQ4_XS + int8），数值本身不是“同权重”对比；但 kernel 结构、单轮时间分解和差距量级是可直接对照的。seppia 默认 `--ple-io auto`（ram 模式）在本机 bench 下因 pinned 分配（PLE 10.73 GiB + expert 16.70 GiB）触发 `cudaHostUnregister ... cudaErrorMemoryAllocation`，故 seppia 数据均为 `--ple-io mmap` 测得。

### 2.3 测量方法

- **端到端**：非 profiler 运行（tinyinfer `_ref/profile_single.py`；seppia `bench --json`）。
- **tinyinfer kernel 级**：warm chat 状态 torch profiler 抓 10 轮（`gpu_busy` = 所有 CUDA kernel 时间之和 / 轮数），另抓 plain decode（32 步）作对照；`FillKernel` 等数值为 warm 状态。
- **seppia kernel 级**：nsys graph-mode（`--cuda-graph-trace=node`）抓 `profile_seppia_nsys.json` 对应的 bench 运行，按 gap>0.2 ms 聚类出 verify cluster（172 个），按 gap>100 ms 分 run，取 warm run：`run2` = chat 第 2 次（50 轮，GPU 12.51 ms/rnd）、`run4` = code 第 2 次（42 轮，GPU 11.85 ms/rnd）。每轮 kernel 组成为窗口内所有 kernel 按轮数平均（含 verify + head + draft + commit）。
- **口径说明**：tinyinfer 的 `FillKernel` 在 warm torch profiler 下 4.21 ms；nsys 16 轮抓取时 cache 略冷，FillKernel 7.1 ms、总 GPU 18.94 ms/rnd，故本文 tinyinfer 用 torch profiler 的 warm 数（16.04 ms），seppia 用 warm run2/run4 数（12.51 / 11.85 ms）。profiler/nsys 都会拉高 wall（tinyinfer 约 33 ms/rnd、seppia 13.1 ms/rnd span），但 kernel 时长有效。
- seppia 的 `run0/run1` 是 chat 冷启动阶段的 verify cluster（被 >100 ms 的 fill 停顿拆成 12 + 26 轮），`run2` = chat warm（50 轮），`run3/run4` = code run0/warm（42 + 42 轮）。seppia chat 冷 run 的 perf 行显示 `decode_graph replays=69, spec_graph replays=27`（冷阶段有部分轮走了普通 decode graph），其 tok/s 不能按单一 spec 轮折算；code 冷 run `spec_graph replays=41`，16.1 ms/round 与 nsys run3 的 16.07 ms/rnd 吻合。

---

## 3. 端到端性能

### 3.1 两 prompt、冷/热两轮

| 实现 | prompt | run | tok/s | ms/round | rounds | accepted | tok/verify | prefill (s) | decode (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| tinyinfer | chat | 0（冷） | 142.4 | 19.97 | 45 | 83 | 2.84 | 0.158 | 0.899 |
| tinyinfer | chat | 1（warm） | **163.6** | 16.64 | 47 | 81 | 2.72 | **0.086** | 0.782 |
| tinyinfer | code | 0（冷） | 184.4 | 17.80 | 39 | 89 | 3.28 | 0.126 | 0.694 |
| tinyinfer | code | 1（warm） | **182.5** | 15.58 | 45 | 83 | 2.84 | **0.078** | 0.701 |
| seppia | chat | 0（冷） | 116.6 | —（混合 decode_graph 69 + spec_graph 27） | — | — | — | 0.266 | 1.089 |
| seppia | chat | 1（warm） | **205.3** | 12.72 | 49 | 77 | 2.57 | 0.175 | 0.619 |
| seppia | code | 0（冷） | 193.9 | 16.10* | 41 | — | — | 0.202 | 0.655 |
| seppia | code | 1（warm） | **258.1** | 12.10 | 41 | 85 | 3.07 | 0.162 | 0.492 |

\* seppia warm run 的 rounds/accepted 来自 bench JSON；code 冷 run 的 41 轮来自 perf 行 `spec_graph replays=41`（128/193.9 = 0.660 s → 16.10 ms/round，与 nsys run3 的 16.07 ms/rnd 吻合）。chat 冷 run 混用了普通 decode graph，故不按 spec 轮折算。

### 3.2 观察

- **warm 差距**：chat +3.92 ms/round（+31%），code +3.48 ms/round（+29%）。code 冷 run：tinyinfer 17.80 ms/rnd vs seppia 16.10 ms/rnd（+1.7 ms），差距比 warm 小，因为 seppia code 冷 run 的 fill 达 6.17 ms/rnd（nsys run3），warm 后降到 2.11 ms；tinyinfer 的 fill 同样对 cache 状态敏感（warm 4.21 ms、nsys 冷 7.1 ms）。chat 冷 run 因 seppia 混用普通 decode graph，不做单轮对比。
- **接受率**：两边 drafter 同为 DFlash2 5 层 k=3；chat tinyinfer 2.72 vs seppia 2.57 tok/verify，code 2.84 vs 3.07，互有高低（目标模型量化格式与 drafter 量化不同导致 draft 命中差异；贪心输出受 MoE atomicAdd 影响跨运行也有波动）。
- **prefill**：tinyinfer warm 86/78 ms，seppia 175/162 ms，**tinyinfer 快约 2×**（prefill chunk 处理 + W8A8 dense 路径）。
- **显存**：tinyinfer 14.05 GiB allocated / 14.32 peak（183 槽位）；seppia 14.50/15.92 GiB（152–153 槽位，含 fp8 KV 512 mapped pages）。两者都接近 16GB 上限，但 seppia 的 KV/上下文容量大得多（655k vs 2051，见 §9）。
- **宿主机内存**：tinyinfer RSS 18.67 GiB + PLE 表 21.5 GB（page cache）；seppia 16.70 GiB pinned expert + PLE 10.73 GiB mmap。

---

## 4. 单轮时间分解

### 4.1 tinyinfer 单轮（warm chat，显式 sync 串行测量 16 轮平均，ms/round）

| 阶段 | ms/round | 说明 |
|---|---:|---|
| draft（replay 发射） | 0.148 | draft graph 启动；GPU 执行 ~1.5–1.65 ms 落在 `ids_sync` 等待中 |
| anchor（PLE host gather） | 0.289 | 与 draft graph GPU 并行 |
| ids_sync | 1.797 | draft graph 完成 + `ids_buf.cpu().tolist()`（含 draft GPU ~1.5–1.65 ms + 同步开销） |
| embed | 0.139 | embed 查表 + H2D + snapshot/pos 准备 |
| pre（verify_pre_graph replay） | 0.021 | 发射开销；GPU 执行与 `ple_fill` 并行 |
| ple_fill | 0.651 | 剩余 3 token 的 PLE gather/H2D（gather 0.182 + h2d 0.086 + 其余 host 拷贝/整理），与 layer0 GPU 并行 |
| post_launch（verify_post_graph replay） | 0.234 | 发射开销 |
| verify_sync | 14.391 | pre+post 图 GPU 总时间（~14.0 ms）+ sync 开销 |
| accept | 0.238 | 读回 `pred/ids`、前缀匹配 |
| commit | 0.934 | commit graph replay + 同步（GPU ~0.3–0.5 ms） |
| **合计** | **18.842** | 显式 sync 串行化版本；真实 warm 轮 16.64 ms（chat）/15.58 ms（code） |

- 真实 warm 轮 GPU busy = **16.04 ms**（torch profiler 10 轮平均），wall 16.64 ms → **GPU 占 96.4%**，非重叠 host 约 0.6 ms（PLE fill / ids / commit 同步）。
- GPU 组成估算：verify 图 ~14.0 ms（占 87%）+ draft ~1.5–1.65 ms + commit/rollback ~0.4–0.5 ms ≈ 16.0 ms。

### 4.2 seppia 单轮（nsys warm run）

| 指标 | chat warm（run2，50 轮） | code warm（run4，42 轮） |
|---|---:|---:|
| GPU kernel 总时长 / 轮 | **12.51 ms** | **11.85 ms** |
| nsys 窗口 span / 轮（含 +7ms 尾部） | 13.14 ms | 12.65 ms |
| bench wall / 轮 | 12.72 ms | 12.10 ms |
| GPU busy / wall | **98.3%** | **97.9%** |
| kernels / 轮 | 913 | 908 |
| 单 kernel 平均 | 13.7 µs | 13.1 µs |

- seppia 的 verify + head + draft + commit 全在一个 CUDA Graph 里（部分轮被 >0.2 ms gap 拆成 verify ~816 kernels + draft/commit ~90 kernels），上表窗口已把 draft/commit 计入。
- draft 相关 kernel（`spec::dflash2::*` 显式部分 0.31 ms + draft 共用的 gemv/fp8/attn ~0.3 ms）约 0.5–0.7 ms；commit（`commit_rec_all_layers_slots` 0.14 ms 等）约 0.1–0.2 ms；其余 ~11.5–11.8 ms 为 verify+head。
- 因此差距拆成两块：**verify/head 约 14.0 vs ~11.7 ms（+2.3 ms）**；**draft+commit 约 2.0 vs ~0.7 ms（+1.3 ms）**。

---

## 5. Kernel 级对比

### 5.1 分类汇总（GPU ms/round，warm chat；tinyinfer 为 torch profiler top-40 覆盖 15.63/16.04 ms = 97.4%，seppia 为全量 913 kernels）

| 类别 | tinyinfer ms/rnd | kernels/rnd | seppia ms/rnd | kernels/rnd | 差值（tiny − seppia） |
|---|---:|---:|---:|---:|---:|
| MoE 缓存（fill/remap/mask） | **4.367** | 80 | 3.106 | 120 | **+1.26**（对 code warm 2.33 为 +2.04） |
| mHC（MixUp/Down/Combine） | **1.594** | **404** | 0.238 | 80 | **+1.36** |
| MoE expert GEMM + 周边 | **2.869** | 200 | 2.061 | 80 | **+0.81** |
| dense linear + head + 激活/量化 | 5.495 | 268 | 5.823 | 392.5 | −0.33 |
| ├ 其中 dense/head 本体 | 4.047 | 268 | 3.686 + 2.104(head) | 392.5 + 9.9 | −1.74 |
| └ 其中 独立 quant/act/elementwise/misc | **1.448** | **895** | **0.033** | 27.6 | **+1.42** |
| GDN/conv | 0.570 | 105 | 0.384 | 30 | +0.19 |
| attention | 0.199 | 25 | 0.324 | 64.6 | −0.13（tiny 更快） |
| router/topk | 0.401 | 80 | 0.228 | 40 | +0.17 |
| norm | 0.138 | 90.5 | 0.018 | 7 | +0.12 |
| draft（仅 seppia 独立分类） | —（混在各列中） | — | 0.313 | 54 | — |
| PLE | host 0.65 ms（GPU 未进 top-40） | — | 0.009 | 4 | host 侧差距 |
| **合计（top-40 / 全量）** | **15.633 / 16.04** | **2148 / 2456** | **12.508** | **913** | **+3.13 / +3.53**（对 warm code 11.85 为 +4.19） |

> 分类口径：
> - tinyinfer `dense_linear` = `LinearW8A8Gemv`（238 次，含目标+draft 共 2 次 lm_head）+ `LinearTinyN`；`quant_act_misc` = `QuantizeRowVec`、`SiluAndMulQuant`、`SiluAndMul`、`SigmoidGateMul`、elementwise/vectorized、`ForeachBinaryOpList`、`index_copy`、`converting copy`、`CatArrayBatchedCopy`、`CastFloatToScalar`、`memset32` 等。
> - seppia `dense_linear` 含 `s8tc_gemv_16r_sk`、`s8tc_gated_mix_split`、`s8tc_silu_q8_fused`、`s8tc_swiglu_q8`、`gemv_mma`、`fp8_a16*` 等（激活/量化已融在 kernel 内）；`head` 为 `kernels::head::*`（含 `s8tc_q6k_hot_tail_topk<7>` 1.80 ms + pruned `pass1_plane012_s8` 0.23 ms 等）；`moe_cache` 含 `fill_kernel`、`stage_fill_kernel`、`remap_kernel`、`mask_inactive_router_rows`；`mhc` 为 `hc_post_combine_vec8` 两个变体（39+40 次）。
> - tinyinfer 的 lm_head 2 次调用包含在 `LinearW8A8Gemv` 内：lm_head 权重 int8 约 508 MB（N=248320, K=2048），按 ~700 GB/s 估算约 0.7–0.8 ms/次，2 次约 1.4–1.6 ms；其余 236 次 layer linear 约 2.4 ms。seppia 的 pruned head 约 2.1 ms/round（top-k 变体），合计看 tinyinfer dense+head+act 5.50 ms 反而略低于 seppia 5.82 ms。

### 5.2 tinyinfer warm spec 轮 top kernels（ms/round，括号为每轮调用次数）

| kernel | ms/rnd | 次数/rnd |
|---|---:|---:|
| `FillKernel`（expert cache fill） | 4.212 | 40 |
| `LinearW8A8Gemv<bf16,4>` | 3.960 | 238 |
| `GroupedGemmW4A8Gemv` | 2.681 | 80 |
| `HcMixDown` | 0.599 | 81 |
| `HcMixUp` | 0.567 | 81 |
| `GdnRecurrent` | 0.474 | 45 |
| `elementwise_kernel` | 0.334 | 220 |
| `QuantizeRowVec` | 0.319 | 227 |
| `TopkSoftmax` | 0.229 | 40 |
| `ForeachBinaryOpList`（两处） | 0.206 + 0.063 | 1.5 + 15.5 |
| `RouterGemv` | 0.172 | 40 |
| `RemapKernel` | 0.155 | 40 |
| `HcMixDownReduce` | 0.148 | 81 |
| `HcCombine`（两个变体） | 0.123 + 0.093 | 40 + 40 |
| `SiluAndMulQuant` | 0.102 | 40 |
| `LinearTinyN` | 0.087 | 30 |
| `FusedQk` | 0.083 | 10 |
| `AttentionDecode` | 0.077 | 10 |
| `GroupedGemmaRmsNorm` | 0.075 | 45.5 |
| `MoePermuteQuant` | 0.074 | 40 |
| `index_copy` | 0.066 | 40 |
| `HcMixUpReduce` | 0.065 | 81 |
| `RmsNorm` | 0.064 | 45 |
| `SharedExpertGate` | 0.062 | 40 |
| `CausalConv` | 0.058 | 30 |
| `MoeSumReduceScatter` | 0.052 | 40 |
| `SiluAndMul` | 0.050 | 45 |
| `SigmoidGateMul` | 0.046 | 40 |
| `converting copy` | 0.044 | 52 |
| `CatArrayBatchedCopy` | 0.041 | 30 |
| `AttentionPrefillTc` | 0.038 | 5 |
| `QkvzbaVec` | 0.038 | 30 |
| `vectorized_elementwise` | 0.034 | 42.5 |
| `CastFloatToScalar` | 0.032 | 40 |
| `memset32` | 0.029 | 40 |

plain decode（32 步）对照：GPU 7.28 ms/step、1636 kernels/step；`FillKernel` 仅 0.34 ms、`LinearW8A8Gemv<bf16,1>` 2.68 ms、`GroupedGemmW4A8Gemv` 0.91 ms、`HcMixDown/Up` 各 ~0.56 ms、`GdnRecurrent` 0.16 ms（30 次）。spec 轮相对 plain 的增量主要来自：MoE 4 token 验证（GroupedGemm +1.78 ms、Fill +3.87 ms）、draft（LinearW8A8 +~1.2 ms、GdnRecurrent +0.31 ms、elementwise/quant/foreach 等 +~0.9 ms）。

### 5.3 seppia warm run top kernels（ms/round，括号为次数/rnd）

**chat warm（run2，GPU 12.51 ms，913 kernels）**

| kernel | ms/rnd | 次数/rnd |
|---|---:|---:|
| `fill_kernel` | 2.835 | 40 |
| `head::s8tc_q6k_hot_tail_topk<7>` | 1.798 | 1.0 |
| `moe_up_s8tc_persistent` | 1.342 | 40 |
| `s8tc_gemv_16r_sk(q22)` | 1.119 | 90 |
| `s8tc_gemv_16r_sk(q28)` | 0.974 | 30 |
| `moe_down_s8tc_persistent` | 0.716 | 40 |
| `s8tc_gated_mix_split` | 0.483 | 80 |
| `s8tc_silu_q8_fused` | 0.461 | 81 |
| `gdn conv1d_recurrent_deferred_norm_gated_slots_128_v128` | 0.380 | 30 |
| `s8tc_swiglu_q8` | 0.271 | 40 |
| `head pruned pass1_plane012_s8` | 0.237 | 1.0 |
| `router_softmax_256_mma_fused` | 0.228 | 40 |
| `hc_post_combine_vec8`（两变体） | 0.156 + 0.079 | 39 + 40 |
| `attn gqa_decode_paged_dense_m` | 0.156 | 10 |
| `remap_kernel` | 0.142 | 40 |
| `fp8_a16_ksplit_mma` | 0.107 | 5.8 |
| `dflash2 int4_gemv_swiglu_bf16` | 0.106 | 4.8 |
| `gemv_mma` | 0.091 | 11.8 |
| `mask_inactive_router_rows` | 0.080 | 40 |
| `s8tc_gemv_16r_splitk_fused` | 0.077 | 30 |
| `dflash2 int4_g32_gemv<8>` | 0.055 | 4.8 |
| `stage_fill_kernel` | 0.049 | 0.0 |
| `gemv_native_mma_fused` | 0.039 | 10.6 |
| `attn kv_resident_resolve` | 0.038 | 10 |
| `attn gqa_reduce_paged_splits` | 0.034 | 10 |
| `attn qsa_qkv_prep_slots` | 0.032 | 10 |
| `dflash2 int4_g32_gemv<16>` | 0.029 | 4.8 |

**code warm（run4，GPU 11.85 ms，908 kernels）**：`fill_kernel` 2.108（40）、`head topk<7>` 1.801、`moe_up` 1.380、`gemv q22` 1.124、`gemv q28` 0.986、`moe_down` 0.745、`gated_mix_split` 0.479、`silu_q8_fused` 0.469、`gdn conv1d_recurrent` 0.397、`swiglu_q8` 0.269、`pruned pass1` 0.231、`router_softmax` 0.219、`gqa_decode_paged` 0.170、`hc_post_combine` 0.168+0.078、`remap` 0.140、`fp8_a16_ksplit` 0.106、`int4_gemv_swiglu` 0.102、`gemv_mma` 0.090、`mask_inactive_router_rows` 0.084、`splitk_fused` 0.077、`int4_g32_gemv<8>` 0.053、`kv_resident_resolve` 0.042、`gqa_reduce` 0.039、`gemv_native_mma_fused` 0.038、`qsa_qkv_prep` 0.032、`gqa_pack_kv` 0.030、`int4_g32_gemv<16>` 0.028。与 chat 的主要差异是 `fill_kernel` 低 0.73 ms（cache 命中更好）。

---

## 6. 差距归因

### 6.1 专家缓存填充：4.21 ms vs 2.11–2.84 ms（+1.3–2.0 ms，最大单项）

- 两边槽位数接近（183/256 vs 152–153/256），README 记录 tinyinfer spec 模式命中率 95.0–98.1%、misses/round 19–55；seppia 报 94.7% hit。
- 按 55 misses × ~1.5 MB ≈ 82 MB 估算，tinyinfer 的有效带宽约 **19–20 GB/s**；seppia 2.11 ms 对应约 **45 GB/s**（若 ~68 misses × 1.4 MB ≈ 95 MB），chat 2.84 ms 约 33 GB/s。差距更像 **fill 传输方式/并行度** 而非命中率：
  - tinyinfer 的 `FillKernel` 是每层一个 kernel，由 GPU 线程直接读 pinned host（跨 PCIe 的普通 load，未做 bulk async copy / 分块流水），带宽受 outstanding request 限制；
  - seppia 除 `fill_kernel` 外还有 `stage_fill_kernel`（分段/预取 staging），并有专门的 `remap_kernel` 与 `mask_inactive_router_rows` 配合，fill 与计算流水更好。
- 另注意：tinyinfer 冷启动 nsys 抓取时 FillKernel 达 7.1 ms（cache 较冷），warm 4.21 ms；seppia cold chat run fill 13.3 ms/rnd（nsys run1），warm 降到 2.1–2.8 ms，说明两边 fill 对 cache 状态都高度敏感，warm 对比已尽量对齐。

### 6.2 mHC：1.59 ms / 404 kernels vs 0.24–0.25 ms / 80 kernels（+1.35 ms）

- tinyinfer 每层 mHC 由 `HcMixDown`(81) + `HcMixDownReduce`(81) + `HcMixUp`(81) + `HcMixUpReduce`(81) + `HcCombine`×2(80) 共 **6 个 kernel/层**，404 kernels/round，耗时 1.59 ms（spec 和 plain 都是 ~1.6 / 1.34 ms，与 token 数无关，属于固定带宽/延迟成本）。
- seppia 用 `hc_post_combine_vec8` 两个变体各 1 次/层（39+40 = 79–80 kernels），合计 0.24–0.25 ms，把 mix/combine/reduce 都融合进一个 kernel。
- 这是**结构性、最容易落地**的差距：mHC 参数量/激活量不大，时间主要花在多 kernel 的读写往返和 launch 上。

### 6.3 独立量化/激活/逐元素 kernel：1.45 ms / 895 kernels vs 0.03 ms / 26 kernels（+1.42 ms）

- tinyinfer top-40 中 `quant_act_misc` 895 kernels/round：`elementwise_kernel` 220 次 0.334 ms、`QuantizeRowVec` 227 次 0.319 ms、`ForeachBinaryOpList` 0.206+0.063 ms（recorder flush/snapshot 的 `_foreach_copy_`）、`SiluAndMulQuant` 0.102、`index_copy` 0.066、`SiluAndMul` 0.050、`SigmoidGateMul` 0.046、`converting copy` 0.044、`CatArrayBatchedCopy` 0.041、`vectorized_elementwise` 0.034、`CastFloatToScalar` 0.032、`memset32` 0.029。
- seppia 把激活/量化融进 dense kernel：`s8tc_silu_q8_fused`(81 次 0.461 ms)、`s8tc_swiglu_q8`(40 次 0.271 ms)、`s8tc_gated_mix_split`(80 次 0.483 ms)、`router_softmax_256_mma_fused`，独立的 memset/memcpy 仅 ~26 次 0.03 ms。
- 注意：表中 dense+head+quant/act 合计 tinyinfer 5.50 ms vs seppia 5.82 ms，tinyinfer 总量并不差——差的是**实现方式**：tinyinfer 的 dense GEMM 本身更快（尤其 lm_head 约 1.5 ms vs seppia pruned head 2.1 ms），但省下的时间被 895 个独立小 kernel 吃回去了。

### 6.4 MoE expert GEMM 及周边：2.87 ms / 200 kernels vs 2.13 ms / 80 kernels（+0.74 ms）

- tinyinfer：`GroupedGemmW4A8Gemv` 2.681 ms(80 次) + `SharedExpertGate` 0.062(40) + `MoePermuteQuant` 0.074(40) + `MoeSumReduceScatter` 0.052(40) = 2.869 ms / 200 kernels。
- seppia：`moe_up_s8tc_persistent` 1.342 + `moe_down_s8tc_persistent` 0.716 = 2.061 ms / 80 kernels；permute/quant 在 GEMM 前处理中融合，shared expert/gate 融在 dense 路径，没有独立的 3 个周边 kernel。
- 权重格式不同（AWQ int4 vs IQ4_XS）也影响带宽效率，但 120 个周边 kernel 的 launch/访存开销是可优化的。

### 6.5 draft / commit / rollback：约 2.0 ms vs 约 0.7 ms（+1.3 ms）

- tinyinfer draft graph warm 1.5–1.65 ms（5 层，但每层用通用 torch 算子：`elementwise_kernel`、`QuantizeRowVec`、`GdnRecurrent`、`AttentionPrefillTc`、`CatArrayBatchedCopy` 等），commit graph + recorder flush/rollback 再约 0.4–0.9 ms（含 `ForeachBinaryOpList` 0.27 ms、`index_copy`、converting copy 等）。
- spec 轮相对 plain 的 kernel 增量：dense linear +55 次（draft 54 层 + head）、`GdnRecurrent` +15 次、`elementwise_kernel` +139 次、`QuantizeRowVec` +44 次、`AttentionPrefillTc` +5 次、`index_copy` +20 次等，约多 800+ kernels。
- seppia draft 显式 kernel 0.31 ms（54 kernels，含 int4 gemv/swiglu、block attention、grouped conv 等）+ draft 共用 gemv/fp8 ~0.3 ms；commit 侧用 `commit_rec_all_layers_slots` 0.14 ms 等，且 drafter 的 proj 用 int4、ctx 用 fp8，权重带宽更小。
- tinyinfer 的 draft/commit 里还有大量 `_foreach_copy_` 状态快照/回滚（GDN recurrent state 等），每轮约 0.27 ms GPU + 额外 kernel；seppia 用 slot 级 commit，开销小得多。

### 6.6 其它项

- **router/topk + norm**：tinyinfer 0.401 + 0.138 ms vs seppia 0.228（router）+ 0.018（norm），差约 0.29 ms。seppia 的 norm 融在 `conv1d_recurrent_deferred_norm_gated` 与 `hc_post_combine` 中；router 用 `router_softmax_256_mma_fused` 一次完成。
- **GDN**：0.570 vs 0.384 ms（+0.19 ms，含 tinyinfer draft 的 15 次 `GdnRecurrent`）；seppia 把 conv1d + recurrent + norm + gate 融成单 kernel（30 次 0.38–0.40 ms）。
- **attention**：tinyinfer 0.199 vs seppia 0.324 ms，**tinyinfer 更快**（seppia 有 qkv_prep/pack/resolve/reduce 等多个小 kernel，但 KV 是 fp8、上下文窗口大）。
- **host 非重叠**：tinyinfer wall−GPU ≈ 0.6 ms（PLE fill 0.65 ms host、ids/accept/commit 同步）；seppia wall−GPU ≈ 0.21–0.25 ms（PLE staging 与计算重叠更好，GPU busy 98%）。
- **kernel 数**：2456 vs 908，差 1548 个/轮；主要来自 mHC（+324）、quant/act/elementwise/foreach 等（+868）、draft/commit 增量（~+800）以及 MoE 周边（+120）。kernel 越碎，平均时长越短（6.5 µs vs 13.7 µs），launch/gap 与 L2 复用都更差。

---

## 7. 优化建议（按“已测差距 / 改造成本”排序）

| 优先级 | 方向 | 现状（ms/rnd） | 目标（ms/rnd） | 做法 |
|---|---|---:|---:|---|
| P0 | **mHC 融合** | 1.59（404 kernels） | ~0.30–0.45（~80–120 kernels） | 把 `HcMixDown`+`HcMixDownReduce`、`HcMixUp`+`HcMixUpReduce` 合成单 kernel（行内/块内归约，避免分块写回再 reduce）；两个 `HcCombine` 变体合并；对齐 seppia `hc_post_combine_vec8` 的融合粒度。预计省 **~1.2–1.3 ms**。 |
| P0 | **专家 fill 传输** | 4.21（warm）/ 7.1（nsys 冷） | ~2.0–2.8 | 先加 miss 计数/有效带宽打点；把 GPU 线程直读 pinned host 改为 bulk `cudaMemcpyAsync` 到 device staging（或分块 TMA/async bulk copy），再在 GPU 内重排；增加每层 fill 的并发块数/128-bit 向量化；尝试把 fill 放独立 stream / copy engine 与 verify 计算重叠（参考 seppia `stage_fill_kernel` + `fill_kernel` 双段）。预计省 **~1.4–2.0 ms**。 |
| P0 | **激活/量化/逐元素融合** | 1.45（895 kernels） | ~0.3–0.5（<300 kernels） | ① `SiluAndMulQuant`/`SiluAndMul`/`SigmoidGateMul` 融进上游 GEMM epilogue 或下游 GEMM 的输入量化（类似 `s8tc_silu_q8_fused`/`s8tc_swiglu_q8`）；② `QuantizeRowVec` 与消费者合并（线性层入口直接吃 bf16 + 融合 quant，或生产者直接输出 int8+scale）；③ 消除 `CastFloatToScalar`、`memset32`、`vectorized_elementwise` 等小 kernel（改 host/常量参数或融合）；④ 把 `CatArrayBatchedCopy`、`converting copy`、`index_copy` 合进相邻 kernel。预计省 **~0.9–1.2 ms**。 |
| P1 | **draft/commit/rollback 瘦身** | ~2.0 | ~1.0–1.2 | ① draft 内 `elementwise_kernel`(139 次增量)、`QuantizeRowVec`(44 次增量)、`GdnRecurrent`(15 次) 合并/融合（draft 层数少但每层仍是 torch 算子链）；② recorder flush 的 `_foreach_copy_`（0.27 ms/轮）改为只快照会被回滚改写的槽位，或参考 seppia `commit_rec_all_layers_slots` 的 slot 级提交；③ commit graph 内合并 taps 拷贝与 state 更新；④ 可选：drafter proj 量化到 int4（seppia 为 `proj=int4`）以降低 draft 权重带宽。预计省 **~0.6–1.0 ms**。 |
| P1 | **MoE 周边融合** | 2.87（200 kernels） | ~2.1–2.3（~100 kernels） | 把 `MoePermuteQuant` 融进 `GroupedGemmW4A8Gemv` 的输入准备；`MoeSumReduceScatter` 与 `SharedExpertGate` 合并或融进下一层/输出；尝试更大 tile/更高权重带宽的 grouped gemm。预计省 **~0.4–0.7 ms**。 |
| P2 | **router/norm 融合** | 0.54（0.401+0.138） | ~0.25–0.3 | `RouterGemv`+`TopkSoftmax` 合成 `router_softmax_256_mma_fused` 式单 kernel；`RmsNorm`/`GroupedGemmaRmsNorm` 尽量融进 GDN conv/recurrent 或 GEMM 前后处理。预计省 **~0.2–0.3 ms**。 |
| P2 | **host 侧重叠** | wall−GPU ≈ 0.6 ms | ~0.2 ms | PLE 剩余 token gather 与 draft 更早重叠、anchor gather 提前；减少 `ids_sync`/`accept` 的 Python 往返与不必要 `.cpu()`；commit 同步前移/异步。预计省 **~0.3–0.4 ms**。 |

**收益叠加的粗略预期**：GPU 时间 16.04 ms − (1.2 + 1.4 + 0.9 + 0.6 + 0.4 + 0.2) ≈ **11.3 ms**（乐观），保守按每项折半也有 **~13 ms**。若达到 11.5–12.0 ms/round，按当前 chat 2.72 / code 2.84 tok/verify 折算：chat **~227–237 tok/s**、code **~237–247 tok/s**（若 draft 接受率再提升到 seppia code 的 3.07 水平，可到 ~260 tok/s）。同时 prefill 仍保持 ~2× 优势。

**不建议照搬的点**：seppia 的 pruned top-k head 在它自己框架里花 2.1 ms，tinyinfer 现有 int8 lm_head 两次调用估算 ~1.4–1.6 ms，不必引入 pruned head；seppia 的 fp8 KV 对短上下文 decode 帮助很小（attention 仅 0.16–0.17 ms），而 tinyinfer bf16 KV 精度更高，可保留（长上下文需求另议）。

---

## 8. 复现方式与数据文件

### 8.1 端到端

```powershell
# tinyinfer（单卡 5070 Ti = cuda:1，warm run 数据）
python D:\work2027\_ref\profile_single.py

# seppia（--device 1 = 5070 Ti；必须加 --ple-io mmap，否则默认 ram 模式 pinned 分配 OOM）
& "D:\work2026\seppia\build\sm120\seppia.exe" bench `
  "D:\work2026\seppia\work\modelscope\Qwen4-35B-A3B\UD-IQ4_XS" `
  --device 1 --suite smoke --tokens 128 --runs 2 --draft-tokens 3 --effort off `
  --ple-io mmap --json D:\work2027\_ref\profile_seppia_off.json `
  > D:\work2027\_ref\profile_seppia_off.log 2>&1
```

### 8.2 kernel 级采集

```powershell
# tinyinfer：torch profiler（warm chat spec 10 轮 + plain 32 步）
python D:\work2027\_ref\profile_single.py

# tinyinfer nsys（16 轮，cudaProfilerStart/Stop；cache 略冷，作参考）
python D:\work2027\_ref\profile_single.py --nsys

# seppia graph-mode nsys（注意 --cuda-graph-trace=node；无此参数会丢 graph 内 kernel）
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --force-overwrite=true `
  -o D:\work2027\_ref\nsys_seppia `
  "D:\work2026\seppia\build\sm120\seppia.exe" bench `
  "D:\work2026\seppia\work\modelscope\Qwen4-35B-A3B\UD-IQ4_XS" `
  --device 1 --suite smoke --tokens 128 --runs 2 --draft-tokens 3 --effort off --ple-io mmap

nsys stats --report cuda_gpu_trace --format csv --output D:\work2027\_ref\nsys_seppia `
  D:\work2027\_ref\nsys_seppia.nsys-rep

# 离线汇总
python D:\work2027\_ref\analyze_seppia_warm.py   # -> seppia_runs.json（warm run2/run4 分解）
python D:\work2027\_ref\categorize.py            # -> 本文 §5.1 分类汇总
```

### 8.3 数据文件（均在 `D:\work2027\_ref\`，临时脚本不进入仓库）

| 文件 | 内容 |
|---|---|
| `profile_single.py` / `profile_single.json` / `profile_single_kernels.txt` | tinyinfer 端到端、breakdown、PLE 子项、显存、torch profiler kernel top |
| `profile_seppia_off.json` / `.log` | seppia effort off、ple-io mmap 基准（本文主数据） |
| `profile_seppia_bench.json` / `.log` | seppia 默认 effort（high）对照（chat warm 184.2、code warm 233.8 tok/s） |
| `profile_seppia_nsys.json` / `.log` | seppia nsys 那次运行的 bench JSON |
| `nsys_seppia.nsys-rep` / `nsys_seppia_trace_cuda_gpu_trace.csv` | seppia graph-mode nsys 原始数据（237807 行） |
| `analyze_seppia_warm.py` / `seppia_runs.json` | seppia verify cluster 聚类 + warm run 每轮 kernel 组成 |
| `categorize.py` | 两边分类汇总脚本（§5.1 数据来源） |
| `nsys_tinyinfer.nsys-rep` / `nsys_tinyinfer_trace_cuda_gpu_trace.csv` | tinyinfer nsys 对照（cache 略冷：GPU 18.94 ms/rnd，FillKernel 7.1 ms） |
| `nsys_seppia_nograph.nsys-rep` / `profile_seppia_nograph.json` | `--no-cuda-graphs` 对照（仅参考：chat 107.7 vs graph 模式 205.3 tok/s，不代表真实路径） |

---

## 9. 注意事项与局限

1. **权重与量化口径不同**：tinyinfer 为 AWQ int4 专家 + int8 W8A8 dense/lm_head + bf16 KV；seppia 为 GGUF UD-IQ4_XS + int8 dense + pruned head + fp8 KV + int4 proj drafter。绝对值差异包含格式因素，kernel 结构差异（mHC/fill/融合/独立 quant）是更可靠的结论。
2. **上下文能力不同**：tinyinfer 当前仅支持 2051 token（QSA sparse 路径未实现，dense attention 精确），seppia bench 用 ctx=655360（fp8 KV、kv_res 窗口 1024）。显存 14.05 vs 14.50 GiB 不是同等 KV 容量下的对比。
3. **seppia PLE 模式**：本机默认 `--ple-io auto`（ram 模式）在 bench 中因 pinned 内存分配失败（`cudaHostUnregister ... cudaErrorMemoryAllocation`），所有 seppia 数据为 `--ple-io mmap`；若在内存更充裕/驱动状态不同时 `--ple-io auto` 可用，seppia 可能还会略快。
4. **贪心非确定性**：MoE atomicAdd 导致 greedy 输出跨运行有波动，接受率（tok/verify）和 tok/s 也随之小幅波动；同一实现两次 run 的 tok/s 也有 1–2% 差异。
5. **profiler 开销**：torch profiler 下 tinyinfer wall ~33 ms/rnd、nsys 下 ~22 ms/rnd，kernel GPU 时长有效但 wall 不可用；warm tok/s 均取非 profiler 运行。seppia 的 nsys 窗口 span 含 7 ms 尾部，GPU busy 比例以 bench wall 为准（98% 左右）。
6. **FillKernel 对 cache 状态敏感**：warm torch profiler 4.21 ms、nsys 16 轮抓取（略冷）7.1 ms、seppia warm chat 2.84 / code 2.11 ms。§6.1 的带宽估算依赖 misses 计数，建议下一步在 `FillKernel` 旁加 `misses/round` 与字节计数打点后再定量确认。
