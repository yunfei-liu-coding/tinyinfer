# Qwen4-35B-A3B

MoE + 线性注意力混合文本模型（40 层：30 层 GatedDeltaNet + 10 层全注意力，256 路由专家 top-8 + 1 共享专家，
mHC 4 流残差，PLE 哈希 n-gram 嵌入），直接加载 msModelSlim W4A8 预量化 checkpoint，按显存自动按层切分到多卡；
单张 16GB 显卡可用 `--expert-cache`（GPU LRU 专家缓存，~125 tok/s）或 `--hybrid-moe`（CPU+GPU 混合 MoE，~35 tok/s）。

## 下载模型

ModelScope `Eco-Tech/Qwen4-35B-A3B-w4a8`（14 个 shard，共 48.9 GB：语言权重 21.2 GB + PLE 表 23.0 GB int8）：

```bash
modelscope download --model Eco-Tech/Qwen4-35B-A3B-w4a8 \
  --local-dir D:/models/Qwen4-35B-A3B-w4a8 --max-workers 12
```

checkpoint 内 `model.visual.*`、`self_attn.indexer.*` 不加载；`mtp.*` 仅在启用 MTP 投机解码
（`--mtp-steps N`）时加载，并把 bf16 MTP 专家权重在加载时量化为 per-channel symmetric int4 AWQ
（约 0.48 GiB，自动槽位预算会相应减少）。

## 运行

```bash
python examples/run_qwen4.py --prompt "用一句话介绍杭州。" --max-new-tokens 128
python examples/run_qwen4.py --prompt "用一句话介绍杭州。" --reasoning-effort off --max-new-tokens 64
python examples/run_qwen4.py --raw-prompt --prompt "The capital of France is" --max-new-tokens 16
```

参数：`--model-path`（默认 `D:\models\Qwen4-35B-A3B-w4a8`）、`--devices`（默认 `cuda:0,cuda:1`）、`--prompt`、
`--system`、`--raw-prompt`（不走 chat template）、`--reasoning-effort off|low|high|xhigh`（默认 `low`，
tokenizer 的 chat template 默认 `high`）、`--max-new-tokens`、`--temperature`、`--top-k`、`--top-p`、`--seed`、
`--verbose`、`--expert-cache`、`--preload-ple`、`--mtp-steps`（MTP 贪心投机，默认 0；需单设备）。
tokenizer 优先从 `tokenizer-compat/` 子目录加载；EOS 取 `generation_config.json` 的
`[248046, 248044]`；结束打印生成文本、tok/s 与各卡显存。

## 性能优化

贪心 decode 默认走 CUDA Graph（每个设备分组各捕获一个图，含 embed / 各层 / mixer / lm_head / argmax）：
PLE 的 n-gram 哈希与 mmap gather 在 CPU 侧完成、经 pinned buffer 异步 H2D，位置 / `seq_lens` / 嵌入缓冲
每步在图外更新；全注意力用 `fused_qk_gemma_rmsnorm_rope_gate`，mHC 用 `fused_hc_mix`，T=1 MoE 用静态
block layout 跳过 `moe_align_block_size`，rotary 缓存预建静态查表（无逐层 GPU 同步）。采样
（`--temperature > 0`）与 CPU 设备走 eager 路径。

同时优化了 tinyops 两个 decode 热点内核：`grouped_gemm_w4a8` 改为协作合并载入 + 寄存器预取（gate_up
89 → 32 µs、down 25 → 13 µs），`causal_conv_decode` 按通道分块铺开 grid（23–27 → 10 µs）。

合成权重基准（真实配置、双卡、stub PLE）：优化前 decode 53.2 ms/tok（18.8 tok/s），优化后 CUDA Graph
约 16.7 ms/tok（59–60 tok/s），与 eager 逐 token 一致。

真实 checkpoint 实测（14 shard，加载约 17.4 s；3080 Ti 12GB + 5070 Ti 16GB，16 / 24 层切分）：CUDA Graph
贪心 decode 50–56 tok/s（含 graph 捕获的 128 token 端到端约 48–51 tok/s）；显存 allocated 8.33 / 11.97 GiB、
峰值 9.24 / 12.86 GiB；PLE 表常驻宿主机 mmap。`--reasoning-effort off` 示例输出：
"杭州是一座将千年江南韵味与现代都市活力交融的城市，以西湖的诗意山水、深厚的南宋文脉和蓬勃的数字经济而闻名于世。"

加 `--dense-quantized`（dense 线性层加载时转 W8A8 int8）后，双卡普通贪心 decode 稳态中位数
**7.11 ms/token（~136 tok/s）**（均值 7.34 ms，Windows 宿主抖动），显存 allocated 7.73 / 10.63 GiB
（峰值 8.07 / 11.08 GiB）；再叠加 DFlash2 投机解码见下文"双卡层切分 + DFlash2"。

## 单卡 CPU+GPU 混合 MoE（如单张 5070 Ti 16GB）

`--hybrid-moe` 让每层热点路由专家常驻 GPU（`--gpu-experts auto` 按可用显存自动计算槽位，RTX 5070 Ti
16GB 上约 149/256），其余冷专家放在宿主机内存并由 CPU 计算；推理过程中按路由命中动态重平衡热点专家
（prefill 后 + 每 64 步 decode）。加载时会在宿主机保存一份转置 AWQ int4 权重（约 16.4 GB 内存），
GPU 仍只存常驻槽位。

```bash
# 单张 5070 Ti（torch 中为 cuda:1）
python examples/run_qwen4.py --devices cuda:1 --hybrid-moe \
  --prompt "用三句话介绍一下杭州的历史文化和现代发展。" --reasoning-effort off --max-new-tokens 128
# 指定每层 GPU 槽位数（0 表示全部专家在 CPU 计算）
python examples/run_qwen4.py --devices cuda:1 --hybrid-moe --gpu-experts 160 --prompt "..."
```

真实 checkpoint 单卡实测（5070 Ti 16GB，149/256 hot）：加载约 23–26 s，显存 allocated 14.11 GiB /
峰值 14.95 GiB；33 token prompt + 101 token 输出端到端约 5.2 s（含 prefill、prefill 重平衡、decode
graph 捕获与 decode），稳态 decode 中位数 27.5 ms/token（均值 28.3 ms，~35 tok/s，含每 64 步约 0.15 s
的重平衡）；混合路径与全 CPU 专家路径（`--gpu-experts 0`）逐 token 输出完全一致（数值逐位一致）。

## 单卡 GPU 专家缓存（推荐，如单张 5070 Ti 16GB）

`--expert-cache` 参考 seppia 的设计：每层全部 256 个路由专家以 AWQ int4 布局常驻 pinned host 内存
（约 16.2 GiB），GPU 每层只保留 `--gpu-experts auto` 算出的 LRU 槽位池（5070 Ti 16GB 上 177/256），
decode 在 CUDA Graph 内由 `moe_cache_remap` + `moe_cache_fill` 直接从 pinned host 流式补入 miss 专家
（无 host 同步），命中率约 94–97%。expert-cache 模式还会把 dense 线性层（`lm_head`、GDN qkv/z/out、
全注意力 o_proj、PLE key/value、共享专家）在加载时量化为 W8A8 int8，并以 `block_m=1` 专用 AWQ GEMV
与 M=1 GEMV fast path 降低 decode 开销；prefill 按槽位数分块（`chunk = slots // top_k`，`block_m=16`）。

```bash
# 单张 5070 Ti（torch 中为 cuda:1），推荐组合
python examples/run_qwen4.py --devices cuda:1 --expert-cache --preload-ple \
  --prompt "用三句话介绍一下杭州的历史文化和现代发展。" --reasoning-effort off --max-new-tokens 128

# 可选：指定每层 GPU LRU 槽位数；不预读 PLE 页缓存可减少加载时间但 decode 变慢
python examples/run_qwen4.py --devices cuda:1 --expert-cache --gpu-experts 177 \
  --prompt "..." --max-new-tokens 64
```

真实 checkpoint 单卡实测（5070 Ti 16GB，177/256 槽位，`--preload-ple`）：加载约 33.5 s（OS 页缓存热时
约 23 s；PLE 表 21.5 GiB 顺序预读进页缓存），缓存命中率约 94–97%，稳态 decode 中位数 7.92 ms/tok、
均值 7.89 ms/tok（~125–127 tok/s），decode graph 捕获约 37 ms，显存 allocated 13.74 GiB /
max reserved 14.40 GiB。相比 `--hybrid-moe`（~35 tok/s）约 3.5 倍；混合路径保留用于需要逐位一致
CPU 专家语义或显存/内存受限的场景。

## MTP 投机解码（贪心）

checkpoint 的 `text_config.mtp` 为单层 full-attention + MoE 的 MTP head（使用主模型 embed_tokens 与
lm_head）；checkpoint 中没有 DFlash2/draft 模型权重，但可用独立的 DFlash2 draft 模型（见下节
`--dflash2-path`）。MTP 投机解码为贪心；`temperature > 0` 自动回退普通采样。`--mtp-steps N` 表示每轮
提议 N 个 draft token、验证 batch 长度 N+1：

```bash
python examples/run_qwen4.py --devices cuda:1 --expert-cache --preload-ple --mtp-steps 1 \
  --raw-prompt --prompt "The capital of France is" --max-new-tokens 64
```

- 实现：主模型 prefill 的最后一层 raw hc_state 按 `(token, 前一 token hidden)` 成对写入 MTP KV
  （cell = token position - 1），随后每轮 draft 链（单层 MTP，复用主模型 lm_head）→ 主模型 CUDA Graph
  一次验证 `[anchor, d1..dk]`（全注意力用 `multi_seq_lens` 逐 query 读取历史 KV，GDN 支持带 conv 历史的
  增量 batch）→ 接受连续匹配 draft 前缀。部分接受时用验证图记录的 GDN 输入经捕获的 rollback CUDA Graph
  重放恢复 GDN/PLE 状态；接受 draft 的 MTP KV 用主模型 raw hc_state 覆盖。贪心输出与普通生成逐 token
  一致（`tests/test_qwen4.py` 的 tiny 对照覆盖拒绝/部分接受/全部接受/EOS/max_new_tokens 与状态复用）。
- 优化：小 batch 验证（T<=4）走 `block_m=1` 静态 assignment layout（跳过 `moe_align_block_size` 与
  padding 行）；rollback 捕获为 CUDA Graph；验证/起草/rollback 均为单图 replay。
- 实测（单张 5070 Ti 16GB，`--expert-cache --preload-ple`，64 token 贪心输出，MTP 槽位 165/256）：
  `--mtp-steps 1` 端到端约 140–155 tok/s（同口径普通 decode 约 114–116 tok/s，约 +23–33%；英文/code
  prompt 接受率高时接近 155 tok/s，中文 prompt 在低接受率下可能持平或略慢）；`--mtp-steps 2/3` 因
  验证 batch 带来的专家权重读取与 cache miss 增加而慢于 `--mtp-steps 1`。实测英文/code prompt 单
  draft 接受率约 91–97%（平均接受率随语言/内容波动，约 55–95%），第二个 draft 约 15–20%。因此单卡
  16GB 上推荐 `--mtp-steps 1`（若更看重确定性/显存，保持默认 `--mtp-steps 0`）。
- 说明：真实模型的 MoE `moe_sum_reduce` 使用浮点 atomicAdd，bf16 下接近的 logits 在不同运行/batch
  形状间可能翻转，因此真实模型上投机与普通生成的贪心 token 不保证逐位一致；tiny 对照测试为逐位一致。

## DFlash2 投机解码（贪心）

除 MTP 外，可加载独立的 Qwen4 DFlash2 draft 模型（5 层、block_size 8、target_layer_ids
`[19, 23, 27, 31, 35]`；本机路径
`D:\work2026\seppia\work\modelscope\Qwen4-35B-A3B\DFlash2`）做多 token 投机解码，与 `--mtp-steps`
互斥（贪心；`temperature > 0` 回退普通采样；支持单卡 expert-cache 与双卡层切分）：

```bash
python examples/run_qwen4.py --devices cuda:1 --expert-cache --preload-ple \
  --dflash2-path "D:\work2026\seppia\work\modelscope\Qwen4-35B-A3B\DFlash2" \
  --raw-prompt --prompt "The capital of France is" --max-new-tokens 64
```

- 参数：`--dflash2-path DIR` 启用（默认不加载）；`--dflash2-bf16` 保留 bf16 draft（默认 on-the-fly
  W8A8 int8 + int8 codebook）；`--dflash2-drafts N` 每轮 draft 数，默认 `min(3, 7)`（建议 3；k=4 因
  verify batch 增大略慢）。
- 实现：主模型 prefill 捕获 target 层 `[19, 23, 27, 31, 35]`（实际为各 L+1 层的注意力输入 `mixed`）
  作为 context tap，经 draft `fc`/`hidden_norm`/k-v 投影（k RMSNorm + NeoX RoPE）写入 draft KV；每轮 draft block
  `[anchor, mask...]` 经 grouped conv + sliding-window GQA + SwiGLU 一次产出 3 个 draft，主模型 CUDA Graph
  一次验证 `[anchor, d1..dk]`，接受连续匹配前缀 r 后回滚主状态到 `old_pos + r + 1` 并提交对应 taps；
  selector 使用 predecessor/successor codebook 贪心选 token。draft/verify/commit/rollback 均为捕获的
  CUDA Graph。
- 实测（单张 5070 Ti 16GB，`--expert-cache --preload-ple`，EOS 停止，5 prompts，96 token 上限）：
  `--dflash2-drafts 3` 平均 tok/round=2.50、decode **~154 tok/s**（k=4 **~148 tok/s**，2.71 tok/round；
  greedy 输出受 MoE atomicAdd 影响跨运行有波动；code/英文 prompt 165–181 tok/s、k=4 可达 226 tok/s，
  中文短答接受率低时约 113 tok/s）；单 prompt 256 token 稳态 plain 6.37 ms/tok（157 tok/s）、DFlash2
  6.33 ms/tok（158 tok/s，平均接受率随 prompt 波动）。稳态 warm-cache verify graph（m=4，pre+post
  两段）**10.5–12.4 ms**、draft graph **1.5–1.65 ms**；warm 固定 prompt 约 13.0–14.0 ms/round
  （188 槽位，含 cache miss fill；profile 口径），专家缓存槽位 **183/256**（`--gpu-experts 188` 时
  显存 allocated 13.96 GiB / max reserved 14.59 GiB），DFlash2 模式把 embedding 表放 host RAM 省出 ~1 GiB。
- 优化：DFlash2 + `--expert-cache` 单卡模式将 `embed_tokens` 放 CPU RAM（预填小 staging buffer 供 plain
  decode graph / verify graph / draft graph 使用）；按校准语料生成的热专家排序
  `tinyinfer/models/qwen4_hot_experts.json` 在加载时作为初始 GPU 槽位种子（183 槽位静态覆盖率约
  96.1%，实测 hit 率 95.0–98.1%、misses/round 19–55，较优化前 88–91%、123–187 显著下降）；PLE host
  gather 按 shard 排序向量化 dequant，anchor token 的 gather 与 draft graph 重叠、剩余 token 的 gather
  与 verify pre-PLE 层（layer 0）GPU 重叠；verify graph 按 PLE 层切两段、recorder/snapshot/rollback
  拷贝改 `torch._foreach_copy_` 批量；多 token verify attention 合并为一次 batch decode；DFlash2 draft
  减少 cast/量化重复并优化 grouped conv；GDN `in_proj_qkv/z` 与 `b/a` 合并为 `in_proj_qkvz` /
  `in_proj_ba` 并接入向量化 `fused_qkvzba_split_reshape_cat`（每层 2 次量化 + 4 次线性 → 1 次量化 +
  2 次线性 + 1 次 split）；tinyops 侧优化 mHC（`hc_mix` up 分块 + group 并行、`hc_combine`
  按 (row, branch) 并行）、GDN `causal_conv` 通道分块、`linear_w8a8` GEMV 预取与 `linear` 小 N 路径。
- 说明：DFlash2 对主模型 hidden 质量敏感；调试中修复了 `_FullAttnState.write` 在 `num_key_value_heads>1`
  时的 KV 布局错误（缓存布局 `(num_blocks, Hk, block_size, D)`），修复后 GQA decode/verify 正确性由
  tiny 测试覆盖。真实模型 greedy 输出同样不保证与 plain 逐位一致（MoE atomicAdd 导致跨运行波动）。

### 双卡层切分 + DFlash2（3080 Ti 12GB + 5070 Ti 16GB）

```bash
python examples/run_qwen4.py --devices cuda:0,cuda:1 --dense-quantized --preload-ple \
  --dflash2-path "D:\work2026\seppia\work\modelscope\Qwen4-35B-A3B\DFlash2" \
  --prompt "用三句话介绍一下杭州的历史文化和现代发展。" --reasoning-effort off --max-new-tokens 128
```

- 实现：verify 图按设备分组拆分（16 / 24 层切分时为 cuda:0 的 layers 0–15 与 cuda:1 的
  layers 16–39+head），并在首个 host PLE 层（layer 1）前再切一段让 PLE host gather 与 pre 图重叠；
  跨卡 hidden 通过每设备专用 stream + CUDA event 与 `hidden_in` staging buffer 传递（不在 graph 内做
  跨卡拷贝）；draft / commit / lm_head 位于最后一张卡，`embed_tokens` 在第一张卡时用 `draft_emb_buf`
  传递 block 嵌入；tap 捕获层若不在 draft 卡则写本地 `remote_taps` 并在 verify 后拷入 `taps_buf`；
  rollback 图按 `keep` × 设备分别捕获（两卡可并行回放），recorder flush / snapshot / rollback 的
  `torch._foreach_copy_` 均按设备分组。仅 MTP 仍限单设备。
- 实测（`--dense-quantized --preload-ple`，16 / 24 层切分，k=3）：稳态 `_round+_commit`
  **13.0–13.2 ms/round**；按 draft 接受率 2.17–3.04 tok/round 对应 **~165–234 tok/s**（code prompt
  接受率高时 234 tok/s；greedy 输出受 MoE atomicAdd 影响跨运行波动）；显存 allocated
  7.73–7.76 / 10.63–11.05 GiB、峰值 8.07 / 11.45 GiB。`--dense-quantized` 普通双卡 decode 中位数
  7.11 ms/token（~136 tok/s）。
- 测试：新增 `test_qwen4_dflash2_multidevice_tiny`（2 卡 tiny 模型：2/2 层切分、tap 跨卡 remote_taps、
  跨卡 hidden 传递、rollback/commit 与 plain greedy 逐位一致）。

## 说明

- PLE n-gram 表（128 个 shard 的 int8 权重 + group-32 scale）常驻宿主机 mmap，不占显存；
  `--preload-ple` 会在加载时把整表顺序读入 OS page cache；
- 全注意力 q/k/v 投影为 int8 W8A8，路由专家为 int4（加载时重打包为 tinyops AWQ int4 走
  `grouped_gemm_w4a8`）；其余权重（o_proj、共享专家、GDN、mHC、router、norm、embed、lm_head）在
  checkpoint 中为 bf16，expert-cache 模式加载时会把其中 dense 线性层及 mHC down/up 权重转成 per-row
  symmetric int8（mHC int8 同时释放约 0.32 GiB bf16 权重）；
  DFlash2 + expert-cache 单卡模式还会把 embed 表放 host RAM 以换取更多专家槽位；
- 仅支持单序列文本生成；序列长度上限 2051（QSA 稀疏索引器路径未实现，超过报错）；
- 2 卡（如 3080 Ti 12GB + 5070 Ti 16GB）按显存自动切分（16 / 24 层）；`--dense-quantized` 可把 dense
  线性层转 W8A8（双卡普通 decode ~136 tok/s），双卡也支持 DFlash2 投机解码（~165–234 tok/s）；
- 单卡显存不足时有两种单卡 MoE 路径（均需 `quantized=True` 且单设备）：
  - `--expert-cache`（推荐）：全部专家在 pinned host，GPU LRU 槽位缓存，decode ~125 tok/s（DFlash2 投机 ~150–165 tok/s）；
  - `--hybrid-moe`：热点专家常驻 GPU、冷专家 CPU 计算并动态重平衡，decode ~35 tok/s，与全 CPU 路径
    逐位一致。

细节见 [docs/plan.md](../plan.md) 第 20 节；单卡 tinyinfer 与 seppia 的 profile 对比分析见 [profile-vs-seppia.md](profile-vs-seppia.md)。
