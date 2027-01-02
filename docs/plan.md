# tinyinfer 规划

一个小型推理框架（仅服务端），参考 SGLang 的模块划分但大幅裁剪：目标模型为 **Qwen3.5-4B**（文本路径），算子全部来自同目录的 `../tinyops`；KV cache 只做 **paged attention**（不做 radix/前缀缓存）；预留 TP / PP 接口。

## 1. 范围

**做**

- Qwen3.5-4B 文本模型：24 层 GatedDeltaNet（GDN）+ 8 层 Full Attention（每 4 层 1 个）+ dense SwiGLU MLP
- 分页 KV cache（仅 Full Attention 层）+ GDN 状态池（conv state / recurrent state）
- Continuous batching 调度（混合 prefill + decode batch）
- OpenAI 兼容 HTTP 服务端（chat/completions，含 SSE 流式）
- TP / PP 接口（默认 tp=pp=1，接口先定好）

**不做**

- radix / 前缀缓存、KV 块共享
- 视觉编码器（Qwen3.5-4B 的权重是 VL checkpoint，只加载文本部分）
- MTP / 投机解码、LoRA、embedding 接口（量化只做 M6 的 W8A8 int8，不做其他量化方案）
- chunked prefill（v1 要求 prompt 一次放下；后续通过 tinyops 新增 paged prefill 算子补）
- CUDA Graph（后续可选优化；tinyops 算子均兼容）
- 多机、DP attention、PD 分离

## 2. 参考实现

- SGLang（裁剪后的 Windows 分支）：`sglang-windows/src/sglang/srt/models/qwen3_5.py`
- HuggingFace transformers 5.17+ 的 `transformers/models/qwen3_5/modeling_qwen3_5.py`（精度对照基准）
- tinyops 算子库：`../tinyops/README.md`

## 3. Qwen3.5-4B 架构事实

来自 `Qwen/Qwen3.5-4B` 的 `config.json`（`text_config`）：

| 项 | 值 |
|---|---|
| 层结构 | `num_hidden_layers=32`，`layer_types` 为 3 个 `linear_attention` + 1 个 `full_attention` 循环（24 GDN + 8 Full Attn），dense MLP |
| hidden / intermediate | 2560 / 9216，SwiGLU（silu），`rms_norm_eps=1e-6` |
| RMSNorm | Gemma 式：`y = x * rsqrt(mean(x^2)+eps) * (1 + w)`，含 `q_norm` / `k_norm`（head_dim 维度） |
| Full attention | 16 Q heads / 4 KV heads，head_dim=256，`attn_output_gate=true`（q 与 gate 每 head 各 256 维），partial RoPE：`rotary_dim = 256 * 0.25 = 64`，`rope_theta=1e7`，`mrope_section=[11,11,10]`（纯文本时 3 轴位置相同，等价 1D RoPE） |
| GDN | key 16 heads × 128，value 32 heads × 128（GVA 2:1），conv kernel=4，`mamba_ssm_dtype=float32`（recurrent state fp32），输出 `RMSNormGated(silu, norm_before_gate)` |
| MLP | `gate_proj/up_proj/down_proj`，无 bias |
| 词表 / 权重 | `vocab_size=248320`，`tie_word_embeddings=true`，bf16 总参数约 4.2B ≈ 8.4 GB |
| 上下文 | `max_position_embeddings=262144` |
| checkpoint 前缀 | `Qwen3_5ForConditionalGeneration`（VL）：文本权重在 `model.language_model.*`，需跳过 `model.visual.*`、`mtp.*`、`rotary_emb.inv_freq`；`lm_head.weight` 因 tied 可复用 embedding 权重 |

## 4. 目录结构

```
tinyinfer/
├── pyproject.toml
├── docs/plan.md
├── tinyinfer/
│   ├── __init__.py
│   ├── config.py            # ModelConfig（text_config 解析）+ ServerArgs
│   ├── models/
│   │   ├── base.py          # BaseModel / 层基类 / 权重加载约定
│   │   ├── qwen3_5.py       # Qwen3_5ForCausalLM + Qwen3_5GatedDeltaNet + Qwen3_5Attention
│   │   ├── pi05.py          # pi0.5 VLA：SigLIP + 双专家 Gemma + adaRMS + flow matching
│   │   ├── whisper.py       # Whisper 语音模型：conv encoder + causal decoder + KV cache
│   │   └── registry.py      # model_type -> 模型类
│   ├── layers/
│   │   ├── linear.py        # Replicated / Column / Row / MergedColumn / QKV / VocabEmbedding / LMHead
│   │   ├── norm.py          # GemmaRMSNorm / RMSNormGated 封装
│   │   ├── rotary.py        # RoPE cos/sin 缓存（1D 位置，partial rotary）
│   │   ├── attention.py     # PagedAttentionBackend：prefill / decode / KV 写入
│   │   └── linear_attn.py   # GatedDeltaNet：conv + GDN core + 状态存取
│   ├── cache/
│   │   ├── kv_pool.py       # 分页 KV 块分配器
│   │   ├── gdn_state_pool.py# GDN conv / recurrent 状态槽位池
│   │   └── scheduler.py     # continuous batching 调度器
│   ├── executor/
│   │   ├── forward_batch.py # ForwardBatch 数据结构
│   │   └── model_runner.py  # embed → layers → norm → logits / sample
│   ├── parallel/
│   │   ├── context.py       # ParallelContext（tp/pp rank/size）
│   │   ├── comm.py          # CommBackend 抽象（Windows 默认 gloo）
│   │   └── pp.py            # PPProxyTensors / PP stage 切分
│   ├── sampling/sampler.py  # greedy / temperature / top-p / top-k / stop
│   ├── vla/
│   │   └── pi05_policy.py   # pi0.5 预处理（图像/状态/提示词）、norm stats、流式 RNG
│   ├── audio/
│   │   └── whisper_transcriber.py # Whisper 前端 + 贪心解码 + 语言检测
│   ├── server/
│   │   ├── engine.py        # 后台调度线程 + 请求队列 + 流式输出事件
│   │   ├── tokenizer.py     # HF AutoTokenizer + chat template + 增量 detokenize
│   │   ├── http.py          # FastAPI / uvicorn 接口（OpenAI 兼容）
│   │   ├── pi05_http.py     # RUABench ruabench.pi05.v1 协议服务
│   │   └── whisper_http.py  # OpenAI /v1/audio/transcriptions 服务 + WAV 解码/重采样
│   └── utils/
│       └── weights.py       # safetensors 流式加载、stacked 映射、mmap
├── tools/
│   ├── convert_pi05_checkpoint.py  # orbax -> safetensors（需 openpi/jax 环境）
│   └── gen_pi05_reference.py       # openpi 参考输出（用于数值对照测试）
├── tests/
├── benchmark/
└── examples/
    ├── run_server.py
    ├── run_pi05_server.py
    └── run_whisper_server.py
```

## 5. 模型层与 tinyops 映射

| 模块 | 计算 | tinyops 算子 |
|---|---|---|
| Embedding / lm_head | 查表；末 token hidden → logits（4B 与 embedding 共享权重） | `embedding`、`linear` |
| 全部 RMSNorm（input/post/final/q_norm/k_norm） | `x·rsqrt(mean(x²)+eps)·(1+w)` | `gemma_rmsnorm` |
| 所有投影、MLP | `x @ Wᵀ` | `linear` |
| MLP | gate_up_proj 合并（gate 行在前、up 行在后） | `gated_activation(x, "silu")`（或分开的 `silu_and_mul`）+ `linear` |
| Full Attn QKV | `qkv_proj` 输出宽 `16*512 + 2*4*256 = 10240`：`[q_gate 8192 | k 1024 | v 1024]`；`q_gate.view(T,16,2,256)` 拆 q / gate | `linear` |
| q/k norm | 按 head 对 256 维做 Gemma RMSNorm | `gemma_rmsnorm`（输入 reshape 为 `(T*H, 256)`） |
| RoPE | q `(T,16,256)`、k `(T,4,256)`，仅旋转前 64 维 | `apply_rope`（cos/sin `(T,64)` fp32 半重复布局） |
| Full Attn prefill | ragged causal，`sm_scale=1/16` | `attention_prefill(cu_seqlens_q)` |
| Full Attn decode | paged KV cache | `attention_decode(k_cache, v_cache, block_table, seq_lens)` |
| 输出门控 | `attn_out * sigmoid(gate)` | `sigmoid_gate_mul` |
| GDN 输入投影 | 合并 `in_proj_qkvz`（qkv 8192 + z 4096）与 `in_proj_ba`（b 32 + a 32） | `linear` |
| GDN 前置卷积 | prefill ragged；decode 单 token 增量 | `causal_conv`（split `[2048,2048,4096]`，silu）、`causal_conv_decode(state_indices)` |
| GDN 核心 | GVA 2:1，fp32 状态池，内置 q/k L2 norm | `attention_gdn(scale=1/√128, initial_state/output_state, cu_seqlens / state_indices)` |
| GDN 输出归一化 | `rmsnorm(x, w) * silu(z)` | `rmsnorm_silu_mul` |
| 残差 | `hidden = residual + out` | torch add |

**tinyops 暂缺、v1 在 tinyinfer 内用纯 torch 补的小逻辑**（后续可下沉为 tinyops 算子）：

1. 分页 KV 写入：prefill 时按 `block_table` 把 K/V scatter 进 paged cache
2. GDN prefill 后状态落池：conv_state 写最后 `K-1=3` 行原始 `mixed_qkv`；recurrent state 从 `(B,32,128,128)` fp32 拷入槽位池
3. 采样与 logits 处理（top-k/top-p/greedy）

## 6. KV Cache 与 GDN 状态池

### 6.1 Paged KV（仅 8 个 Full Attention 层）

- 每层 `k_cache / v_cache`：`(num_blocks, 4, block_size, 256)`，bf16，`block_size` 默认 16
- 每 token 占用：8 层 × 2 × 4 heads × 256 × 2 B = **32 KB/token**（1 GB ≈ 32k token）
- 分配器：free block 列表 + 每请求 block 表（固定容量行 `max_context_len / block_size`，int32，直接喂 `attention_decode`）；请求结束整条回收
- 不做 radix、不做块共享、不做前缀复用

### 6.2 GDN 状态池（24 个 GDN 层）

- 每层 `conv_state`：`(max_running_reqs, 8192, 3)` bf16（48 KB/槽）
- 每层 `recurrent_state`：`(max_running_reqs, 32, 128, 128)` fp32（2 MB/槽）
- 合计约 **49 MB / 请求槽**；槽位号复用请求运行槽位，`max_running_reqs` 默认 8~16（0.4~0.8 GB）
- prefill 从零状态开始（`attention_gdn` 不给 initial_state，拿 output_state 后落池）；decode 通过 `state_indices` 原地更新

### 6.3 显存预算（GPU0 5070 Ti 16GB，也可降配跑 3080 Ti 12GB）

- 权重 ~8.4 GB（embedding 1.27 GB 与 lm_head 共享）
- KV 池按 MB 配置（默认如 1024 MB ≈ 32k token）
- GDN 状态池按 `max_running_reqs` 配置
- 启动时校验剩余显存，不足则报错

## 7. ForwardBatch 与调度

`ForwardBatch` 字段：

- `input_ids (T,)`、`positions (T,)`
- `req_slot_ids (B,)`（映射请求 → KV/状态槽）
- `seq_lens (B,)`（本步结束后各请求 KV 长度）
- `block_tables (B, max_blocks)` int32
- `cu_seqlens_q (B_pre+1,)`、`prefill_token_count`、`forward_mode`

调度策略（continuous batching）：

- 每步 batch = **decode 组**（运行中请求各 1 token）+ **prefill 组**（新准入请求的整段 prompt），受 `max_num_batched_tokens` 限制
- token 顺序固定为“先 decode 后 prefill”，各层对两组分别调用对应算子，再按原顺序合并输出
- GDN 层：prefill 组走 `causal_conv(cu_seqlens)` + `attention_gdn(cu_seqlens)` + 状态落池；decode 组走 `causal_conv_decode(state_indices)` + `attention_gdn(state_indices)`
- Full Attn 层：prefill 组走 `attention_prefill` + KV 写入；decode 组走 `attention_decode`
- 请求结束条件：eos / stop 字符串 / `max_tokens` / 客户端断开 → 释放 KV 块与 GDN 槽位
- 资源不足时请求留在 waiting 队列；v1 不做抢占/重算

## 8. 服务端

- `Engine`：后台调度线程跑循环；HTTP 层提交请求，通过 asyncio 队列接收增量 token 事件
- 接口（FastAPI + uvicorn，环境已安装）：
  - `POST /v1/chat/completions`（支持 `stream=true`，SSE `data: {...}\n\n` + `[DONE]`）
  - `POST /v1/completions`
  - `GET /v1/models`、`GET /health`
- 采样参数：`temperature / top_p / top_k / max_tokens / stop / seed / ignore_eos`，默认 greedy
- tokenizer：HF `AutoTokenizer`（Qwen3.5 tokenizer + chat template），增量 detokenize 处理多字节字符边界
- 仅文本生成

## 9. TP / PP 接口（本阶段只留接口，默认 tp=pp=1）

- `ParallelContext(tp_rank, tp_size, pp_rank, pp_size, ...)` + `CommBackend` 抽象（`all_reduce / all_gather / broadcast / send / recv / barrier`；Windows 用 gloo）
- 线性层预置分片能力（sglang / transformers tp_plan 约定）：
  - 列并行（切输出行）：`qkv_proj`、`gate_up_proj`、`in_proj_qkvz`、`in_proj_ba`
  - 行并行（切输入列 + all-reduce 钩子）：`o_proj`、`out_proj`、`down_proj`
  - 词表并行：`embed_tokens`、`lm_head`（tied 权重需同步切分）
  - head 切分：Full Attn 16 Q heads / 4 KV heads（tp>4 时 KV 复制）；GDN 16 key heads / 32 value heads
  - 复制：所有 norm 权重、`A_log`、`dt_bias`
  - size=1 时退化为普通模块
- PP：
  - `make_pp_layers` 连续层切分；首 stage 持 `embed_tokens`，末 stage 持 `norm + lm_head + sampler`
  - stage 间通过 `PPProxyTensors = {"hidden_states": ...}` 传递
  - 模型 `forward(input_ids, positions, forward_batch, input_embeds=None, pp_proxy_tensors=None)` 签名与 sglang 一致
  - v1 只实现单 stage；后续可加单进程多卡顺序接力（Windows 下经 CPU 中转）或多进程

## 10. 实施阶段与验收

| 阶段 | 内容 | 验收 |
|---|---|---|
| M0 | 骨架、config、权重流式加载（前缀剥离 + qkv/gate_up/qkvz/ba 合并 + tied 权重）、HF 参考脚本 | 逐张量对比加载结果；能从 `Qwen/Qwen3.5-4B`（hf-mirror，~8.4 GB）加载到 GPU |
| M1 | 单请求 prefill + decode 循环，paged KV + GDN 状态池 | 与 HF `Qwen3_5ForCausalLM` 对同一 prompt 贪心对比：首 token logits 对齐、连续 32 token 输出一致（容许 bf16 平局） |
| M2 | KV 块分配器、状态槽池、continuous batching、采样参数 | 块分配/回收单测；多请求并发（混合 prefill/decode）输出与单请求一致 |
| M3 | FastAPI 服务、tokenizer/chat template、SSE 流式、stop 处理 | `/v1/chat/completions` 流式与非流式端到端输出正确 |
| M4 | `parallel/` 接口层：ParallelContext、CommBackend(gloo)、分片线性/词表层、PPProxyTensors | tp=pp=1 下全量测试通过；接口可被后续多卡实现复用 |
| M5 | pi0.5 VLA：orbax 权重转换、SigLIP + 双专家 Gemma + adaRMS + flow matching、预处理、RUABench pi05 HTTP 服务 | 与 openpi JAX 参考在同一观测 + 固定噪声下 actions 最大误差 < 0.01；服务端协议测试通过 |
| M6 | Qwen3.5-4B W8A8 int8 量化：权重 per-channel int8 + 激活 per-token 动态 int8，`--quantization w8a8` 开关 | 量化后权重显存下降 > 30%；与 bf16 同前缀 logits 余弦 ≥ 0.97、贪心首 token 一致；测试全量通过 |
| M7 | Whisper 语音模型（whisper-large-v3）：conv encoder + causal decoder + 增量 KV cache、贪心解码（语言检测 / translate / suppress）、OpenAI `/v1/audio/transcriptions` 服务 | 与 HF 参考 logits 余弦 ≥ 0.999、贪心 token 一致；真实语音（中/英）转写与翻译文本与 HF 相同；测试全量通过 |

## 11. 数值与正确性注意点

- GDN recurrent kernel 与 HF 的 chunked 算法数学等价但累加顺序不同，fp32 状态允许小幅差异，验收以 logits 容差 + 贪心 token 一致为准
- `rmsnorm_silu_mul` 在 fp32 下计算后单次舍入，HF 是 `weight * norm(x).to(bf16) * silu(gate.float())`，可能有 1 ulp 差异
- q/gate 拆分得到的是 strided view，喂给 `gemma_rmsnorm` / `apply_rope` 前需 `.contiguous()`
- `apply_rope` 的 cos/sin 必须是半重复布局 `cat(freqs, freqs)`，与 HF `recomposition_frequencies` 一致
- `attention_gdn` 的 state 形状为 `(HV, D_v, D_k)`（value 维在前），与 tinyops 文档保持一致

## 12. pi0.5 VLA 支持（M5）

参考实现为 `RUABench-Policy/upstream_deps/openpi`（JAX），本地 checkpoint 为
`ruabench/ckpt/prepared/panda_gripper/pi05`（orbax，50×8 动作块）。

### 12.1 架构与 tinyops 映射

| 模块 | 计算 | 算子 |
|---|---|---|
| SigLIP So400m/14 视觉塔 | 27 层，hidden 1152，16 heads × 72；patch 14，224×224 → 256 token；输出投影到 2048 | `patch_embed`（fp32）、`layernorm`、`linear`、`gelu_tanh`、`attention_prefill(is_causal=False)` |
| 前缀专家（Gemma 2B） | 18 层，hidden 2048，MLP 16384，8 Q heads / 1 KV head × 256 | `embedding`、`gemma_rmsnorm`、`apply_rope`、`attention_prefill`、`gated_activation("gelu_tanh")`、`linear` |
| 动作专家（Gemma 300M） | 18 层，hidden 1024，MLP 4096，adaRMSNorm（timestep 调制），与前缀共享 MQA 注意力 | `adarmsnorm`、`gated_residual`、`linear`、`apply_rope`、`attention_prefill` |
| Flow matching | 10 步 Euler，`t=1→0`；time embedding 用正弦位置编码 + 2 层 MLP（fp32 计算） | `sinusoidal_time_embed`、`flow_update` |

要点：

- 前缀（512 图像 token + 有效提示词 token）双向注意力，动作块 50 个 token 之间也双向（ar_mask `[1, 0, ...]`），并对全部前缀双向；
- 被 mask 的 token（`right_wrist` 零图像、提示词 padding）不参与任何注意力，因此实现里直接丢弃，前缀 K/V 按层缓存供 10 个去噪步复用；
- RoPE：`freq_exponents = (2/D) * arange(D/2)`（NeoX rotate-half，fp32 计算后回 bf16）；
- 权重全部 bf16；`action_in_proj` 与 time MLP 按参考实现走 fp32 计算（bf16 权重提升到 fp32）。

### 12.2 权重转换

`tools/convert_pi05_checkpoint.py`（用 openpi 的 jax 环境运行）把 orbax 的 32 卡分片 checkpoint
还原为单机 numpy，按 PyTorch 布局转置/合并（qkv、gate_up、vision qkv），输出到
`d:/work2027/models/pi05-rbench-panda/`：`model.safetensors`（bf16，6.7 GB）、`config.json`、
`norm_stats.json`、`paligemma_tokenizer.model`。

### 12.3 预处理与后处理

`tinyinfer/vla/pi05_policy.py` 复刻 openpi 推理管线：

1. 状态 quantile 归一化（`q01/q99 → [-1,1]`）；
2. 提示词离散化状态编码：`Task: {prompt}, State: {8 个 256 档整数};\nAction: `，PaligemmaTokenizer（max_len 200）；
3. 图像 `resize_with_pad`：与 `openpi_client.image_tools` 一致，**PIL bilinear** 等比缩放 + 黑边填充到 224，转 `[-1,1]` fp32；`wrist_rgb` 为空时用全零图（与 openpi 服务端一致）；
4. 动作后处理：`Unnormalize(quantile)` → 前 7 维叠加原状态（`AbsoluteActions`，夹爪保持绝对）→ 取前 8 维；
5. `Pi05StreamRng`：按 (stream, episode) 维护噪声序列，复刻 RUABench `EpisodeRNG` 语义。

### 12.4 服务端

`tinyinfer/server/pi05_http.py` + `examples/run_pi05_server.py` 实现 `ruabench.pi05.v1` 协议：
`GET /metadata`（panda_8dof 契约）、`POST /infer`（PNG base64 图像 + state + prompt → 50×8 actions）、
`POST /reset`。错误返回 400/500 且带 `{"error": ...}`。

### 12.5 验证结果

- 与 openpi JAX 参考在同一观测、固定噪声下对比：actions 最大绝对误差 0.0032、平均 3.3e-4；
  中间张量：lang embedding 逐位一致，视觉特征差异 ≤ 2 ulp（bf16），`v_t` 首步最大误差 0.016；
- 预处理：tokenizer / state 归一化 / resize 与 openpi 输出逐位一致；
- 单次推理（5070 Ti，10 步）约 125 ms，权重加载约 3.4 s；
- 测试：`tests/test_pi05.py` 8 项（含真实权重对照与 HTTP 端到端），全量 27 项通过。

## 13. W8A8 int8 量化支持（M6）

开关：`load_model(..., quantization="w8a8")` / `ServerArgs.quantization` / `examples/run_server.py --quantization w8a8`。
加载流程先按原 dtype 流式加载 bf16 权重，再调用模型 `quantize_weights()` 就地量化并释放原权重。

### 13.1 方案与 tinyops 映射

| 环节 | 计算 | 算子 |
|---|---|---|
| 权重量化 | 2-D 权重按输出通道对称 int8：`scale = max_abs(w_row) / 127`，`q = round_half_even(w / scale)` | `tinyops.quantize_per_channel` |
| 激活量化 | 每个 token 行按 `max_abs / 127` 动态量化 | `tinyops.quantize_per_token` |
| 线性层 | `y = (x_q @ w_q^T) * (x_scale * w_scale) + bias`，输出回原 dtype（bf16） | `tinyops.linear_w8a8`（K/N 为 16 倍数走 CUTLASS int8 Tensor Core，否则回退朴素 kernel） |
| 融合 SwiGLU + 量化 | `silu(gate) * up` 后直接 per-token 量化，喂给 `down_proj` | `tinyops.silu_and_mul_quant` |

接入范围：

- 所有 `LinearBase` 子类：full attention 的 `qkv_proj` / `o_proj`，GDN 的 `in_proj_qkvz` / `in_proj_ba` / `out_proj`，
  MLP 的 `gate_up_proj` / `down_proj`，以及 `lm_head`（153 个线性层）；
- embedding、GDN 的 `conv1d` / `A_log` / `dt_bias` / norm 保持 bf16；tied 模型里 `embed_tokens` 保持 bf16，
  `lm_head` 量化成独立的 int8 副本（权重显存 7.83 GiB → 5.11 GiB）；
- MLP 融合路径（后续在 15.3 进一步合并为单个 GEMM）：输入量化一次 → `gate_up_proj.forward_quantized`
  → `silu_and_mul_quant` → `RowParallelLinear.forward_quantized`；
- 未量化模型路径完全不变（`quantization=None` 时不注册/不使用量化 buffer）。

### 13.2 验证结果（真实 Qwen3.5-4B，3080 Ti 12GB）

- 权重显存 7.83 GiB → 5.11 GiB，量化加载约 3.8 s；
- 同一 prompt 下 teacher-forced 16 步 logits 对比：最大差 2.50、平均 0.256、最小余弦 0.9736；
  top-1 一致 14/16，贪心首 token 一致，生成文本仍连贯；
- 误差主要来自 GDN 层的线性投影（24 层递推状态放大）；若只把 GDN 线性层留 bf16，同前缀最小余弦 0.984、
  top-1 一致 15–16/16，但为保持标准 W8A8 语义默认全部量化；
- decode 中位约 14.1 ms/tok（bf16 约 15.1 ms/tok）：M=1 走 int8 Small tile GEMM，收益主要来自显存而非速度；
- 合成 tiny 模型（fp32）：logits 最大差 0.0032、余弦 0.999965、贪心 8/8 一致；融合 MLP 与显式路径误差 < 1e-4；
- 测试：`tests/test_quantization.py` 4 项（非法 quantization 报错、融合 MLP 等价、合成模型对照、真实权重对照），
  全量 31 项通过。

### 13.3 预量化 checkpoint 加载

`load_model` 会读取 `config.json` 的 `quantization_config`：compressed-tensors `int-quantized`
（对称 per-channel int8 权重 + 动态 per-token int8 激活，即 `weight` int8 + `weight_scale` fp32）会自动
按 `quantization="w8a8"` 加载，无需先加载 bf16 再量化：

- `LinearBase._init_quantized_buffers()` 在遇到 int8 权重时分配 `weight_q` / `weight_scale` 并释放 bf16 权重；
  `_prepare_weight_tensor` / `_prepare_scale_tensor` 区分 float / int8 目标缓冲；
- `ColumnParallelLinear`（按行切 weight 与 scale）、`RowParallelLinear`（weight 按列切、scale 复制）、
  `MergedColumnParallelLinear`（`load_shard` / `load_scale_shard`）、`_GDNInputProjection`（q/k/v/z 按头切分）
  都支持 int8 分片与 scale 分片；`weight_scale` 允许 `(N,)` 或 `(N, 1)`；
- qkv / gate_up / in_proj_qkvz / in_proj_ba 的 int8 分片与 scale 分片分别合并到对应 buffer；
- 混合 checkpoint（如只量化 MLP / full attention）：未量化线性层照常加载 float 权重，随后由
  `quantize_weights()` 补量化（`is_quantized` 的层自动跳过）；
- 校验：int8 权重缺少 `weight_scale` 报错；float 模型（`quantization=None`）直接加载 int8 checkpoint 时报错并提示
  `quantization='w8a8'`。

实测（ModelScope `hygon/Qwen3.5-4B-Channel-INT8-w8a8`，2 分片共 5.37 GB，下载到 `D:\models\Qwen3.5-4B-W8A8`）：

- 张量与 bf16 checkpoint 同名（`model.language_model.*`），256 个线性层为 int8 `weight` + fp32 `weight_scale`
  （shape `(N, 1)`），`lm_head` / `embed_tokens` / `norm` / `conv1d` / `visual` 保持浮点；`load_model` 自动识别，
  `run_server.py` 无需 `--quantization`；
- 与 `tinyops.quantize_per_channel(bf16 权重)` 逐元素对比：约 92–93% 的 int8 值完全一致，其余差 1 LSB，
  scale 最大差 < 1e-5（同一 per-channel 对称 int8 方案，仅舍入细节不同）；
- 加载 2.9 s，权重显存 5.11 GiB（bf16 7.83 GiB），decode 中位 14.8 ms/tok；
- 与 bf16 同前缀 16 步：最大差 4.81、平均 0.244、最小余弦 0.963、top-1 15/16；与我们现场量化的 w8a8 对比：
  最大差 2.37、最小余弦 0.971、top-1 15/16——两者误差量级一致，精度差异来自 W8A8 本身而非实现；
- 序列敏感性：GDN 递推状态会把 1 LSB 权重差异放大——在部分 decode 序列（如现场量化模型自己贪心生成的
  `The capital of France is` 循环续写）的个别步，同一前缀下两者 logits 最大差可达 ~15（余弦 ~0.55），
  因此测试统一用 bf16 贪心 token 做 teacher-forcing 前缀；
- 服务端冒烟：`python examples/run_server.py --model-path D:\models\Qwen3.5-4B-W8A8` 直接可用，
  `/v1/chat/completions` 返回通顺中文回答；
- 测试：`tests/test_quantization.py` 新增合成预量化 / 混合 checkpoint 2 项与真实预量化对照 1 项，全量 34 项通过。

## 14. Whisper 语音模型支持（M7）

本地 checkpoint：ModelScope `AI-ModelScope/whisper-large-v3` 下载到 `D:\models\whisper-large-v3`
（`model.safetensors` 3.09 GB，1259 个张量，无独立 `proj_out.weight`，输出投影与 `decoder.embed_tokens` 共享权重）。
参考实现为 HF `WhisperForConditionalGeneration`（transformers 5.17）。

### 14.1 架构与 tinyops 映射

| 模块 | 计算 | 算子 |
|---|---|---|
| 前端 | HF `WhisperFeatureExtractor`：16 kHz 单声道 → 128 mel × 3000 帧（30 s，静音补零） | — |
| Encoder conv | conv1 (128→1280, k=3, pad=1) + GELU → conv2 (1280→1280, k=3, stride=2, pad=1) + GELU，输出 1500 帧 | `unfold + tinyops.linear`（tinyops 暂无通用 strided conv1d）、`gelu` |
| Encoder 层 | 32 层，d_model 1280，20 heads × 64，FFN 5120，pre-LN + 非因果 self-attn + GELU MLP | `layernorm`、`linear`、`attention_prefill(is_causal=False, sm_scale=1.0)`、`gelu` |
| Decoder 层 | 32 层，causal self-attn + cross-attn（encoder 状态 K/V 预计算一次复用）+ GELU MLP | `embedding`、`attention_prefill`、`linear`、`layernorm`、`gelu` |
| 输出投影 | hidden → vocab 51866；checkpoint 缺 `proj_out.weight` 时由 `decoder.embed_tokens` 补齐（tied） | `linear`（LinearBase，支持 `--quantization w8a8`） |

要点：

- 注意力按 HF 顺序在投影后先乘 `head_dim**-0.5`，再 `attention_prefill(sm_scale=1.0)`；
- decoder 增量解码：self-attn 每层保存 `(k, v)` cache（prompt 一次 prefill 后每步 1 token），cross-attn K/V 按层预计算；
- 所有线性层（513 个）为 `LinearBase`，`--quantization w8a8` 可现场量化；embedding / norm / conv 保持 bf16；
- `WhisperConfig` 从 `config.json` 解析，任意规格（tiny / large / turbo）均可加载。

### 14.2 解码流程（`tinyinfer/audio/whisper_transcriber.py`）

复刻 HF greedy + `return_timestamps=False`：

1. 起始 token `<|startoftranscript|>`；未指定 `language` 时单步 decoder 在 `lang_to_id` 语言 token 上取 argmax（与 HF `detect_language` 一致）；
2. prompt = `[<|startoftranscript|>, <|lang|>, <|transcribe|>|<|translate|>, <|notimestamps|>]`；
3. 每步屏蔽 `suppress_tokens`，首步额外屏蔽 `begin_suppress_tokens`，并屏蔽全部时间戳 token（`>= no_timestamps_token_id + 1`）；
4. 上限 `min(max_length, max_target_positions)`，遇 `<|eos|>` 停止；
5. 超过 30 s 的音频按 30 s 窗口分块转写（语言在首块检测后复用），文本以空格拼接（不输出时间戳）。

### 14.3 服务端（`tinyinfer/server/whisper_http.py` + `examples/run_whisper_server.py`）

- `GET /health`、`GET /v1/models`、`POST /v1/audio/transcriptions`（multipart：`file`、`model`、`language`、`task`、`response_format`）；
- `response_format`：`json`（`{"text"}`）、`text`、`verbose_json`（`task/language/duration/text`）；`task=translate` 输出英文；
- 音频解码：WAV PCM（8/16/24/32-bit，多声道下混），非 16 kHz 用 Hann 窗 sinc 重采样到 16 kHz（如 SAPI 22.05 kHz wav）；仅支持 WAV，其他格式返回 400；
- 推理加互斥锁，错误返回 400/500 且带 `{"detail": ...}`。

### 14.4 验证结果（真实 whisper-large-v3，3080 Ti 12GB，bf16）

- 合成 tiny 模型（fp32，2+2 层）：encoder / 全序列 logits 与 HF 最大误差 < 1e-4；prefill + 单 token 增量与全序列一致；
  W8A8 现场量化 logits 余弦 > 0.99；
- 真实模型：随机噪声音频下 encoder / logits 与 HF 余弦 > 0.999，贪心 token（指定语言与自动语言检测）与 HF `generate` 完全一致；
- 真实语音（Windows SAPI 合成英文 / 中文 wav，22.05 kHz 经重采样）：
  - en：`The quick brown fox jumps over the lazy dog.`（10 token，自动检测 en）
  - zh：`今天天气很好,我们一起去公园散步吧。`（16 token，自动检测 zh）
  - zh + `task=translate`：`The weather is very good today, let's go for a walk in the park.`
  - 以上三者文本与 HF `generate` 完全一致；
- 数值细节：真实语音下 encoder 存在大激活通道（层 24 激活幅值 ~1.2e3），bf16 舍入差异经 final LN 放大后
  encoder 余弦 0.9946 / 最大差 13.1，但 decoder logits 余弦 0.99996 / 最大差 0.25、12/12 top-1 一致，转写结果完全相同；
- 性能：bf16 加载 4.6 s、权重显存 3.00 GiB；3.8 s 英文音频转写中位 0.17 s、4.9 s 中文音频 0.25 s；
  W8A8 现场量化加载 2.4 s、显存 1.58 GiB、转写 0.32 s，token 与 bf16 完全一致；
- 服务端冒烟：`python examples/run_whisper_server.py --model-path D:\models\whisper-large-v3`，
  curl 上传 SAPI wav 返回 `verbose_json` 与 `text` 均正确；
- 测试：`tests/test_whisper.py` 8 项（tiny 对照 / 权重严格加载 / W8A8 / WAV 解码重采样 / HTTP 端到端 + 真实权重对照与真实服务），
  全量 42 项通过。

## 15. Decode 优化：CUDA Graph 与算子融合评估（M8）

### 15.1 瓶颈定位（torch.profiler，5 个 decode step，3080 Ti 12GB）

| 指标 | bf16 | W8A8（现场量化） |
|---|---:|---:|
| wall / GPU 时间（ms/tok） | 14.8 / 11.9 | 15.3 / 9.5 |
| 每步 kernel 启动数 | ~519 | ~857 |
| 线性层 GPU 时间（ms/tok） | 10.08（`linear`，~833 GB/s） | 7.36（`linear_w8a8` + 反量化，~597 GB/s） |
| 非线性 GPU 时间（ms/tok） | 1.81 | 1.58 |

结论：

- bf16 decode 已接近显存带宽上限：每 token 读 8.4 GB 权重，`tinyops.linear` 约 833 GB/s（约 91% 实测峰值），
  非线性的 `causal_conv_decode`（0.63 ms）/ `gemma_rmsnorm`（0.19 ms）/ `gated_activation`（0.18 ms）/ `add`（0.11 ms）
  合计仅约 15%；
- W8A8 GPU 时间降到 9.5 ms，但 CPU 侧每步约 857 次 kernel launch + 约 900 次 `aten::empty` 分配，
  把 wall 时间拖回 15 ms 左右，这是 CUDA Graph 的主要收益来源；
- 框架已使用 tinyops 现有融合算子（`gated_activation`、`rmsnorm_silu_mul`、`silu_and_mul_quant`、
  `causal_conv_decode`、`attention_gdn`、`sigmoid_gate_mul`、`gemma_rmsnorm`），
  再做算子融合最多只能再省约 0.5 ms/tok（约 4–5%），且需要新增 CUDA kernel（`add+rmsnorm`、`rmsnorm+quant`、
  更快的 `causal_conv_decode`、更高带宽的 int8 GEMV），本期不改 tinyops。

### 15.2 CUDA Graph 实现（`tinyinfer/executor/model_runner.py`）

- 仅对 **纯 decode batch**（`num_prefill_seqs == 0`）按 batch size 懒捕获图；prefill 与混合 batch 走 eager；
  条件：CUDA、`tp_size == pp_size == 1`、`block_tables` 形状为 `(B, max_blocks)`；
- 每个 batch size 一份静态输入缓冲（`input_ids / positions / seq_lens / req_slots / block_tables / token_seq_ids`）
  与捕获输出；replay 前把真实输入 `copy_` 进静态缓冲，返回 `output.clone()`；
- 捕获使用独立 scratch 资源，不污染真实请求状态：GDN 状态池多分配 1 个 scratch slot；
  每次捕获临时向 KV 池借 `B` 个 block，捕获结束立即归还（因此 `num_free_blocks` 守恒不变）；
  捕获后静态 `block_tables` 中的 scratch block id 在每次 replay 前会被真实 block table 覆盖；
- `RotaryEmbedding` 新增 `ensure_capacity()` 与 `static=True`（跳过 `max().item()` 边界检查），
  捕获前把 cos/sin 表建到 `max_blocks * block_size`，保证图内无 host 同步；
- 服务端默认开启：`ServerArgs.cuda_graph = True`，`examples/run_server.py` 提供 `--cuda-graph / --no-cuda-graph`；
  CPU 设备或 `tp/pp > 1` 自动退化为 eager；
- 捕获时机：每个 batch size 首次 decode 时执行 3 次 side-stream warmup 后捕获（一次性开销）。

### 15.3 框架侧融合与 CPU 侧开销优化（M8.1）

目标：减少每步 kernel 启动数与 `aten::empty` 分配数（收益同时体现在 eager 路径——prefill / 混合 batch /
`--no-cuda-graph`——以及图内节点数）。

- **GDN 输入投影合并为单个 int8 GEMM**：`in_proj_qkvz` 与 `in_proj_ba` 共享同一次 `quantize_per_token`，
  并在首次 W8A8 forward 时把两块 `weight_q` / `weight_scale` 拼进同一 buffer（`_merge_quantized_proj()`），
  两个模块的 buffer 改为该 buffer 的行切片视图（权重布局、参数名、`load_weights` / 预量化加载 / TP 切片均不变）；
  每步少 24 次 GEMM + 24 次反量化 kernel；
- **W8A8 MLP 合并为单个 GEMM**：`gate_up_proj.forward_quantized` 一次算完整 `gate|up`，
  `split(output_sizes)` 后接 `silu_and_mul_quant`（T=1 时列切片天然 contiguous，无拷贝；T>1 时各补一次 contiguous）；
  每步少 32 次 GEMM + 32 次反量化 kernel；删除不再使用的 `forward_two_shards`；
- **GDN 纯 decode / 纯 prefill 分支**（`Qwen3_5GatedDeltaNet.forward`）：不再 `torch.empty` 组装 q/k/v/out
  再逐段 `copy_`，直接使用 `causal_conv_decode` / `causal_conv` / `attention_gdn` 的输出；
  每步少 4 次分配 + 4 次拷贝 × 24 层；
- **Attention 纯 decode / 纯 prefill 分支**（`PagedAttentionBackend.forward`）：直接返回 `attention_decode` /
  `attention_prefill` 结果，只有混合 batch 才分配并拼接；每步少 1 次分配 + 1 次拷贝 × 8 层；
- **KV 写入索引每步只算一次**：`KVCachePool.token_indices()` 计算每个 token 的 `(block_id, offset)`，
  存入 `ForwardBatch.kv_block_ids / kv_offsets`，8 个 full-attention 层复用（图捕获时在图内计算一次，replay 自动重算）；
- **eager decode 跳过 last-token gather**：纯 decode 的 hidden 每行都是最后 token，直接 `lm_head(hidden)`；
- **调度器纯 decode 复用 `token_seq_ids = arange(B)` 张量**；图 replay 前不再重复拷贝静态 `token_seq_ids`。

其他可融合点（`add + gemma_rmsnorm`、`gemma_rmsnorm + quantize`、`causal_conv_decode` 提速、
更高带宽的 int8 GEMV）需要新增/改动 tinyops CUDA kernel，收益约 4–5%，本期不做（M8.2 已实现，见 15.5）。

### 15.4 实测结果（Qwen3.5-4B，真实文本 "The capital of France is"，贪心 24 token）

| 配置 | eager | CUDA Graph | 加速 |
|---|---:|---:|---:|
| bf16 | 14.35 ms/tok（69.7 tok/s） | 12.27 ms/tok（81.5 tok/s） | 1.17× |
| W8A8 现场量化 | 12.73 ms/tok（78.6 tok/s） | 9.20 ms/tok（108.7 tok/s） | 1.38× |
| W8A8 预量化 checkpoint | 13.00 ms/tok（76.9 tok/s） | 9.11 ms/tok（109.7 tok/s） | 1.43× |

W8A8 每 decode step 的 CPU 侧指标（eager，`torch.profiler` 3 步均值）：

| 指标 | 优化前（15.1 基线） | 仅 CUDA Graph 后 | 本轮优化后 | 降幅 |
|---|---:|---:|---:|---:|
| `cudaLaunchKernel` / step | 833 | 833 | 692 | −17% |
| `aten::empty` / step | 860 | 860 | 636 | −26% |
| `aten::copy_` / step | 132 | 132 | 19 | −86% |
| eager decode（ms/tok） | 15.02 | 15.02 | 12.73 | −15% |
| CUDA Graph decode（ms/tok） | — | 9.88 | 9.20 | −7% |

- 图与 eager 输出 token 完全一致，真实模型 logits 最大差 0.0000（逐位一致）；
  W8A8 现场量化与预量化 token 完全一致；调度器路径（单请求 W8A8 graph）decode 9.22 ms/tok（108.5 tok/s）；
- 测试：`tests/test_cuda_graph.py` 3 项（tiny fp32 / tiny W8A8 / 真实 Qwen3.5-4B bf16，
  含 CPU 退化、并发调度 B=2/3 捕获与 KV 池守恒校验），`test_quantization.py` 新增
  `test_w8a8_gdn_merged_projection_matches_unfused`（合并 GEMM 与分开 GEMM 结果一致、buffer 视图有效），
  全量 46 项通过。

### 15.5 M8.2：GEMM 融合 epilogue 与 norm 融合算子

tinyops：

- **`linear_w8a8` 融合反量化 + bias epilogue**（`csrc/ops/linear_w8a8.cu`）：CUTLASS 2.x `DefaultGemm`（int8 Tensor Core、
  int32 精确累加）通过 `EpilogueWithVisitorFromExistingEpilogue` 接入自定义 `W8A8EpilogueVisitor`，在 GEMM epilogue
  内直接完成 `fp32(acc) * (x_scale[m] * w_scale[n]) + bias[n]` 并单次舍入、4 元素向量写回；去掉 int32 中间张量分配与
  独立 `DequantBiasKernel`（每层 GEMM 2 kernel + 2 分配 → 1 kernel + 1 分配，省掉 `M×N×4` 字节 int32 写回与重读）。
  保留 `Small = 64x128x64` / `Large = 128x128x64` tile 选择与非对齐回退 kernel；`K == 0` 直接输出 bias / 0。
- **decode 小 M dp4a GEMV**：`M <= 4`（`kGemvMaxM`）走 `LinearW8A8GemvKernel`（每 warp 2 个输出通道，16B 向量读
  `w_q` / `x_q`，`__dp4a` 累加，warp shuffle 归约后 lane 0 反量化 + bias）；实测 `M = 8` 时 GEMV 47.8 µs 慢于 CUTLASS
  33.9 µs，故阈值取 4。
- **新增 3 个 norm 融合算子**（`csrc/ops/norm_quant.cu`）：
  - `add_gemma_rmsnorm(x, residual, weight, eps) -> (residual_out, normed)`
  - `gemma_rmsnorm_quant(x, weight, eps) -> (q, scale)`
  - `add_gemma_rmsnorm_quant(x, residual, weight, eps) -> (residual_out, q, scale)`
  - 单 block 一行，pass 1 累加平方和（三合一版同时写舍入后的 `residual_out`），`inv_rms` 后在输入 dtype 舍入值上
    求 `max_abs`、`scale = max_abs / 127`，再量化写 int8；`H * sizeof(dtype) <= 47 KiB` 时用动态 shared memory
    缓存行数据，超出时重算。输出与 `quantize_per_token(gemma_rmsnorm(...))` 逐位一致（含全零行 `scale = 0`、`q = 0`）。
- tinyops benchmark（N=K=4096，RTX 3080 Ti）：`linear_w8a8` prefill bf16 M=4096 0.704 → 0.529 ms（195 → 260 TOPS，
  int8 屋顶 93.5%），M=128 0.0444 → 0.0371 ms；decode M=1 0.0355 → 0.0247 ms（474 → 682 GB/s，torch 基线 9.1×），
  M=4..64 0.031–0.035 ms；bf16 hidden=4096 rows=4096 三合一 norm 0.303 → 0.151 ms（2.0×，780 GB/s）。

tinyinfer 接入：

- `GemmaRMSNorm` 新增 `forward_add` / `forward_quant` / `forward_add_quant`，分别调用上述 3 个融合算子
  （`forward` 保留给 q_norm / k_norm）；
- `Qwen3_5DecoderLayer.forward(hidden_states, positions, cos_sin, forward_batch, residual=None) -> (mlp_out, residual)`：
  按 `attn_quantized` / `mlp_quantized` 选择 `forward_add_quant`（W8A8）或 `forward_add`（bf16），返回未相加的
  `(mlp_out, residual)`；W8A8 时把 `x_q / x_scale` 直接传给 attention / GDN 的 `forward_quantized`，不再重复量化；
- `Qwen3_5ForCausalLM.forward`：逐层传递 `residual`，非末 PP stage 折叠 `residual + hidden_states`；末 stage
  在 `lm_head` 量化时用 `norm.forward_add_quant` 直接产出 `(q, scale)` 交给 `ParallelLMHead.forward_quantized`，
  否则用 `forward_add` 输出 normed；`ModelRunner` 识别 model 返回的 `(q, scale)` 走 `_lm_head_quantized`；
- W8A8 decode 每步 norm 相关算子由 81 `gemma_rmsnorm` + 64 add + 97 `quantize_per_token` 降为
  64 `add_gemma_rmsnorm_quant` + 1 `gemma_rmsnorm_quant` + 32 `quantize_per_token`（剩余 32 次为 attention `o_proj`
  与 GDN `out_proj` 的输入量化，输入来自 sigmoid gate / gated norm，本期未融合）。

实测（Qwen3.5-4B，真实文本 "The capital of France is"，贪心 24 token，RTX 3080 Ti）：

| 配置 | 15.4 | M8.2 | 加速 |
|---|---:|---:|---:|
| bf16 eager | 14.35 ms/tok（69.7 tok/s） | 14.51 ms/tok（68.9 tok/s） | — |
| bf16 CUDA Graph | 12.27 ms/tok（81.5 tok/s） | 12.25 ms/tok（81.6 tok/s） | — |
| W8A8 现场量化 eager | 12.73 ms/tok（78.6 tok/s） | 11.37 ms/tok（87.9 tok/s） | 1.12× |
| W8A8 现场量化 CUDA Graph | 9.20 ms/tok（108.7 tok/s） | 7.72 ms/tok（129.6 tok/s） | 1.19× |

W8A8 每 decode step CPU 侧指标（eager，`torch.profiler`）：

| 指标 | 15.4 | M8.2 | 降幅 |
|---|---:|---:|---:|
| `cudaLaunchKernel` / step | 692 | 433 | −37% |
| `aten::empty` / step | 636 | 508 | −20% |
| `aten::copy_` / step | 19 | 20 | — |
| eager decode（ms/tok） | 12.73 | 11.37 | −11% |

- 验证：tinyops `tests/test_linear_w8a8.py`（56）+ `tests/test_norm_quant.py`（156）= 212 passed；
  tinyinfer `python -m pytest tests -q` → 46 passed（含真实 checkpoint W8A8 一致性 8 项）；
  W8A8 CUDA Graph 与 eager 生成文本一致（" Paris.\nThe capital of France is Paris.…"）。
- tinyops 文档/benchmark 更新：`docs/linear_w8a8/README.md`、`docs/add_gemma_rmsnorm/README.md`、
  `docs/gemma_rmsnorm_quant/README.md`、`benchmark/linear_w8a8/*`、`benchmark/add_gemma_rmsnorm/*`。

### 15.6 M8.3：paged KV 写入融合（8 层 full-attention 合并为单 kernel）

tinyops：

- **新增 `paged_kv_write(k_cache, v_cache, ks, vs, block_ids, offsets, layer_ids=None)`**（`csrc/ops/paged_kv_write.cu`）：
  把多层 K/V 的 scatter 写入合并为一次 kernel 启动（K 与 V 同一 kernel）；16B 向量化（每线程同时拷贝 K/V 各一个
  `uint4`，`head_dim` 不对齐时退化为逐元素路径），层指针/索引按值放进参数结构体（单次最多 32 层，超出分块），
  无额外分配与 H2D 拷贝，支持非默认 stream 与 CUDA Graph。替代旧路径每层两次高级索引赋值
  （`k_cache[block_ids, :, offsets, :] = k` / `v_cache[...] = v`，8 层共 16 次 `aten::index_put_`）。
- **`attention_decode` 新增可选 `k_new` / `v_new`（`(B, Hk, D)`）**：给定时 cache 只保存 token `[0, seq_len - 1)`，
  最后一个 token 直接由 `k_new` / `v_new` 提供（kernel 内 `j == seq_len - 1` 跳过 block 查表）。这样 decode
  注意力不再要求“先把当前 token 写入 cache 再 attend”，KV 写入得以延迟到步末统一 flush；不传时行为与之前完全一致。
- benchmark（8 层、Hk=2、D=128、block_size=16，RTX 3080 Ti）：bf16 T=1 0.0105 ms vs 逐层 torch scatter 0.464 ms
  （44×），T=1024 0.0273 ms vs 0.349 ms（12.8×）；逐层调用融合算子 8 次为 0.063 ms（启动开销主导），
  证明收益来自“单次启动”。

tinyinfer：

- `ForwardBatch` 新增 `pending_kv`；`Qwen3_5ForCausalLM.forward` 开始时置为空列表，layer 循环结束后（PP 非末
  stage 在返回前同样执行）调用 `KVCachePool.flush_pending()` 用一次 `paged_kv_write` 写完全部 full-attention 层；
- `PagedAttentionBackend.forward` 在 `pending_kv` 非空时把 `(layer_id, k, v)` 追加到列表（不再逐层写 cache），
  并把 decode 行的 `k[:num_decode] / v[:num_decode]` 作为 `k_new / v_new` 传给 `attention_decode`；
  若直接调用方未经过 model forward（`pending_kv is None`）仍走立即写入路径；
- `KVCachePool.write` 改为调用单层 `paged_kv_write`（K/V 合并 1 kernel），保留给直接调用方；
- 每 decode step：`aten::index_put_` 16 → 0，`tinyops::paged_kv_write` 1 次，`cudaLaunchKernel` 433 → 418（−15）。

实测（Qwen3.5-4B，真实文本 "The capital of France is"，贪心 24 token，RTX 3080 Ti）：

| 配置 | M8.2 | M8.3 |
|---|---:|---:|
| bf16 eager | 14.51 ms/tok（68.9 tok/s） | 14.35 ms/tok（69.7 tok/s） |
| bf16 CUDA Graph | 12.25 ms/tok（81.6 tok/s） | 12.24 ms/tok（81.7 tok/s） |
| W8A8 现场量化 eager | 11.37 ms/tok（87.9 tok/s） | 10.91 ms/tok（91.7 tok/s） |
| W8A8 现场量化 CUDA Graph | 7.72 ms/tok（129.6 tok/s） | 7.72 ms/tok（129.6 tok/s） |

- eager 提速 ~0.46 ms/tok（与 benchmark 中 16 次 `index_put_` 的 ~0.35–0.46 ms CPU 开销吻合）；CUDA Graph 下
  启动开销本已被摊销，回放耗时持平（图内节点少 15 个）。
- 验证：tinyops `tests/test_paged_kv_write.py`（75）+ `tests/test_attention_decode.py`（160，新增 `k_new/v_new`
  49 项）= 235 passed；tinyinfer `python -m pytest tests -q` → 46 passed（含真实 checkpoint 前向/量化一致性、
  CUDA Graph eager-vs-graph 一致性、调度器混合 batch）；W8A8 graph/eager 生成文本一致。
- tinyops 文档/benchmark 更新：`docs/paged_kv_write/README.md`、`docs/attention_decode/README.md`、
  `benchmark/paged_kv_write/*`、`README.md` 算子表。

### 15.7 M8.4：降低 eager decode 的 `aten::empty` 分配与 kernel 启动

目标：继续压缩 W8A8 eager decode 每步的 CPU 侧开销（上一轮 `cudaLaunchKernel` 418、`aten::empty` 508、
`aten::empty_like` 176）。

tinyops：

- **残差原地更新**：`add_gemma_rmsnorm` / `add_gemma_rmsnorm_quant` 新增 `bool inplace=False`，为 true 时
  `residual_out` 直接写回 `residual` 并返回同一张量（kernel 内逐元素先读后写，安全）；每步省 64 次残差分配。
- **`rmsnorm_silu_mul_quant(x, gate, weight, eps) -> (q, scale)`**（`norm_quant.cu`）：GatedRMSNorm + per-token
  量化融合。非 3-D 输入按行归一化+按行量化；**3-D `(T, G, D)` 输入**（GDN：`(T, num_v_heads, head_v_dim)`）
  按头归一化、按 token 跨全部头共用 scale——每 block 一个 token，8 warp 按头并行，warp 归约 `inv_rms` 入 smem，
  block 归约 `max_abs`，smem 缓存舍入后的 `y` 避免重算。替代 `rmsnorm_silu_mul` + `quantize_per_token`（24 层）。
- **`sigmoid_gate_mul_quant(x, gate) -> (q, scale)`**（`quantize.cu`）：Sigmoid 输出门控 + per-token 量化融合，
  替代 attention `o_proj` 前的 `sigmoid_gate_mul` + `quantize_per_token`（8 层）。
- **`attention_decode`**：3 个 partial 张量（`partial_o/m/l`）合并为单个 `(num_splits, B, Hq, D+2)` 张量，
  每步省 16 次分配。
- **`linear_w8a8` 新增可选 `out`**：传入预分配连续输出张量时原地写入并返回，不再分配输出（`out_dtype=None`
  时取 `out.dtype`）。

tinyinfer：

- `GemmaRMSNorm.forward_add` / `forward_add_quant` 新增 `inplace` 参数；decoder layer 与 final norm 全部用
  `inplace=True`：残差流复用 embedding 输出缓冲区，32 层循环中 64 次残差相加零分配。
- `Qwen3_5Attention`：`o_proj` 量化时走 `sigmoid_gate_mul_quant` + `RowParallelLinear.forward_quantized`；
  `Qwen3_5GatedDeltaNet`：`out_proj` 量化时走 `RMSNormGated.forward_quant`（3-D 分组）+ `forward_quantized`；
  每步 `quantize_per_token` 调用 32 → 0。
- **decode 静态输出缓冲区复用**：`LinearBase.enable_out_reuse()` 按 `(shape, dtype, device)` 缓存输出张量，
  `_apply_linear`（量化分支）/ `_apply_linear_quantized` 传入 `linear_w8a8(..., out=buf)`；`Qwen3_5ForCausalLM.__init__`
  只对 `self.layers` 内的线性层开启（`lm_head` 输出返回给调用方，不复用）；GDN 合并 GEMM（`in_proj_qkvz + in_proj_ba`）
  同样复用 `_merged_out_cache`。每步省 129 次输出分配，且 CUDA Graph 捕获前预热已建好缓冲、图内指针固定。

实测（Qwen3.5-4B，真实文本 "The capital of France is"，贪心 24 token，RTX 3080 Ti）：

| 指标（W8A8 eager decode step） | M8.3 | M8.4 |
|---|---:|---:|
| `cudaLaunchKernel` | 418 | **386** |
| `aten::empty` | 508 | **364** |
| `aten::empty_like` | 176 | **80** |
| 总分配（empty + empty_like） | 684 | **444**（−35%） |
| `aten::copy_` / `aten::clone` | 20 / 16 | 20 / 16 |

| 配置 | M8.3 | M8.4 |
|---|---:|---:|
| bf16 eager / Graph | 14.35 / 12.24 ms/tok | 14.38 / 12.24 ms/tok（81.7 tok/s） |
| W8A8 eager | 10.91 ms/tok（91.7 tok/s） | **10.2–11.3 ms/tok（90–98 tok/s，3×64 步实测）** |
| W8A8 CUDA Graph | 7.72 ms/tok（129.6 tok/s） | **7.6–7.8 ms/tok（128–132 tok/s）** |

- eager 为 CPU 侧瓶颈（Windows 调度噪声 ±1 ms），收益主要体现在确定性指标：每步少 32 次 kernel 启动、
  少 240 次张量分配（其中 129 次线性层输出、64 次残差、48 次量化输出/scale 合并、16 次 partial 合并等）。
- 验证：tinyops `test_norm_quant.py` 293、`test_sigmoid_gate_mul.py`（新增 `sigmoid_gate_mul_quant` 38 项）、
  `test_linear_w8a8.py` 82（新增 `out=` 26 项）、`test_attention_decode.py` 160、`test_paged_kv_write.py` 75
  全部通过；tinyinfer `python -m pytest tests -q` → 46 passed（含真实 checkpoint 前向、W8A8 一致性、
  CUDA Graph、调度器混合 batch）；W8A8 graph/eager 生成文本一致。
- tinyops 文档更新：`README.md`、`docs/linear_w8a8/README.md`、`docs/add_gemma_rmsnorm/README.md`、
  `docs/gemma_rmsnorm_quant/README.md`、新增 `docs/rmsnorm_silu_mul_quant/README.md`、
  `docs/sigmoid_gate_mul_quant/README.md`。

## 16. PaddleOCR-VL OCR 支持（M9）

本地 checkpoint：ModelScope `PaddlePaddle/PaddleOCR-VL`（0.9B）下载到 `D:\models\PaddleOCR-VL`
（`model.safetensors` 1.92 GB，620 个张量）。参考实现为 checkpoint 自带 `modeling_paddleocr_vl.py`
（HF `PaddleOCRVLForConditionalGeneration`，transformers 5.17 + `trust_remote_code`，需 `einops`）。
模型与管线为元素级识别（OCR / 表格 / 公式 / 图表），不是整页版面流水线。

### 16.1 架构与 tinyops 映射

| 模块 | 计算 | 算子 |
|---|---|---|
| 视觉塔嵌入 | checkpoint 已 patchify 的 `(N, 3, 14, 14)` patch；Conv2d(3→1152, k=14, s=14) 等价为 588→1152 线性 + bias；学习 27×27 位置网格按 `image_grid_thw` 双线性插值到各图 `(h, w)`（`F.interpolate`，按 grid 缓存） | `linear`（`LinearBase`）、`F.interpolate` |
| 视觉层 ×27 | hidden 1152，16 heads × 72，pre-LayerNorm（eps 1e-6，带 bias），q/k/v/out 带 bias；2-D 轴向 RoPE（`head_dim/2=36`，theta 10000，`rotate_half`，cos 布局 `[h18, w18]×2`）；非因果 varlen attention（每图一段 `cu_seqlens`）；MLP `gelu_tanh`（带 bias） | `layernorm`、`linear`、`apply_rope`、`attention_prefill(is_causal=False, cu_seqlens_q)`、`gelu_tanh` |
| 投影（`mlp_AR`） | `LayerNorm(1152, eps=1e-5)` → 2×2 空间合并（`(t h p1 w p2) d -> (t h w) (p1 p2 d)`，4608）→ Linear + 精确 `gelu` + Linear → 1024 | `layernorm`、`linear`、`gelu` |
| 文本解码器（ERNIE-4.5-0.3B）×18 | hidden 1024，16 query / 2 KV heads × 128，pre-RMSNorm（eps 1e-5），SwiGLU（`silu(gate)*up`，gate|up 合并投影），无 bias；3-D M-RoPE（theta 500000，`mrope_section=(16,24,24)`，Qwen2-VL 通道分块布局：通道 0–15 用 t、16–39 用 h、40–63 用 w，cos = `cat(emb, emb)`） | `rmsnorm`、`linear` / `MergedColumnParallelLinear`、`gated_activation("silu")`、`apply_rope`、`attention_prefill` |
| 输出 | `lm_head` 1024→103424（无 bias，不共享 embedding） | `linear`（`LinearBase`，支持 `--quantization w8a8`） |

要点：

- 全部线性层（含视觉塔 27×6、投影 2、文本 18×4 + lm_head，共 247 个）为 `LinearBase`，`quantization="w8a8"` 现场量化可用；
- 视觉塔 2-D RoPE 与文本 M-RoPE 都由 tinyinfer 计算 cos/sin 后交给 `tinyops.apply_rope`（在 fp32 中旋转后回写 dtype），
  与 HF（bf16 下旋转）相比 logits 余弦 0.9997；
- M-RoPE 与 tinyops `mrope_cos_sin`（Qwen3-VL/Qwen3.5 的交错布局）不同，PaddleOCR-VL 的 ERNIE 使用 Qwen2-VL 分块布局，
  因此在 `PaddleOCRVLModel.mrope_cos_sin` 中按通道分块实现；
- 视觉塔的 `packing_position_embedding` 与 `head.*`（多图池化头，前向不使用）在加载时校验后跳过，其余权重严格全量加载；
- 视觉位置编码的插值在 fp32 计算后转回权重 dtype（HF 直接 bf16 插值），差异在位置嵌入层面可忽略。

### 16.2 解码流程（`tinyinfer/ocr/paddleocr_vl.py`）

1. 预处理：`AutoProcessor.from_pretrained(model_path, trust_remote_code=True)`（checkpoint 自带 `PaddleOCRImageProcessor`），
   `apply_chat_template` 构造 `<|begin_of_sentence|>User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>{prompt}\nAssistant: `，
   并将占位符展开为 `(h/2)*(w/2)` 个 image token（id 100295）；`smart_resize` 后 patchify 成 `(N, 3, 14, 14)`；
2. 3-D 位置 id（`build_mrope_position_ids`）：文本 token 按 1-D 递增；图像 token 取合并后的网格 `(t=0, h, w)` 索引接在
   前置文本之后；图像后的文本从 `max + 1` 续接；`rope_delta = max_pos + 1 - prompt_len`；
3. Prefill：视觉塔 + 投影 → `masked_scatter` 替换 image token 的 embedding → 18 层 causal ragged `attention_prefill`
   （`cu_seqlens_q=[0, T]`），每层保存 `(k, v)`（`(S, kv_heads, head_dim)`），仅对最后一个 token 过 `lm_head`；
4. 贪心解码：每步 `embedding` → 1-D 位置 `prompt_len + rope_delta + step` → 每层 `attention_prefill(is_causal=False, cu_seqlens_q=[0,1], cu_seqlens_k=[0,S])`
   与拼接后的 KV cache → argmax，遇 `eos_token_id` 或 `max_new_tokens` 停止；
5. 任务提示：`ocr` / `table` / `formula` / `chart`（对应 `OCR:` / `Table Recognition:` / `Formula Recognition:` / `Chart Recognition:`），
   也可直接传 `prompt` 自定义。

### 16.3 服务端（`tinyinfer/server/ocr_http.py` + `examples/run_ocr_server.py`）

- `GET /health`、`GET /v1/models`、`POST /v1/ocr`（multipart：`file`、`model`、`task`、`prompt`、`max_new_tokens`、`response_format`）；
- `response_format`：`json`（`{"text", "task", "prompt"}`）、`text`；图片 50 MB 上限；无效图片 / 未知 task / 未知 response_format 返回 400；
- 推理加互斥锁；`examples/run_ocr_server.py` 参数：`--model-path`、`--host`、`--port`（默认 8782）、`--device`、`--dtype`、`--quantization`、`--served-model-name`。

### 16.4 验证结果（真实 PaddleOCR-VL，3080 Ti 12GB，bf16）

- 合成 tiny 模型（fp32，视觉 2 层 / 文本 2 层）：权重严格加载（缺 / 多均报错）、prefill + 单 token 增量与全序列 logits 误差 < 2e-4、
  M-RoPE 位置 id 与 cos/sin 布局、视觉位置插值、W8A8 现场量化（24 层线性层）余弦 > 0.95；
- 真实模型对照 HF 参考实现（同一 640×200 文本图 + `OCR:` 提示）：last-position logits 余弦 0.9997、top-5 一致、
  贪心 20/20 token 完全一致；`test_ocr.py` 内断言余弦 > 0.99 且 12/12 token 一致；
- 真实识别（PIL 渲染英文图片）：输出与输入文本一致（含 `The quick brown fox...`、`Invoice No. 2025-0042`、`Total: $128.50`），
  贪心两次结果相同，`max_new_tokens` 生效；W8A8 文本与 bf16 一致（1280×900 大图上 W8A8 个别词更准确，如 `adipiscing`）；
- 性能（3 次取最优，含视觉塔 prefill + 贪心解码）：
  - bf16：640×200（34 token）0.28 s；1024×768（475 token）3.68 s；1280×900（662 token）5.49 s；权重 1.69 GiB，加载 5.4 s，峰值显存 1.87 GiB；
  - W8A8：0.35 s / 3.96 s / 6.42 s；权重 0.95 GiB，加载 2.6 s，峰值显存 1.70 GiB（0.9B 模型解码为访存瓶颈，逐层量化开销使其略慢于 bf16）；
- 服务端：`TestClient` 端到端（stub 校验参数与错误路径 + 真实权重识别 `Hello OCR 2025`）；
- 测试：`tests/test_ocr.py` 13 项（配置解析 / M-RoPE 位置 id 与布局 / 严格权重加载与几何校验 / 增量解码等价 / 视觉位置插值 /
  W8A8 / 图像输入转换 / HTTP 端到端 + 真实识别、HF 对照、W8A8 与真实服务），tinyinfer 全量 59 项通过。

## 17. Paraformer 中文语音识别支持（M10）

本地 checkpoint：ModelScope `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`
下载到 `D:\models\paraformer-large`（`model.pt` 881 MB，224.4M 参数，`config.yaml` / `am.mvn` / `tokens.json` /
`example/asr_example.wav`）。转换后的 tinyinfer 格式在 `D:\models\paraformer-large-tinyinfer`
（`model.safetensors` 956 个张量 + `config.json` + `tokens.json`）。参考实现为 FunASR 源码
（`funasr.models.paraformer.model.Paraformer` + `WavFrontend`，对照时仅需 stub 掉未使用的 `librosa`）。

### 17.1 前端（`tinyinfer/audio/fbank.py`）

- 波形 `* 32768`（FunASR `WavFrontend` 的 `upsacle_samples=True`，key 拼写按 FunASR 原样兼容）；
- kaldi fbank：25 ms / 10 ms、`snip_edges`、去直流、预加重 0.97、Hamming、power spectrum
  （`round_to_power_of_two` 到 512）、80 mel（low 20 Hz / high Nyquist，kaldi 三角滤波）、自然对数、
  log 下限 `FLT_EPSILON`；纯 torch 实现（不依赖 torchaudio / kaldi），`dither` 默认 0 保证确定性；
- LFR：`lfr_m=7, lfr_n=6`，左侧复制 `(lfr_m-1)//2=3` 帧首帧，尾部 padding 公式与 FunASR `apply_lfr` 逐行一致；
- CMVN：`(x + means) * vars`，`am.mvn` 解析规则与 FunASR `load_cmvn` 一致，转换时写入
  `frontend.cmvn`（2×560）随 safetensors 分发；
- 对齐结果：example wav 上 fbank 与 `kaldi_native_fbank` 最大误差 1.75e-4（均值 4.7e-6），
  LFR + CMVN 全链路最大误差 2.7e-5；`test_paraformer.py` 断言 < 1e-3。

### 17.2 模型（`tinyinfer/models/paraformer.py`）

| 模块 | 计算 | 算子 |
|---|---|---|
| Encoder 输入 | `x * sqrt(512)` + 正弦位置编码（位置从 1 开始，`log(10000)/(depth/2-1)`） | torch 逐元素 |
| `encoders0.0`（560→512） | 首个 SANM 层：LayerNorm(560) → MHSA（4 头×128，非因果）+ FSMN（对 v 的深度可分离 conv1d k=11 + 残差）→ 无残差直通 → LayerNorm(512) → FFN（512→2048 ReLU→512） | `layernorm`、`linear`、`attention_prefill(is_causal=False)`、unfold 深度卷积、`torch.relu` |
| `encoders.0..48`（49 层） | 同上，输入 512、带注意力残差 | 同上 |
| `after_norm` | LayerNorm(512) | `layernorm` |
| `predictor`（CifPredictorV2） | `relu(conv1d(512→512, k=3, pad=1))` → `cif_output`（512→1）→ sigmoid → relu(α)；尾部追加 0.45 帧；`cif_v1`：float64 前缀和取整触发峰值，峰值区间加权和得 acoustic embeddings，`token_num = floor(Σα)` | unfold + `linear`、`linear`、向量化 torch（`cumsum`/`roll`/索引） |
| `decoder.decoders.0..15` | NAR：LayerNorm → FFN（512→2048 ReLU→LayerNorm(2048)→512，无残差）；LayerNorm → FSMN（无 QKV 自注意力）；LayerNorm → cross-attention（q 来自解码器、k/v 来自 encoder memory） | `layernorm`、`linear`、unfold 深度卷积、`attention_prefill(is_causal=False, cu_seqlens_q/k)` |
| `decoder.decoders3.0` | 仅 FFN 的收尾层 | `layernorm`、`linear` |
| `after_norm` + `output_layer` | LayerNorm(512) → Linear(512→8404, bias) | `layernorm`、`linear` |

要点：

- 所有张量名与 FunASR checkpoint 完全一致（`encoder.* / predictor.* / decoder.*`），`load_weights` 为严格全量加载，
  只跳过 `frontend.cmvn`；训练期 `decoder.embed.0.weight` 在转换脚本中丢弃（推理路径不使用）；
- 线性层全部是 `LinearBase`（w8a8 现场量化共 284 个），FSMN / CIF 卷积保持浮点；
- decoder 输出过滤 `blank=0 / sos=1 / eos=2` 后作为 token 序列；
- 单次前向无自回归循环、无 KV cache；`forward(feats)` 返回 `{"tokens", "token_num", "logits"(可选),
  "acoustic_embeds", "peak_fires", "alphas"}`。

### 17.3 转换脚本、管线与服务端

- `tools/convert_paraformer_checkpoint.py`：读取 FunASR 目录（`model.pt` / `config.yaml` / `am.mvn` / `tokens.json`），
  校验 `SANMEncoder` / `ParaformerSANMDecoder` / `CifPredictorV2` / `WavFrontend`，写出 `model.safetensors`
  （含 `frontend.cmvn`）、`config.json`、`tokens.json`；
- `tinyinfer/audio/paraformer_transcriber.py`：`ParaformerTranscriber.transcribe(audio, sample_rate)` /
  `transcribe_bytes(wav)`；非 16 kHz 自动重采样（复用 Whisper 的 Hann-sinc 重采样）；
  `split_on_silence` 将 > 20 s 的音频在窗口后 30% 的低能量帧处切分（无静音则硬切），逐段识别后 token 拼接；
- `tinyinfer/server/asr_http.py` + `examples/run_paraformer_server.py`：`/health`、`/v1/models`、
  `POST /v1/audio/transcriptions`（`json` / `text` / `verbose_json`，模型挂在 `app.state` 避免闭包滞留显存），
  默认端口 8783。

### 17.4 验证结果（真实 checkpoint）

- 前端：fbank 与 `kaldi_native_fbank` 最大误差 1.75e-4，LFR/CMVN 全链路 2.7e-5；
- 与 FunASR 参考实现（同一 example wav，CPU fp32）：encoder 最大误差 4.7e-7、CIF alphas 1.5e-9、
  acoustic embeddings 1.8e-7、decoder log_softmax 最大误差 1.5e-4（余弦 1.0000），token 序列 19/19 完全一致，
  文本为 "欢迎大家来体验达摩院推出的语音识别模型"（CIF 长度 20，其中 1 个为特殊 token 被过滤）；
- 合成 tiny 模型（hidden 64 / 2 层 encoder / 2 层 decoder / 4 mel / LFR 2×2）：权重严格加载、
  `_cif_v1` 手算对照（1.4 / 3.0）、CIF 尾部 0.45 帧、conv1d / FSMN 与 `F.conv1d` 对照、正弦位置编码、
  W8A8 22 个线性层余弦 > 0.9、转写器（16k / 8k 重采样 / WAV bytes）与 `/v1/audio/transcriptions` 全路径；
- 性能（3080 Ti 12GB，3 次取最优，含前端）：
  - bf16：权重 0.40 GiB、加载 0.49 s；5.55 s 音频 56.9 ms（97× 实时）；28.5 s 拼接音频（切 2 段）94.8 ms（301× 实时）；
  - W8A8：权重 0.20 GiB、加载 0.41 s；5.55 s 音频 52.5 ms（106× 实时）；28.5 s 音频 146.4 ms（195× 实时）；
- 测试：`tests/test_paraformer.py` 22 项（前端 5 / 转换 2 / 模型 6 / 转写器与服务 3 / 真实 checkpoint 4 /
  与 FunASR 对照 1 等），W8A8 输出文本与 bf16 一致；tinyinfer 全量 81 项通过。

## 18. TTS 语音合成支持（M11）

目标：在 tinyinfer 内实现两种技术路线的零样本声音克隆 TTS（参考音频 + 参考文本），复用现有
`LinearBase` / W8A8 现场量化与 FastAPI 服务约定：

- **F5-TTS**（`F5TTS_v1_Base`）：非自回归 flow matching DiT + ConvNeXt-V2 文本编码器 + Vocos mel 声码器，
  32 步 Euler / CFG 采样；中文前端为 jieba 分词 + pypinyin TONE3（tone sandhi）；
- **CosyVoice2-0.5B**：自回归 Qwen2.5-0.5B 语音 token LM（RAS 核采样）+ 语音 tokenizer v2 + CAM++ 说话人编码 +
  causal conformer flow matching（10 步 CFG Euler）+ HiFTNet 声码器，中英混合文本按句切分。

本地 checkpoint：F5-TTS 来自 HF `SWivid/F5-TTS`（`F5TTS_v1_Base/model_1250000.safetensors` 1.3 GB、
`vocab.txt` 2545 行）与 `charactr/vocos-mel-24khz`（`config.yaml` + `pytorch_model.bin`），转换后位于
`D:\models\F5-TTS-tinyinfer`；CosyVoice2 来自 ModelScope `iic/CosyVoice2-0.5B`（`llm.pt` / `flow.pt` / `hift.pt` /
`speech_tokenizer_v2.onnx` / `campplus.onnx` / `CosyVoice-BlankEN/`），转换后位于 `D:\models\CosyVoice2-tinyinfer`。
参考实现为 `_ref` 下的官方 F5-TTS / CosyVoice 源码、`matcha` / `s3tokenizer` 源码与 transformers 的
`Qwen2ForCausalLM`（仅开发期对照，非 tinyinfer 依赖；F5 中文前端额外需要 `pypinyin==0.54.0`）。

### 18.1 F5-TTS（`tinyinfer/models/f5_tts.py` + `vocos.py`）

| 模块 | 计算 | 算子 |
|---|---|---|
| `TextEmbedding` | 字符/拼音 embedding + 正弦位置编码 + `conv_layers` 个 ConvNeXt-V2 block（depthwise conv k7 + LN + GRN），padding 位置清零 | `LinearBase`、深度卷积、`layernorm` |
| `InputEmbedding` | `cat(x_t, cond, text)` → Linear(mel*2+text_dim → dim) + `ConvPositionEmbedding`（k31 深度卷积×2 + Mish） | `LinearBase`、深度卷积 |
| `DiT` 22 层 | AdaLN-zero 6 路调制（attn / ff）+ RoPE（x-transformers 布局：`inv_freq` fp32、成对复制 + rotate_half）+ GELU(tanh) FFN | `layernorm`、`linear`、`attention` |
| `DiT` 输出 | 末层 AdaLN + Linear(dim → mel_dim) 预测速度场 | `layernorm`、`linear` |
| 采样 | EPSS 剪枝时间表（`get_epss_timesteps`）、sway coef −1、32 步 Euler、CFG 2.0（batch 2 打包，`drop_text` 用 token 0 的 embedding + 位置编码 + 文本卷积块而非全零） | torch |
| `VocosModel` | ConvNeXt backbone（embed Conv1d k7 + 8 blocks + final LN）+ ISTFTHead（Linear(dim → n_fft+2) → mag clamp ≤ 1e2 / phase → `torch.istft` center=True） | `LinearBase`、conv、istft |
| Vocos 前端 | `torch.stft(1024, hop 256, center=True reflect).abs() @ fb(513,100)` → clamp 1e-5 → log | torch |

要点：

- 张量名与官方 checkpoint 完全一致（转换时去掉 `ema_model.`，只保留 `transformer.*` 浮点张量）；Vocos 权重、
  mel 滤波器组（`feature_extractor.mel_spec.mel_scale.fb`）、STFT/iSTFT 窗作为 buffer 随 `vocos/model.safetensors`
  分发（`VocosModel` 做别名映射）；`load_weights` 均为严格全量加载；
- 线性层全部是 `LinearBase`（W8A8 现场量化 167 个）；
- 管线（`tinyinfer/audio/f5tts_synthesizer.py`）：参考音频 RMS < 0.1 时归一化到 0.1 并记录原 RMS、重采样 24 kHz、
  参考文本补齐句末标点；生成帧数 `duration = ref_frames + int(ref_frames / ref_text_bytes * gen_bytes / local_speed)`
  （< 10 字节的短句语速 × 0.3）；文本按 UTF-8 字节数 `max_chars = int(ref_bytes / ref_duration * (30 - ref_duration) * speed)`
  切句，段间 0.15 s 交叉淡入淡出，输出后恢复原 RMS；
- `tools/convert_f5tts_checkpoint.py` 输出 `model.safetensors`、`vocos/model.safetensors`、`vocab.txt`、`config.json`。

### 18.2 CosyVoice2（`qwen2.py` / `s3tokenizer.py` / `campplus.py` / `cosyvoice2_flow.py` / `hift.py`）

| 模块 | 计算 | 算子 |
|---|---|---|
| `SpeechTokenizerV2` | whisper log-mel（128 mel / 16 kHz / n_fft 400 / hop 160，补零到 30 s）→ conv1/conv2（128→1280, k3 s2）+ 6 层 ResidualAttentionBlock（FSMN 深度卷积 k31 + 部分 RoPE 64 维 + 20 头 MHA + FFN）+ FSQ（8 维 tanh 量化 3^8=6561） | `LinearBase`、conv、FSMN 卷积、`attention_prefill` |
| `CAMPPlus` | kaldi fbank（80 mel、povey 窗、×32768、去均值）→ FCM（2D conv 残差×4）→ xvector TDNN（3 段 CAM dense block：12/24/16 层 + transit 投影）→ mean+std 统计 → 192 维说话人向量 | conv、BN、`LinearBase` |
| `CosyVoice2LM` | Qwen2.5-0.5B（24 层、hidden 896、14/2 头 GQA、head_dim 64、RoPE θ=1e6）+ `[sos, prompt_text, text, task_id, prompt_speech]` 输入 + `llm_decoder`（896→6564）；RAS 核采样（top_p 0.8 / top_k 25，重复回退全词表；前 `min_len = 2×gen_text_len` 步屏蔽 eos） | `RMSNorm`、`LinearBase`、因果 attention + 增量 KV cache |
| `CosyVoice2Flow` encoder | token embedding（6561×512）→ Linear+LN → 相对位置编码（`x·√d`，ESPnet 正弦表）→ lookahead 卷积（k4/k3）→ 6 层 Conformer（rel-pos MHA 8 头 + SiLU FFN 2048）→ 2× 最近邻上采样 + conv k5 → 4 层 Conformer → LayerNorm → Linear(512→80) | `LinearBase`、rel-pos 注意力、conv |
| `CosyVoice2Flow` CFM | `CausalConditionalDecoder`（in 320 = x+mu+spks+cond；CausalResnetBlock1D（左 pad k−1 + LN + Mish）+ 4 层 diffusers 自注意力 block（GELU FFN 1024）；1 down + 12 mid + 1 up，通道 256）+ 余弦时间表 10 步 Euler + CFG 0.7（batch 2）+ 固定 `rand_noise`（seed 0，(1,80,15000)） | `LinearBase`、causal conv、SDPA |
| `HiFTGenerator` | `ConvRNNF0Predictor`（5 层 conv+ELU）→ 上采样 480× → `SineGen2`（9 次谐波 + 随机初相/噪声）→ `l_linear`+tanh 融合；解码 ConvTranspose ×8/×5/×3 与源 STFT 下采样支路相加 + Snake ResBlock（k=3/7/11，dilations 1/3/5）+ 幅度/相位头 + 16 点 iSTFT（hop 4） | conv、Snake、stft/istft |

要点：

- 张量名与官方 `llm.pt` / `flow.pt` / `hift.pt` 对齐：LLM 去掉 `llm.model.model.` 前缀并丢弃训练用 `lm_head`；
  HiFT 的 weight-norm 在转换时按 `g * v / ||v||` 折叠为普通 `weight`，并写入 `stft_window`；flow 追加 `rand_noise`；
- `speech_tokenizer_v2.onnx` / `campplus.onnx` 由转换脚本直接抽取 initializer（含 LayerNormalization 的通用命名权重、
  `quantizer._codebook` 改名、`num_batches_tracked` 缺失容忍）写入 safetensors；tokenizer 文件从 `CosyVoice-BlankEN/`
  复制到 `tokenizer/`，运行时按官方 `CosyVoice2Tokenizer` 追加 special token；
- 说话人向量先 `F.normalize` 再经 `spk_embed_affine_layer`（192→80）；`token_len = min(mel_frames // 2, token_count)`，
  prompt mel 取前 `2 × token_len` 帧；flow 条件 `cond = [prompt_feat, 0…]`，输出取 `mel[:, :, prompt_frames:]`；
  `speed != 1.0` 时对 mel 做线性插值 `int(T / speed)` 再声码化；
- 文本前端：中文标点清理（去空白/角标/括号、`.`→`。`、句尾逗号→`。`）后按 ≤80 token 分句（短于 20 token 的尾句合并），
  英文数字转英文单词；参考文本 `split=False` 只做规范化不切句；
- 线性层（LM）使用 `LinearBase`（W8A8 现场量化 169 个）；flow / HiFT / 说话人编码器 / tokenizer 保持浮点（HiFT 固定 fp32）；
- `tools/convert_cosyvoice2_checkpoint.py` 输出 `llm/`、`flow/`、`hift/`、`speech_tokenizer/`、`campplus/` 五个
  safetensors 子目录 + `tokenizer/` + `config.json`。

### 18.3 服务端（`tinyinfer/server/tts_http.py` + `examples/run_tts_server.py`）

- `POST /v1/audio/speech`（JSON：`input`、`voice`、`response_format` wav/pcm、`speed`、`seed`、`model`），
  `GET /v1/audio/voices`、`GET /v1/models`、`GET /health`；合成器挂在 `app.state`，`threading.Lock` 串行化 GPU 调用；
  未知音色 / 空文本 / 非法格式 / `speed <= 0` 返回 400；
- `examples/run_tts_server.py --backend f5|cosyvoice2`，支持 `--dtype`、`--quantization w8a8`、`--ref-audio/--ref-text`、
  `--steps`（F5），默认端口 8784。

### 18.4 验证结果（真实 checkpoint）

F5-TTS（与 `_ref/F5-TTS` 官方实现对照，同一随机输入 / 权重，CPU fp32）：

- DiT 前向最大误差 1.1e-5、CFG（batch 2）9.5e-6、完整 32 步采样 3.5e-4（余弦 1.0）；
- 端到端 fp32 管线 vs 官方 CFM + Vocos 波形最大误差 4.15e-3（余弦 1.0，长度一致 132352 采样点）；
- 中文合成（参考 `basic_ref_zh.wav`）经 Paraformer 识别为 "欢迎使用语音合成系统今天天气很好"。

CosyVoice2（与官方 `_ref/CosyVoice` 源码 / onnxruntime / transformers 对照）：

- SpeechTokenizerV2：mel 滤波器组与 s3tokenizer 资产误差 3.7e-9，token 919/919 与 onnxruntime 完全一致；
- CAM++：说话人向量与 onnxruntime 余弦 0.999999（最大误差 4.3e-3）；
- flow encoder：最大误差 1.4e-6（官方 `UpsampleConformerEncoder`）；decoder estimator：与官方
  `flow.decoder.estimator.fp32.onnx` 最大误差 4.5e-5（CPU fp32）；CFM 求解循环与官方 0 误差且 `rand_noise` 一致；
- HiFT：f0 最大误差 3e-4，源信号 1.3e-5，波形最大误差 2.4e-3（均值 8e-5，余弦 0.999999，同 seed 随机相位）；
- Qwen2.5-0.5B：隐藏态与 transformers `Qwen2ForCausalLM` 最大误差 1.3e-5，增量 KV cache 与整段前向 9e-6，
  同 seed 生成 320 个语音 token 与官方采样循环（HF logits + 官方 RAS 采样）完全一致；
- 端到端 bf16 合成 "你好，欢迎使用语音合成系统。今天的天气非常好。" 经 Paraformer 识别为
  "你好欢迎使用语音合成系统今天的天气非常好"；W8A8 同样识别正确。

性能（3080 Ti 12GB，bf16，3 次取最优，含前端 / 采样 / 声码器，参考音色约 7 s）：

| 后端 | 权重显存 / 加载 | 音频时长 | bf16 耗时（RTF） | W8A8 耗时（RTF） |
|---|---|---|---|---|
| F5-TTS Base | 0.77 GiB / 1.4 s（W8A8 0.46 GiB / 2.4 s） | 9.1 s | 1.88 s（0.21） | 1.69 s（0.19） |
| CosyVoice2-0.5B | 1.90 GiB / 7.6 s（W8A8 1.53 GiB / 8.9 s） | 10.2 s / 8.2 s | 2.82 s（0.28） | 2.78 s（0.34） |

- CosyVoice2 bf16 耗时分解：LLM 自回归采样 2.56 s（约 91%）、flow 10 步 CFG 0.20 s、HiFT 声码器 0.03 s；
  W8A8 主要降低显存（1.90 → 1.53 GiB），0.5B LM 小矩阵上 int8 反量化开销使 RTF 略升（0.28 → 0.34）；
- F5-TTS W8A8 显存 0.77 → 0.46 GiB 且略快（RTF 0.21 → 0.19）；
- 测试：`tests/test_f5_tts.py` 12 项、`tests/test_cosyvoice2.py` 12 项（前端 / tiny 模型 / 转换 / 管线 / HTTP 服务 /
  真实 checkpoint 与官方或 ONNX 对照 / W8A8），tinyinfer 全量 105 项通过。

## 19. 图片生成支持（M12）

目标：在 tinyinfer 内实现 Qwen-Image-2.1-Turbo 文生图（Qwen3-VL 文本塔 + flow matching DiT + 单帧 3D VAE
解码），复用现有 `LinearBase` / W8A8 现场量化与 FastAPI 服务约定。范围为纯文生图（CFG=1、8 步默认 sigma 表）：

- **不做**：图像编辑 / 参考图 / 多图输入（Qwen3-VL 视觉塔与图像条件分支不实现）；不生成 bf16 转换
  （文本塔 ~15.1 GiB + DiT ~14.2 GiB，12 / 16 GiB 显卡放不下，仅转换 W8A8 checkpoint）。

本地 checkpoint：HF `Qwen/Qwen-Image-2.1-Turbo`（raw 32.4 GB：`transformer/` 两个分片 14.2 GB、
`text_encoder/model.safetensors` 17.5 GB、`vae/` 0.68 GB、`processor/` 与各 `config.json`），W8A8 转换后位于
`D:\models\Qwen-Image-2.1-Turbo-tinyinfer-w8a8`（15.4 GB）。参考实现为 diffusers 的 `QwenImage21Pipeline` /
`QwenImage21Transformer2DModel` / `AutoencoderKLQwenImage21` 与 transformers 的 `Qwen3VLTextModel`
（仅开发期对照，非 tinyinfer 依赖）。

### 19.1 模型（`qwen3_vl.py` / `qwen_image21.py` / `qwen_image_vae.py`）

| 模块 | 计算 | 算子 |
|---|---|---|
| `Qwen3VLTextModel` 36 层 | Qwen3-VL 文本塔（hidden 4096、32/8 头 GQA、head_dim 128、intermediate 12288、RoPE θ=5e6、q/k RMSNorm、SwiGLU）；返回末层输出（**pre final norm**，与 diffusers pipeline 的 norm hook 一致） | `Embedding`、`RMSNorm`、`LinearBase`、`apply_rope` + `attention_prefill`（ragged cu_seqlens 因果） |
| `QwenImage21Transformer` 32 层 | DiT：inner 3840、32 头 × 128、patch 1×1（in/out 64）、context_in_dim 4096；`txt_in` = ZeroCenterRMSNorm（fp32、`*(w+1)`）→ in_layer → GELU(tanh) → out_layer；`img_in` Linear；正弦 timestep（256 维、time_factor 1000）→ 2 层 MLP；`modulation = SiLU → Linear(3840 → 4×3840)`；每层 adaLN（`norm(x)*(1+scale)`，`x += tanh(gate)*branch`）+ SwiGLU MLP；3 轴 RoPE（frame/height/width = 16/56/56，交错成对展开，fp32 旋转）；`causal_condition=True` 时 text 行用 t=0、image 行用 t | `RMSNorm`、`LinearBase`、`apply_rope`、`attention_prefill`（padded） |
| 注意力与 KV cache | text token 各轴取同一位置，image token frame=text_len、h/w 取 `range(-(H-H//2), H//2)` 行优先；prefill 文本行仅文本因果、目标行全注意力；step 0 `extract` 缓存文本前缀 K/V（post-RoPE），后续步 `cached` 仅算目标 token 并 attend 到 [前缀 \| 目标] | `attention_prefill` |
| `QwenImageVAEDecoder` | 单帧解码退化为 2D：post_quant_conv 1×1 → conv_in 3×3 → mid（resnet + 单头全局 SDPA + resnet）→ 5 个 up_block（各 3 个 resnet；前 4 个最近邻 2× 上采样（fp32）+ conv 3×3；DupUp 平均 shortcut 取最后一帧）→ RMS_norm（`F.normalize(x.float(), dim=1)` 分块实现，`* sqrt(C) * gamma`）→ SiLU → conv_out | conv、SDPA、`RMSNorm` |

要点：

- 张量名与 diffusers checkpoint 完全一致：text encoder 去掉 `model.language_model.` 并丢弃 `norm` / `lm_head` /
  `model.visual.*`；VAE 只保留 `decoder.*` 与 `post_quant_conv.*`，丢弃单帧不用的 `.time_conv.`；`load_weights`
  均为严格全量加载（含 int8 层的 `weight_scale` 检查）；
- 文本塔与 DiT 的线性层全部是 `LinearBase`（W8A8 现场量化），文本塔 `embed_tokens` 保持 bf16；VAE 保持 bf16；
- 3 轴 RoPE 查表 `[0..8191, -1024..-1]`（负位置按 Python 负索引），cos/sin 用 `repeat_interleave(2)` 展开为交错对，
  旋转在 fp32 完成；`timestep` 内部乘 time_factor=1000；
- `tools/convert_qwen_image_checkpoint.py` 输出 `transformer/model.safetensors`、`text_encoder/model.safetensors`、
  `vae/model.safetensors`、`processor/`、`config.json`（`model_type=qwen_image21`、`sample_sigmas`、`quantization`、
  三个子模型配置、`latents_mean` / `latents_std` 取 diffusers `AutoencoderKLQwenImage21` 类默认值，64 维）；
  `--quantize w8a8` 将 transformer 与文本塔的 2D 线性权重存为 int8 + fp32 per-output-channel scale
  （`tinyops.quantize_per_channel`）；真实 checkpoint 转换耗时：transformer 152 s（297 张量）、
  text_encoder 152 s（397 张量）、vae 1.8 s（128 张量）。

### 19.2 管线（`tinyinfer/image/qwen_image_synthesizer.py`）

- 提示词模板 `<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`，
  Qwen2 BPE（`tokenizers.Tokenizer.from_file`），去掉前 14 个 system 前缀 token 的嵌入；
- 初始噪声 `randn((1, 64, H/16, W/16), generator=CPU, dtype=dtype)`（与 diffusers 同 generator 逐位一致），
  转置打包为 `(1, N, 64)`；宽高向下取整到 32 的倍数；
- 8 步 FlowMatch Euler：`timestep = (sigma * 1000).to(dtype) / 1000`（即 bf16 舍入后的 sigma），
  `latents = (latents.float() + (sigma_{i+1} - sigma_i) * v).to(dtype)`；sigma 表
  `[1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]` + 终止 0，CFG=1；
- 解码：`latents * std + mean` → VAE decode → clamp(-1, 1) → `(x/2 + 0.5).clamp(0, 1)` → 四舍五入 uint8 → PIL RGBA；
- 显存策略：W8A8 下文本塔 7.6 GiB、DiT 6.6 GiB、VAE 0.47 GiB；`offload=True`（默认）时文本塔与 DiT 常驻 CPU
  内存、按阶段 `.to(device)` 后再搬回，VAE 常驻 GPU；加载时 `_check_memory` 校验
  `max(文本塔, DiT) + VAE <= 0.9 × 显存`，否则报错并提示 W8A8；预量化 checkpoint 由 `config.json` 的
  `quantization` 自动识别，`quantization="w8a8"` 也可现场量化浮点 checkpoint；
- `generate(prompt, height=1024, width=1024, seed=None, num_images=1, use_kv_cache=None, latents=None)` 返回
  `list[PIL.Image]`（RGBA），`num_images > 1` 时第 i 张使用 `seed + i`。

### 19.3 服务端（`tinyinfer/server/image_http.py` + `examples/run_image_server.py`）

- `POST /v1/images/generations`（JSON：`prompt`、`model`（忽略）、`n` 1–4、`size` `WxH` 且为 32 的倍数或
  `auto` → 1024×1024、`response_format` `b64_json` / `png`（仅 `n=1`）、`seed`（扩展）），`GET /v1/models`、
  `GET /health`；合成器挂在 `app.state`，`threading.Lock` 串行化 GPU 调用；空 prompt / 非法 size / 非法格式 /
  `n` 越界返回 400；
- `examples/run_image_server.py`：`--model-path`、`--device`、`--dtype`、`--quantization w8a8`、
  `--served-model-name`、`--seed`、`--no-offload`、`--no-kv-cache`，默认端口 8785。

### 19.4 验证结果（真实 checkpoint）

- DiT：2 层 fp32 切片与 diffusers `QwenImage21Transformer2DModel` 逐元素一致（prefill / extract / cached，
  `atol=rtol=2e-4`）；32 层 bf16 整模型与 diffusers 余弦 0.99945、最大误差 0.28（输出幅值 3.8，平均误差 0.022）；
- 文本塔：2 层 fp32 切片与 transformers `Qwen3VLTextModel` 最大误差 < 5e-3、余弦 > 0.999999（`norm` hook 取
  pre-norm 输出）；36 层 bf16 整模型与 diffusers 嵌入余弦 0.99943，W8A8 嵌入余弦 0.925（离群值幅值 ~400 导致
  per-token int8 激活量化误差较大，但对端到端速度场影响很小）；
- VAE：fp32 解码与 diffusers 最大误差 4.1e-6、余弦 > 0.99999；
- 端到端（256×256、seed 42、prompt "A red apple on a wooden table, studio photo"、8 步）：diffusers 参考管线
  （bf16 + sequential CPU offload）vs tinyinfer W8A8——初始 latents 完全一致；逐步速度场余弦
  0.9992 / 0.9984 / 0.9985 / 0.9977 / 0.9982 / 0.9980 / 0.9976 / 0.9963；最终 latents 余弦 0.9968；解码图像
  像素余弦 0.998（平均绝对差 4.37/255）；用我们的 VAE 解码参考 latents 与参考图像余弦 0.99999；
- 1024×1024 生成图人工检查为干净写实的红苹果照片，W8A8 输出与 diffusers 参考图几乎一致。

### 19.5 性能（RTX 3080 Ti 12GB，W8A8，8 步，2 次取最优）

| 分辨率 | 总耗时 | 文本编码 | 去噪 | VAE 解码 | 峰值显存 |
|---|---|---|---|---|---|
| 512×512 | 10.84 s | 5.20 s | 5.51 s | 0.12 s | 8.11 GiB |
| 1024×1024 | 14.95 s | 5.26 s | 9.21 s | 0.47 s | 8.11 GiB |
| 1536×1024 | 18.84 s | 5.26 s | 12.88 s | 0.70 s | 8.11 GiB |
| 2048×2048 | OOM | — | — | — | — |

- 加载 5.1 s，加载后仅 VAE 常驻显存 0.47 GiB；峰值 8.11 GiB 出现在文本塔阶段（7.6 GiB 权重 + 激活），
  阶段换入/换出使文本编码包含 7.6 GiB 权重 H2D 拷贝（约 5.2 s）；
- 2048×2048 在 12 GiB 卡上 VAE 解码显存溢出（解码耗时 30 s）；在 RTX 5070 Ti 16 GiB 上正常：总 40.24 s
  （编码 5.40 s / 去噪 32.51 s / 解码 2.34 s），峰值 11.17 GiB；VAE 的 RMSNorm 改为分块 fp32 归一化，
  避免高分辨率特征图的整块 fp32 临时张量；
- 测试：`tests/test_qwen_image.py` 14 项（tiny DiT / 文本塔 / VAE 与 diffusers、transformers 对照、W8A8 现场
  量化、转换器、合成器、HTTP 服务；真实 checkpoint 的 VAE / 文本塔 / DiT 切片与整模型 / 全量加载 /
  W8A8 精度 / 合成器与服务），tinyinfer 全量 119 项通过。

## 20. MoE / 线性注意力混合文本模型支持（M13）

目标：在 tinyinfer 内实现 Qwen4-35B-A3B（`model_type=qwen4_moe_text`）文本模型结构，直接加载 msModelSlim
导出的 W4A8 预量化 checkpoint（14 个 shard，48.9 GB），在本机两张显卡（RTX 3080 Ti 12GB + RTX 5070 Ti
16GB）上按层切分跑通真实生成。范围为纯文本单序列推理 + 示例 CLI：

- **不做**：视觉塔（`model.visual.*`）、MTP 头（`mtp.*`）、QSA 稀疏索引器（见下）、OpenAI 兼容服务与
  continuous batching（只提供 `examples/run_qwen4.py` 单请求贪心/采样示例）。

本地 checkpoint：`D:\models\Qwen4-35B-A3B-w4a8`（ModelScope `Eco-Tech/Qwen4-35B-A3B-w4a8`，
`quant_model_weights-00001..00014.safetensors` + `quant_model_weights.safetensors.index.json`；
`model.language_model.*` + `lm_head.*`，不含 PLE 表的语言权重约 21.2 GB，PLE n-gram 表 23.0 GB int8；
视觉塔 0.89 GB 与 MTP 1.72 GB 在 checkpoint 中但不加载）。参考实现为 transformers 5.17 的
`Qwen4ExpForCausalLM` / `Qwen4ExpTextConfig`（仅开发期对照，非 tinyinfer 依赖）。

### 20.1 模型结构（`tinyinfer/models/qwen4.py`）

架构事实（`config.json` 的 `text_config`）：hidden 2048、40 层（30 层 GatedDeltaNet + 10 层全注意力，
每 4 层一次，索引 3, 7, …, 39）、vocab 248320、RMSNorm eps 1e-6（Gemma 风格 `(1+w)`、fp32）、无 final
norm（末尾是 `hyper_connection_mixer` + `lm_head`）、RoPE 部分旋转（`partial_rotary_factor=0.25` →
旋转维 64，θ=1e7，half-repeat 布局）。

| 模块 | 计算 | 算子 |
|---|---|---|
| 嵌入 | `embed_tokens`（248320×2048 bf16） | `embedding` |
| mHC（`Qwen4HyperConnection`） | 4 条残差流（`hc_count=4`，宽 2048）；每个子层前 Gemma RMSNorm + 低秩（256）输入混合，子层后门控写回 + 可选归一化 | `fused_hc_mix`（norm + mix 融合）、`hc_mix`、`hc_combine`、`hc_combine_norm` |
| GDN（`Qwen4GDN`） | `in_proj_qkv` 8192（2×2048+4096）、`in_proj_z` 4096、`in_proj_a/b` 32、depthwise conv1d（k=4，silu）、16 k-heads × 128 / 32 v-heads × 128、`A_log` / `dt_bias`；输出 RMSNorm + **sigmoid** 门控 | `causal_conv` / `causal_conv_decode`、`attention_gdn`（`use_qk_l2norm=True`）、`rmsnorm` + `sigmoid_gate_mul` |
| 全注意力（`Qwen4Attention`） | 16 头 × 256（`q_proj` 8192，每头 `[q256 \| gate256]`，int8 W8A8）、2 KV 头 × 256（int8 W8A8）、`o_proj` 4096→2048（bf16；expert-cache 模式加载时转 W8A8）、Gemma q/k norm、sigmoid 输出门控；paged KV cache（block 64） | `fused_qk_gemma_rmsnorm_rope_gate`（q/k Gemma norm + 部分 RoPE + gate 拆分融合）、`attention_prefill`（因果）/ `attention_decode`、`sigmoid_gate_mul`、`quantize_per_token`、`linear_w8a8` |
| MoE（`Qwen4MoE`） | router bf16（256×2048）→ `topk_softmax(8, normalize)`；256 个 int4 路由专家（中间维 512，W4A8）+ 1 个共享专家（bf16；expert-cache 模式转 W8A8）+ sigmoid 共享门；T=1 decode 普通模式用静态 block layout（每槽一个 16 行 block，跳过 `moe_align_block_size`），expert-cache 模式用 `block_m=1` AWQ GEMV（单行单专家）；prefill cache 模式按槽位数分块且 `block_m=16` | `router_gemv`、`topk_softmax`、`moe_align_block_size`、`moe_permute_quant`、`grouped_gemm_w4a8`、`moe_sum_reduce`、`moe_cache_remap`、`moe_cache_fill`、`silu_and_mul_quant`、`silu_and_mul`、`shared_expert_gate` |
| PLE（`Qwen4PLE`，第 2 层，一索引） | 3-gram × 16 头（`(ngram_size-1)*heads_per_ngram`）哈希 id（splitmix64 + 每头素数词表，base 1e7，总计 160,003,086，pad 到 512 → 160,003,584 = 128 shard × 1,250,028 行）；按行 gather int8 表 × group-32 scale → `key_proj` / `value_proj`（expert-cache 模式 W8A8）→ 门控 `qwen4_gate_reduce` → dilated short conv（k=4、dilation=3、state_len=9、silu）→ 注入 4 条残差流 | `qwen4_ngram_hash`、`qwen4_gate_reduce`、`short_conv_varlen` |
| 输出 | `hyper_connection_mixer`（`use_combine=False`：只做低秩混合 + 归一化）→ `lm_head`（bf16；expert-cache 模式 W8A8，248320×2048） | `hc_mix`、`linear` |
| QSA 索引器 | 全注意力层的 block top-k 稀疏选择；`seq_len ≤ 2051`（`block_topk=512` × `compress_ratio=4` + 3）时 dense 因果注意力与稀疏选择完全等价，超过直接 `ValueError`（稀疏路径未实现） | — |

要点：

- 权重格式（msModelSlim W4A8）：全注意力 q/k/v 投影为 int8 + fp32 per-output-channel `weight_scale`；
  `o_proj`、共享专家 gate/up/down、GDN、PLE `key_proj` / `value_proj`、mHC、router、各 norm、
  `embed_tokens`、`lm_head` 为 bf16（expert-cache 模式在加载时把 `o_proj`、共享专家、GDN
  `in_proj_qkv/in_proj_z/out_proj`、PLE `key_proj/value_proj`、`lm_head` 在 CPU 上量化为 per-row
  symmetric int8 W8A8）；路由专家为逐专家 int4（`(N // 2, K)` int8，低 nibble 为偶输出通道、
  高 nibble 为奇输出通道，二进制补码 −8..7）+ fp32 per-channel `weight_scale`；PLE 表为 128 个
  `shard_{i}.weight`（int8 `[1250028, 128]`）+ `shard_{i}.scale`（fp32 `[1250028, 4]`，每 32 列一个
  scale）。checkpoint 里 int4/int8 张量附带的 `weight_offset`（对称量化恒为 0）与 `scale_bias`（AWQ 平滑
  元数据）不参与推理，加载时跳过。
- 反量化约定（对官方 bf16 `Qwen/Qwen4-35B-A3B` 做 range 读取核对，见 20.4）：dense int8 与 PLE 表为
  `q * scale`（**不乘** 127/7）；PLE 为 `w.reshape(rows, 4, 32) * scale[:, :, None]`；int4 专家为
  `q * scale`（同样不乘 127/7）；`embed_tokens` / `lm_head` 与官方 bf16 逐位相同。up/down 专家的 AWQ
  up-down 平滑因子已烘进权重（up 按输出通道乘 s、down 按输入通道除 s，实测行/列回归比值互为倒数），
  推理时无需再乘。
- 路由专家在加载时重打包为 tinyops AWQ int4：`repack_expert_int4_to_awq` 把有符号 nibble 平移到
  AWQ 区间（`q_awq = q + 8`，即 `nibble ^ 8`），per-channel scale 原样保留（AWQ 对称反量化是
  `(q' - 8) * scale`，不能再乘 127/7），输出 int32 `(E, K, N//8)`；
  加载器按 (层, 投影) 把同一 shard 内的专家分组、每 32 个专家一批重打包，gate / up 分别写入
  `gate_up_qweight` 的 N 维两半，零点固定 8（`0x88888888`），走 `grouped_gemm_w4a8`；未量化路径
  （tiny 测试）直接用 `fused_experts`。
- PLE 表不进显存也不整表读入内存：`NgramHostTable` 对 128 个 shard 的权重与 scale 建 numpy
  memmap，按需按行 gather（`id // rows_per_shard` 定位 shard），组内 scale 在 CPU 上展开，fp32 结果再搬到 GPU。
- 权重加载入口 `load_qwen4_checkpoint(model, model_path)`：从 `*.safetensors.index.json` 取 shard 列表，
  流式遍历 shard，跳过 `mtp.*` / `model.visual.*` / `self_attn.indexer.*` / `*.weight_offset` /
  `*.scale_bias` / PLE shard 张量，按层分发到各子模块；`load_float_state_dict` 用于 tiny fp32 测试
  （与 HF `Qwen4ExpForCausalLM` 的 state dict 对齐，忽略 indexer / rotary_emb）。

### 20.2 状态与多卡切分

- 状态对象 `Qwen4State` 持有每层状态：GDN 层 `_GDNState`（recurrent state `(1, HV, Dv, Dk)` fp32 +
  conv state `(1, 8192, 3)`），全注意力层 `_FullAttnState`（paged KV cache，block 64，`write` 直接
  按 flat view 索引写入），PLE `_PLEState`（conv state `(2, 8192, 9)`，slot 0 保留、用 slot 1；历史
  context 初始填 eos=248044，保留在宿主机 CPU 上；预分配 decode 用的 `short_conv_varlen` 索引张量），
  以及 `seq_len`。
- 按显存自动切分：`_plan_layer_devices()` 估算每层权重字节（int4 专家按 `params/2`、bf16 张量按 2 字节等），
  对 2 卡枚举切分点，最小化 `max(mem0 / (cap0 - 2 GiB), mem1 / (cap1 - 2 GiB))`（embed 算在首卡、mixer +
  lm_head 算在末卡）；本机 3080 Ti 12GB 拿 16 层 + embed，5070 Ti 16GB 拿 24 层 + mixer + lm_head。
  设备边界处把 hidden / 4 条残差流搬过去；每卡一个 `RotaryEmbedding`，初始化时把 fp32
  `[cos(rot/2) | sin(rot/2)]` 合并缓存预建到 `max_dense_tokens`（2051）供融合 QK 算子使用。
- `forward(input_ids, state, logits_to_keep)` 支持 prefill 与单 token decode（`T=1` 走 decode 路径），
  `generate(...)` 为贪心 / top-k / top-p 采样循环（可带 `seed`）。
- decode 延迟优化（`generate` 贪心路径）：
  - 每个 `forward` 只做一次 `ids` / `positions` 搬运与每设备缓存（原先每层各搬一次），rotary 缓存
    静态查表不再有 `positions.max().item()` 的 GPU 同步；
  - PLE 的 n-gram 哈希改在 CPU 上用 `qwen4_ngram_hash` 的 CPU 路径计算，直接在宿主机 mmap 上 gather，
    经 pinned buffer 异步 H2D 进显存，避免了 `ids.cpu()` 的设备同步，并可与前面层的 GPU 计算重叠；
  - 全注意力用 `fused_qk_gemma_rmsnorm_rope_gate`，mHC 用 `fused_hc_mix`，去掉中间张量与多次拷贝；
  - 贪心采样在设备上 `torch.argmax`，不再把 248k logits 拷回 CPU；
  - `_Qwen4DecodeGraph`：贪心 decode 把每个设备分组（embed + 各层 + mixer + lm_head + argmax）捕获为
    一个 CUDA Graph（预热用临时 `Qwen4State`，不污染真实状态），每步只更新 token / position /
    `seq_lens` / PLE 嵌入缓冲并 replay，设备间用事件排序后拷贝 hidden。

### 20.3 示例（`examples/run_qwen4.py`）

```bash
python examples/run_qwen4.py --prompt "用一句话介绍杭州。" --max-new-tokens 128
```

参数：`--model-path`（默认 `D:\models\Qwen4-35B-A3B-w4a8`）、`--devices cuda:0,cuda:1`、`--prompt`、
`--system`、`--raw-prompt`（不走 chat template）、`--reasoning-effort off|low|high|xhigh`（默认 `low`，
tokenizer 的 chat template 默认 `high`；`preserve_thinking=True`）、`--max-new-tokens`、`--temperature`、
`--top-k`、`--top-p`、`--seed`、`--verbose`。tokenizer 优先从 `tokenizer-compat/` 子目录加载；
EOS 取 `generation_config.json` 的 `[248046, 248044]`；结束打印生成文本、tok/s 与各卡显存。

### 20.4 验证结果（真实 checkpoint）

- tiny fp32 模型（hidden 64、4 层、2/4 heads、4 experts top-2、hc 4/16、PLE 2 头）与 transformers
  `Qwen4ExpForCausalLM` 对照：prefill logits 最大误差 < 2e-3、余弦 > 0.9999；带 eos 的 prompt 连续 4 步
  cached decode 逐 token 一致；增量 decode vs 全量重算一致；`generate` 一致；PLE 哈希参数
  （multipliers / 每头词表大小与偏移）与 HF 参考函数逐项相等；int4 重打包与参考反量化逐位相等；
  `seq_len > max_dense_tokens` 抛 `ValueError`。
- 量化格式核对（对官方 bf16 `Qwen/Qwen4-35B-A3B` 的 safetensors 做 range 读取比对）：lm_head / q_proj /
  shared gate_proj / PLE shard 0 的 int8 行按 `q * scale` 反量化后余弦 ≥ 0.9997、相对误差 0.6%–2.0%
  （乘 127/7 会偏 17 倍）；`embed_tokens` / `lm_head` 与官方 bf16 逐位相同；
  路由专家 int4 按 `q * scale` 反量化与官方 bf16 相对误差 0.7%–0.9%、余弦 1.0（4 个不同专家 id）；
  W8A8 线性层 `quantize_per_token` + `linear_w8a8` 与 `x @ dequant.T` 相对误差 0.8%。
- 路由专家整链参考测试（真实维度 E=16、K=2048、中间维 512、top-8，随机 int4 权重与 scale）：
  `repack_expert_int4_to_awq` → `moe_permute_quant` / `moe_align_block_size` → `grouped_gemm_w4a8`
  → `silu_and_mul_quant` → `grouped_gemm_w4a8` → `moe_sum_reduce` 与 torch 反量化参考 matmul 的相对误差
  M=1 / 8 / 40 均为 2.5%–2.7%（int8 激活量化误差量级）。修复前该测试误差约 6500 倍，根因是
  `repack_expert_int4_to_awq` 多乘了 `127/7`：tinyops AWQ 对称反量化是 `(q' - 8) * scale`
  （`quantize_awq_weight` 用 `scale = max_abs / 7`），per-channel scale 应与 checkpoint 相同，多乘
  127/7 会让每层专家输出放大约 18 倍、两层叠乘后模型输出乱码；修正后真实 checkpoint 输出连贯文本。
- decode 优化验证（合成权重、真实配置、双卡）：`generate` 贪心与 eager 逐 token 一致；CUDA Graph 路径
  可复用同一 `Qwen4State`，`max_seq_len` 边界、EOS 提前结束与单卡（tiny）路径均与 eager 一致；
  `tests/test_qwen4.py` 新增 `test_qwen4_cuda_graph_decode_matches_eager`。合成基准（随机权重、stub PLE）：
  优化前 decode 53.2 ms/tok（18.8 tok/s），优化后 eager 串行约 29 ms/tok、CUDA Graph 约 23 ms/tok
  （43–48 tok/s）；200 token prefill 约 95 ms；tinyops 内核修复后 CUDA Graph 59–60 tok/s
  （约 16.7 ms/tok）。
- tinyops 内核修复（`csrc/ops/grouped_gemm_quant.cu`、`csrc/ops/causal_conv.cu`，各自 pytest 全通过）：
  - `grouped_gemm_w4a8` 原实现每线程每 k-tile 发 16 条跨步全局 load（8 倍重复访存、无预取）；改为
    每线程 2 个合并字协作载入共享内存 raw tile + 寄存器预取下一 k-tile，按组边界 flush：
    gate_up（M=128, K=2048, N=1024, block_m=16）89.1 → 31.8 µs，down（K=512, N=2048）25.3 → 13.0 µs；
  - `causal_conv_decode` 原来 grid = batch（decode 时仅 1 个 block 扫 8192 通道）；改为按
    (batch, 通道分块) 铺开：23–27 → 9.7 µs。
  两项合计合成基准 CUDA Graph decode 43–48 → 59–60 tok/s；剩余热点为 bf16 `linear`（约 4.6 ms/tok，
  已接近显存带宽）与 `hc_mix`（约 1.5 ms/tok）。
- 真实 checkpoint（msModelSlim W4A8，14 shard，48.9 GB，加载约 17.4 s）：`tests/test_qwen4.py` 的
  checkpoint smoke 测试（贪心 8 token 续写 "The capital of France is" 含 "Paris"）通过；示例 CLI：
  `--reasoning-effort off --prompt "用一句话介绍杭州。"` 输出 "杭州是一座将千年江南韵味与现代都市活力交融的
  城市，以西湖的诗意山水、深厚的南宋文脉和蓬勃的数字经济而闻名于世。"；`--raw-prompt` 续写
  "The capital of France is" → " Paris. The capital of France is not London/Berlin. …"（贪心；bf16 原子
  归约的微小数值差异偶尔会翻转接近的 logits，不同次运行个别 token 可能不同）；`--reasoning-effort low`
  先输出思维链（128 token 内可能尚未结束 thinking）。
- 性能（2 卡：cuda:0 3080 Ti 12GB 16 层 + embed，cuda:1 5070 Ti 16GB 24 层 + mixer + lm_head）：
  真实 checkpoint 连续生成（33 token prompt，76–94 token 输出）50–56 tok/s（CUDA Graph，含每 state 的
  graph 捕获）；128 token 端到端约 48–51 tok/s；显存 allocated 8.33 / 11.97 GiB、峰值 9.24 / 12.86 GiB；
  PLE 表 23.0 GB 常驻宿主机 mmap。
- tinyops 修复：`csrc/ops/attention_prefill.cu` 两处 `cudaFuncSetAttribute(kernel,
  cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem)` 原被 `static bool configured` 保护，只在首个
  设备上生效；head_dim 256 的动态 smem 66 KB 超过 48 KB 默认上限，导致切到第二张卡时
  `cudaErrorInvalidValue`。改为每次 launch 无条件调用（该属性是 per-device 的）。
- 测试：`tests/test_qwen4.py` 9 项（哈希参数、int4 重打包、tiny 对照 prefill/decode/generate、
  CUDA Graph decode 与 eager 一致、dense 上限拒绝、tiny CPU+GPU 混合 MoE 对照与重平衡/校验、
  tiny GPU 专家缓存对照与元数据/校验、tiny 分块 prefill 缓存对照、真实 checkpoint smoke；最后一项需
  真实 checkpoint 与 2 卡，缺失时 `pytest.skip`；缓存两项见 20.5）。
- 单卡 CPU+GPU 混合 MoE（`--hybrid-moe` / `--gpu-experts auto|N`，适用于单张 16GB 显卡如 5070 Ti）：
  - 设计：`Qwen4Experts` 支持 `hybrid`（仅 `quantized=True` 且单设备）。每层 GPU 缓冲区有
    `gpu_slots + 1` 个槽位，末位为 dummy 槽（scales 置 0 → 输出 0）；`slot_of_id` 把冷专家映射到 dummy
    槽位，热点专家走原 W4A8 `grouped_gemm_w4a8`，冷专家权重在宿主机保存转置 AWQ int4
    （`(E, N/8, K)` int32 + scales，约 16.4 GB 内存）并由 CPU 计算。`--gpu-experts auto` 按可用显存
    （总显存 - 2 GiB 预留 - 非专家权重）计算每层槽位数，5070 Ti 16GB 上为 149/256。
  - tinyops 新内核（`csrc/ops/awq_gemv_cpu.cu`）：`awq_gemv_cpu`、`awq_moe_cpu_assign`、`awq_moe_cpu`、
    `awq_moe_hybrid_cpu`。SSE2 AWQ nibble 解包 + 自建 spin-wait 线程池（CUDA extension host 侧无
    OpenMP，`at::parallel_for` 实际串行）；CPU 路径复刻 GPU W4A8 语义（per-token int8 激活量化、
    bf16 舍入、per-token int8 SwiGLU 量化）。`activation.h` 新增 host/device 逐位一致的
    `DetExp` / `DetSilu` / `SiluMulQuantValueDet`（CUDA `__expf` 与 CPU exp 的微小差异会在 bf16 边界
    翻转 act 量化，经 MoE 路由放大导致输出发散），GPU `silu_and_mul_quant` 也改用该实现；
    `awq_moe_hybrid_cpu` 融合冷专家计算 + 热点/冷点按 slot 顺序的加权归约，混合路径与全 CPU 路径逐位一致。
  - 动态重平衡：每层累计 `hit_counts`，prefill 后与每 64 步 decode 按命中排序，保留旧槽位、把新热点
    专家批处理转置/拷贝进空出槽位（转置在 GPU 上做）；`hot_ids` 保持按 slot 顺序（修复第二次重平衡时
    按命中顺序解释旧槽位导致权重/映射错位、生成退化的 bug）。重平衡只影响速度，不改变输出（逐位一致）。
  - 单卡 decode：`_Qwen4HybridDecodeGraph` 每层两张共享 pool 的 CUDA Graph（pre：PLE/attn/GDN/mHC/
    shared/router/hot MoE → 持久缓冲；host D2H 小张量 + 冷专家 CPU 计算 + pinned H2D；post：
    routed + shared → hc_combine），缓冲原地更新，重平衡不破坏已捕获的图；`generate` 复用原 decode
    graph 接口。加载改为 GPU repack 后转置 D2H，加载耗时约 23–26 s。
  - 实测（单张 5070 Ti 16GB，torch `cuda:1`，149/256 hot）：显存 allocated 14.11 GiB / 峰值
    14.95 GiB，宿主约 16.4 GB；33 token prompt + 90 token 输出端到端约 5.4–6.3 s（prefill ~1.4 s、
    prefill 重平衡 ~0.68 s、graph 捕获 ~0.1 s、decode 90 步），稳态 decode 约 30 ms/token
    （~30–33 tok/s，每 64 步重平衡约 0.15 s）；混合路径与 `--gpu-experts 0` 全 CPU 路径逐 token
    完全一致；`--reasoning-effort off` 中文输出与双卡一致连贯。
  - 测试：tinyops `tests/test_awq.py` 新增 CPU GEMV / MoE / hybrid 归约正确性与参数校验测试；
    `tests/test_qwen4.py` 新增 `test_qwen4_hybrid_moe_tiny`（tiny 量化模型 normal/hybrid/all-CPU
    对照、两次重平衡槽位与权重一致性、hybrid CUDA Graph generate 与全 CPU 一致、参数校验）。

### 20.5 GPU 专家缓存与单卡 5070 Ti 内核优化（M14）

目标：在单张 5070 Ti 16GB 上参考 seppia 的“专家常驻 pinned host + GPU LRU 槽位池”设计，把单卡
decode 从 CPU+GPU 混合 MoE 的 ~30 tok/s 提升到接近 GPU 带宽极限；同时保留原混合 MoE 路径。

- 新 tinyops 算子（`csrc/ops/moe_cache.cu`，`docs/awq/README.md`）：
  - `moe_cache_remap(ids, expert_slot, slot_expert, slot_stamp, ctl, job_expert, job_slot, stats=None)`
    单 block LRU 映射：clock/stamp 维护槽位最近使用时间，`ctl[4]=[clock, live_slots, job_count, 0]`，
    `stats[2]=[hits, misses]`；返回 int32 `slot_ids`，把 miss 按 rank 写入 `job_expert/job_slot` 供
    填充 kernel 使用；要求 `ids.numel() <= slots`。
  - `moe_cache_fill(host_gate_up_qweight, host_gate_up_scales, host_down_qweight, host_down_scales,
    gate_up_qweight, gate_up_scales, down_qweight, down_scales, job_expert, job_slot, ctl)`：
    GPU kernel 直接读取 pinned host 的 AWQ int4 权重/scales，按 `job_count` 搬入 GPU 槽位
    （4 个 plane，`__ldcs` 16B 向量路径 + 标量 fallback），可在 CUDA Graph 内 replay。
- `Qwen4Experts` 新增 `expert_cache=True` 模式（与 `hybrid` 互斥）：所有 256 个专家的 AWQ int4 权重
  以 GPU 布局保存在 pinned host（`host_gate_up_qweight (E,K,2I/8)`、`host_gate_up_scales (E,2I)`、
  `host_down_qweight (E,I,H/8)`、`host_down_scales (E,H)`，约 16.2 GiB 宿主内存）；GPU 每层只有
  `gpu_slots` 个 LRU 槽位（`--gpu-experts auto` 在 5070 Ti 上为 177/256），加载时预填专家 0..S-1。
  decode 的 `Qwen4Experts.forward` 在既有 `_Qwen4DecodeGraph` 整模型单图内完成 remap + fill +
  grouped GEMM，无需逐层 host 同步；prefill 按 `chunk = max(1, num_slots // top_k)` 分块，保证每块
  assignment 数不超过槽位数。
- dense int8：expert-cache 模式构造时把 `lm_head`、GDN `in_proj_qkv/in_proj_z/out_proj`、全注意力
  `o_proj`、PLE `key_proj/value_proj`、共享专家 `shared_gate_up/shared_down` 建成 W8A8
  `Qwen4Linear`；loader 在 CPU 上把 bf16 checkpoint 张量按 per-row symmetric int8 量化后拷入显存
  （共享专家 gate/up 按行块写入 `load_weight_rows`），同时自动槽位预算扣减一半 dense 字节。注意力
  q/k/v 仍直接用 checkpoint 的 int8 W8A8 权重；mHC/router/embed 保持 bf16。
- PLE 页缓存：`--preload-ple` 在加载末尾按 64 MiB 块顺序读取 PLE mmap 文件（21.5 GiB）进 OS page
  cache，避免 decode 每 token 的随机磁盘缺页（实测 24.1 → 15.3 ms/tok；代价是加载时间随 OS 缓存
  状态增加 8–21 s）。
- prefill 加速：cache 模式 prefill 分块后仍走 `moe_align_block_size`；把分块调用的 grouped GEMM
  `block_m` 固定为 16（避免 T=21 时按 64 行 block 造成 ~38 倍空行计算与 4 倍 permute 行数），真实
  T=33 prompt 预热后 prefill 由 825 ms 降到约 82 ms（CUDA kernel 总计约 39 ms，其余为 Python/launch
  开销；进程内第一次 forward 另有 ~0.4–0.9 s 的一次性 CUDA 模块懒加载开销）。
- 内核优化：
  - `hc_mix`：`csrc/ops/hc_mix.cu` 新增 M==1、bf16/half、16B 对齐时的 warp GEMV fast path
    （`HcMixDownGemvKernel` 每 warp 一个 lowrank 输出、共享内存缓存 x；`HcMixUpGemvKernel` 每 warp
    一个输出通道、共享内存缓存 t，4 warps/block），decode 侧 `hc_mix` 合计 2.2 → 1.37 ms/tok
    （Down ~0.78 ms + Up ~0.59 ms），保留原 Tensor Core 路径处理 M>1 / 其他 dtype。
  - `grouped_gemm_w4a8`：`csrc/ops/grouped_gemm_quant.cu` 新增 `block_m == 1` 的 AWQ decode GEMV
    kernel（每 block 一个 assignment 行 × 64 通道 tile，8 warps；warp 内 4 个连续 k 行 × 8 个 AWQ
    word 形成 4 个满载 32B sector 的访存，每 lane 8 个 int32 累加器，组内 shuffle 归约后按 scale
    累加到 fp32，块末共享内存归约），K%16==0/对齐时启用；单测与 Tensor Core 参考最大误差 ~1.5e-4，
    gate_up 21–22 µs、down 11 µs（约 400–420 GB/s），真实模型 decode 该项 2.37 → ~1.3 ms/tok。
  - `linear_w8a8`：M==1 的 dp4a GEMV 循环按 4 个 16B 向量预取展开（每条 lane 同时挂 12 个 uint4
    load 覆盖 HBM 延迟），独立流式基准 8192×2048 约 627 → 660–680 GB/s、lm_head 约 807 → 820–840 GB/s。
  - cache fill 带宽核对：kernel 直接读 pinned host 受平台 UVA 读带宽限制，约 9–10 GB/s（同尺寸
    pinned→GPU `cudaMemcpyAsync` 约 27 GB/s）；调整 grid 为 4 plane 并行、unroll 8、改普通 load 均
    无收益（8.7–9.6 GB/s），故保留原 64 blocks ×256 threads、unroll 4、`__ldcs` 实现。
- 实测（真实 checkpoint，单张 5070 Ti 16GB，torch `cuda:1`，`--expert-cache --preload-ple`）：
  加载约 33.5 s（含 PLE preload；OS 缓存热时约 23 s）、slots 177/256、缓存命中率 94.64%
  （misses/token 14.78）、decode 中位数 10.0 ms/tok、均值 10.04 ms/tok（~99.6 tok/s）、T=33 prompt
  预热后 prefill 约 82 ms、decode graph 捕获约 100 ms、显存 allocated 14.05 GiB / 峰值 14.90 GiB；
  CLI 64 token 端到端 1.55 s（41.26 tok/s，含首 forward 冷启动与 graph 捕获；稳态 decode 约 100 tok/s，
  更长输出端到端接近 80–90 tok/s）。相比 CPU+GPU 混合 MoE（~30 tok/s）约 3 倍。
- 质量与测试：`tests/test_qwen4.py` 的 `test_qwen4_expert_cache_tiny` 用同权重 `dense_quantized=True`
  全 GPU 模型对照 cache 模型，校验 prefill/decode logits 接近、生成 token 一致、cache 元数据与 GPU
  槽位权重逐位一致、参数校验；新增 `test_qwen4_expert_cache_chunked_prefill_tiny`（6 专家 / 4 槽位 /
  top-2，chunk=2，7 token prompt 覆盖多 chunk 与尾部短 chunk）；`tests/test_qwen4.py` 共 9 项。
  dense int8 逐类转换诊断（`_ref/diag_dense_quant2.py`）输出均连贯、logit drift 均值约 0.55，模型
  本身 temp=0 也存在重复倾向（baseline 同样），非量化退化。tinyops 新增 `tests/test_moe_cache.py`
  5 项（LRU 映射 int32/int64、参数校验、pinned host 填充、CUDA Graph capture/replay）、`hc_mix` 新增
  2 个 M=1 fast path shape 参数化、`test_grouped_gemm_w4a8.py` 新增 block_m=1（含 N 非 64 倍数、
  无效专家、per-token scale）用例。

### 20.6 MTP 投机解码（M15）

目标：加载 checkpoint 的 `mtp.*` 权重实现贪心投机解码。checkpoint 的 `text_config.mtp` 为 1 层
full-attention + MoE MTP head（复用主模型 `embed_tokens` 与 `lm_head`），不含 DFlash2/draft 模型权重，
故当前仅实现 MTP（`temperature > 0` 回退普通采样）。

- 配置与权重：`Qwen4Config` 解析 `mtp.num_hidden_layers / layer_types / rope_parameters.rope_theta`；
  `Qwen4ForCausalLM(mtp=True)` 构造 `Qwen4MTP`（`pre_fc_norm_embedding/hidden` 使用 Gemma RMSNorm
  `1+w`、`fc_embedding/fc_hidden` 与 1 层 `Qwen4DecoderLayer(quantized=True, dense_quantized=True)`、
  `head_hc=Qwen4HyperConnection(use_combine=False)`）。loader 加载 29 个非专家 bf16 张量（dense 走
  W8A8 自动量化），并将 256 个 bf16 MTP 专家按 per-channel symmetric int4 AWQ 量化写入
  `Qwen4Experts` 缓冲区（gate/up 分片写 `gate_up_qweight/scales`，down 写 `down_qweight/scales`，
  qzeros 默认 `0x88888888`）；MTP 约 0.48 GiB，`_auto_gpu_experts` 扣减 `mtp_bytes + 256 MiB` 后
  5070 Ti 槽位 177 → 165/256。
- 算法：prefill 后主模型最后层 raw hc_state 按 `(token x_p, 前 token hidden h_{p-1})` 写入 MTP KV
  （cell = token position - 1，prompt 写 tokens[1:]+hidden[:-1] 到 cells 0..n-2），pending_hc 为最后
  hidden；每轮 draft 链（单层 MTP + 主 lm_head，CUDA Graph）提议 k 个 draft，主模型 CUDA Graph 一次
  验证 `[anchor, d1..dk]`（全注意力用 `multi_seq_lens` 逐 query `attention_decode` 读取历史 KV；GDN
  增量 batch 修复 `causal_conv` 需拼接已有 `conv_state` 历史），贪心接受连续匹配 draft 前缀 r，
  emitted = `d1..d_r + next_tok`，keep = r+1（或 EOS 截断）。部分接受时用验证图 `_VerifyRecorder`
  记录的 GDN mixed/q/k/v/a/b 经捕获的 rollback CUDA Graph 恢复 GDN 状态与 PLE conv_state/history；
  全接受跳过 GDN 回滚；接受 draft 的 MTP KV 用主模型 raw hc_state 覆盖，pending_hc 更新为对应
  hidden。`generate(..., mtp_steps=k)` 在非 hybrid、单 CUDA 设备、fresh state 时启用。
- 优化：小 batch 验证（T<=4）`Qwen4Experts._awq_gpu_down` 使用静态 `arange(T*top_k)` assignment
  layout + `block_m=1` GEMV，跳过 `moe_align_block_size` 与 16 行 padding 的 permute/激活/归约；
  verify/draft/rollback 全部 CUDA Graph replay；rollback 0.53 ms（原 eager 2.9 ms）。
- 实测（真实 checkpoint，单张 5070 Ti 16GB，`--expert-cache --preload-ple`，64 token 贪心）：
  `--mtp-steps 1` 端到端 ~95 tok/s（plain ~88–90 tok/s，约 +6–8%；中文低接受率 prompt 可能持平/略慢），
  `--mtp-steps 2/3` 因验证 batch 带来的专家读取与 cache miss 增加而慢于 steps=1；单 draft 接受率约
  55–88%（平均 ~70%），第二 draft ~15–20%。真实模型 MoE `moe_sum_reduce` 浮点 atomicAdd 在 bf16 下
  接近 logits 会翻转，故真实 greedy token 不保证与 plain 逐位一致；tiny 对照测试逐位一致。
- 测试：`tests/test_qwen4.py` 新增 `test_qwen4_mtp_speculative_tiny`（tiny 模型随机 MTP 权重，
  `mtp_steps=2` 与 plain greedy 生成/状态复用/EOS 对照）与 `test_qwen4_mtp_accept_commit_tiny`
  （合成验证 batch 覆盖 accepted=2/1 的 commit/rollback 状态与后续 logits 逐位一致）；原真实 checkpoint
  smoke 修正为 generate 使用 fresh state（原测试复用已 prefill state 二次 prefill prompt，在 GDN
  修复带历史 conv 后不再成立）；共 11 项通过。

### 20.7 DFlash2 专用 drafter 投机解码（M16）

目标：加载独立的 Qwen4 DFlash2 draft 模型（5 层、hidden 2048、intermediate 6144、16 q / 2 kv heads、
head_dim 128、block_size 8、mask_token_id 248077，target_layer_ids `[19, 23, 27, 31, 35]`）做多 token
贪心投机解码；`--dflash2-path` 指定目录，`--dflash2-bf16` 保留 bf16 draft，`--dflash2-drafts` 指定每轮
draft 数（默认 `min(3, max_drafts)`）。与 `--mtp-steps` 互斥（同时给出报错）。

- 关键 bug 修复（影响所有 GQA decode）：`_FullAttnState.write` 原先用
  `k_cache.view(-1, Hk, D)[positions] = k` 写 KV，而缓存实际布局为
  `(num_blocks, Hk, block_size, D)`，在 `num_kv_heads > 1` 时把 token 维错误地按 `(block, head)` 展平，
  真实模型（Hk=2）decode/verify 读到错位 KV，投机接受率异常低；tiny 测试此前 Hk=1 掩盖了该问题。现改为
  显式 `rows = ((block * Hk + kv_head) * block_size + slot)` 的 `index_copy_`，并新增
  `test_qwen4_tiny_gqa_cached_decode_matches_prefill`（tiny GQA 随机权重，prefill 与带缓存逐 token decode
  max diff < 5e-3）防回归。
- 语义（与 seppia/SGLang 对齐并验证）：主模型在 target layer L+1 的 `attn_hc.mix` 输出（注意力实际输入
  `mixed`）作为 context tap，5 层 tap 拼接后经 draft `fc` → `hidden_norm` → k/v 投影 → k RMSNorm +
  NeoX RoPE 写入 draft KV；draft block `[anchor, mask...]` 经 grouped conv（taps=2、group_size=16，
  delta 布局 `[row, side, tap, group]`）+ GQA causal attention（sliding window 2048）+ SwiGLU MLP，
  取 `pred_hidden=h[1:1+k]` 经主模型 `lm_head` 取 top-16 unary，selector 用 predecessor/successor
  codebook 选 token。权重默认 on-the-fly 量化为 W8A8（draft 线性层 int8 `weight_q/weight_scale`，codebook
  int8），draft 约 0.3–0.5 GiB；与 MTP 类似，真实模型 greedy 输出不保证与 plain 逐位一致。
- Runner 集成：`_Qwen4SpecRunner` 支持 `dflash2` 模式，验证 batch 长度 m=drafts+1（CUDA Graph），draft
  forward graph、commit/rollback graph 全部 replay；接受 r 个 draft 后主状态回滚到 `old_pos + r + 1`，
  将 `taps_buf[:keep]` 提交到 draft KV 的 `old_pos..old_pos+keep-1`，下一 anchor 为 `next_tok`；`close()`
  释放全部 graph。`model.generate(..., dflash2_drafts=...)` 与 CLI 参数贯通，`--preload-ple`/`--expert-cache`
  为真实运行必需。
- 优化：selector 从 16×16 全转移矩阵 Viterbi 改为沿已选 token 贪心（数学等价，计算量约降 16 倍）；
  draft q/k norm 后与 commit k 改用单次融合 `tinyops.apply_rope`；grouped conv tap shift 用
  `torch.cat([zeros, blocks[:batch-tap]])` 替代 `zeros_like + 切片赋值`；默认 drafts 由 7 调为 3（k=4
  实测 117.9 慢于 k=3 的 118.1，k 增大带来 verify batch 专家读取/缓存 miss 与 dense 开销上升）。
  曾尝试基于置信度的自适应 draft + 多 tier verify graph，实测自动 117.2 tok/s 慢于固定 k=3 的 124.5 tok/s
  且 capture 增至 0.5–1 s、显存余量降至 395 MB，已完整撤回，保持固定 drafts + 单 verify graph。
- 实测（单张 5070 Ti 16GB，`--expert-cache --preload-ple`，EOS 停止，5 prompts，96 token 上限）：
  k=3 汇总 tok/round=2.57、decode ~118–125 tok/s（code/英文 prompt 约 140–144 tok/s，中文长答约 95 tok/s）；
  稳态 warm-cache verify graph m=1/3/5/8 = 8.40/12.02/14.25/15.96 ms，draft graph ~1.9 ms，commit
  ~0.6–0.8 ms，sync_ple ~1.5 ms；真实 verify 因专家 cache miss 约 18–21 ms/round，cache hit 率 88–91%、
  misses 约 123–187/round（约 3–5/layer/round，`moe_cache_fill` 从 pinned host 读专家受 PCIe 带宽限制，
  约 3–8 ms/round）。端到端 `model.generate`（每新 state 含 graph capture 约 230–330 ms）对比：plain 77.7 tok/s
  （q2 80.1），DFlash2 k=3 76.5 tok/s（q2 95.3，code/中等英文 +9–19%）；中文 prompt 因 draft top-16 覆盖下降
  （实测中文 slot0 命中 51%、top-16 覆盖 73%，英文 66%/92%）接受率较低，端到端可能持平或略慢。专家缓存槽位
  167/256（MTP 165），显存余量约 494 MB。
- 测试：`tests/test_qwen4.py` 新增 `test_qwen4_dflash2_speculative_tiny` 与
  `test_qwen4_dflash2_accept_commit_tiny`（tiny 随机 DFlash2 权重，验证 k=3 greedy 与 plain 逐位一致、
  部分接受/全接受/EOS 后状态与 logits 一致）及 GQA cached decode 对照；`pytest tests/test_qwen4.py -q`
  共 14 项通过；`ruff check tinyinfer examples tests` 与 `compileall` 通过。

### 20.8 DFlash2 性能优化（M17）

围绕瓶颈实测（真实 verify 因专家 cache miss 18–21 ms/round、host PLE gather ~1 ms/round、GPU 显存仅余
~0.5 GB 导致槽位受限）做了以下优化，均保持 greedy 正确性与 tiny 测试：

- **embedding 表 host 卸载（仅 DFlash2 + expert_cache 单卡）**：`embed_tokens`（248320×2048 bf16 ≈
  1.02 GB）放 CPU RAM，GPU 侧省出约 1 GiB 用于专家缓存；`_auto_gpu_experts` 在 `embed_on_host` 时扣除该
  体积，槽位由 167/256 提升到 **183/256**（runner 后余量仍 ~527 MB）。图捕获路径（plain decode graph、
  spec verify graph、DFlash2 draft graph）改为从 host 预填小 staging buffer：`_Qwen4DecodeGraph.step` 在
  replay 前填 1 行 embedding；`_Qwen4SpecRunner._round` 填 m 行；DFlash2 新增
  `forward_block(..., embed_buf=...)`，mask 行在 runner 初始化时预填、anchor 行每轮填；eager prefill/采样
  走 `embed_tokens.index_select`。新增 `test_qwen4_dflash2_host_embed_tiny` 覆盖 plain/spec 逐位一致。
- **热专家初始种子**：用混合中英文/code/math 语料 + 8 条生成续写（约 11k routing 事件/layer）统计
  per-layer 专家热度排序，保存为 `tinyinfer/models/qwen4_hot_experts.json`（校验模型元信息不匹配时自动
  忽略）；`Qwen4Experts` cache 分支支持 `hot_experts` 初始槽位映射，loader 按 `hot_slot_of` 把对应专家
  拷入初始 GPU 槽位（不再固定 0..S-1）。该表在 S=183 的平均静态覆盖率 96.1%。实测 3 个 prompt 64 token：
  hit 率 **95.2%/95.0%/98.1%**，misses/round **42.5/55.3/18.9**（优化前 88–91%、123–187）。
- **PLE host gather**：`NgramHostTable.gather` 改为按 shard 排序后连续切片读取 int8 行与 scale，再一次性
  向量化 dequant（与旧实现逐位相等）；spec `_round` 在 draft graph replay 后、等待 draft token 的
  GPU 空闲窗口内先算 anchor token 的 PLE gather，draft 返回后再算剩余 m-1 个位置，隐藏部分 host gather；
  verify graph 内融合 `argmax` 写入 `pred_buf`，省去每轮额外 argmax launch。
- **负结果记录（已测不采用）**：dense W4A8（含 lm_head）反而更慢且 logits 偏差明显（`linear_w4a8` 在
  M=1..8 比 `linear_w8a8` 慢；lm_head M=4 0.90 ms vs 0.62 ms；`verify_warm` 13.69→15.06 ms，含 lm_head
  也 14.51 ms）；MoE T=4 用 `block_m=16` grouped 路径比 block_m=1 GEMV 慢（eager 7.79 vs 5.90 ms）；
  torch 实现 mHC mix/combine_norm 比 tinyops 融合 kernel 慢约 2 倍；PLE 整表 21.5 GB 拷入 RAM 仅
  0.49→0.36 ms/次，不值得 21.5 GB 内存与加载时间；per-layer 非均匀槽位分配仅把静态覆盖率
  96.13%→96.48%，未采用。
- 新实测（同 20.7 环境）：`bench_dflash2_real.py` k=3 **124.7 tok/s**（402 tok/160 rounds，2.51
  tok/round；q2 148.9 tok/s），k=4 **128.6 tok/s**（357 tok/124 rounds，2.88 tok/round）；端到端
  `bench_plain_vs_spec.py` plain 81.4 tok/s、DFlash2 86.4 tok/s（优化前 76.5）；真实 CLI 单 prompt
  64 token 生成 `elapsed=1.15 s / 55.7 tok/s`（优化前 1.36 s / 47.1 tok/s），`expert cache: 183/256`、
  allocated 13.94 GiB / peak 14.05 GiB。真实 greedy 输出仍受 MoE atomicAdd 影响，单次 benchmark 的
  q0 输出长度/tok/round 有跨运行波动，总体以 hit 率与 round 时间为主指标。
- 测试：新增 `test_qwen4_dflash2_host_embed_tiny`；`pytest tests/test_qwen4.py -q` **15 passed**；
  `ruff check tinyinfer examples tests` 与 `compileall` 通过。

### 20.9 低风险优化 + tinyops 融合 kernel（M18）

在 §20.8 基础上做了两部分：verify 图/host 侧低风险优化，以及放开 tinyops 内核权限后的 mHC/MoE/GDN
热点 kernel 优化（均保持 greedy 语义与 tiny 测试一致）。

**tinyinfer 低风险优化**

- **verify 图按 PLE 层切两段**：当 PLE 表在 host（`--preload-ple` 且首 PLE 层 layer_id > 0，本模型为
  layer 1）时，捕获 `verify_pre_graph`（snapshot + embedding + layer 0）与 `verify_post_graph`
  （layer 1..39 + mixer + lm_head + argmax），`_round` 先 replay pre，再在 pre 的 GPU 执行期间做剩余
  m-1 个 token 的 host PLE gather/H2D（`_fill_ple_buffers`），然后 replay post；非 host PLE 路径仍用
  单 `verify_graph`（tiny 测试不变）。pre GPU 约 0.47 ms 与 host gather 重叠。
- **recorder/snapshot 拷贝批量化**：`_VerifyRecorder` 改为在每段图末尾按字段 `torch._foreach_copy_`
  一次拷贝全部 GDN 层的 mixed/q/k/v/a/b 与 PLE hidden（180 个 copy 节点 → 7 个 foreach 节点/轮）；
  `_snapshot_gpu` 按 conv_state/recurrent/PLE conv 分组 foreach（61 → 3 节点）；rollback 内全量状态恢复
  与 conv tail 回填也改为按层批量 foreach（保留 `mixed[keep-keep_cols:keep]` 精确语义，修复了 `[-keep_cols:]`
  会取到未接受行的问题）。verify 图内 foreach 相关 GPU 时间约 0.14 ms。
- **多 token attention decode 合并**：`_FullAttnState.ensure_batch_table(m)` 生成 m 行相同的 identity
  block_table，`Qwen4Attention.forward` 的 `multi_seq_lens` 分支由逐 token 循环 `attention_decode` 改为
  一次 batch=m 调用（40 次 decode + reduce → 10 次）；`AttentionDecode` 0.29 ms → 0.06 ms/verify。
- **DFlash2 draft 小算子**：`_grouped_conv` 用 `addcmul_` 替代 `zeros+cat+mul+add`，`_conv_add_norm` 让
  conv 输出保持 fp32 直接与 residual 相加（省 10 次 cast）；`DFlash2Linear.forward_quantized` 让 q/k/v
  共享一次 `quantize_per_token`、gate/up 共享一次（每层 5 → 2 次量化，共省 15 次 kernel）；
  `output_multiplier==1` 且无 softcap 时 topk 直接在 bf16 logits 上做，只对选中的 top-k 值转 fp32。
  warm draft 1.74 ms → 1.61–1.65 ms。
- **首轮捕获开销**：verify/draft warmup 3→1 次、rollback warmup 2→1 次；新 runner 捕获 92–96 ms
  （首次进程含 CUDA 模块加载约 0.5 s）。

**tinyops kernel 优化**

- **mHC `hc_mix`（`hc_mix.cu`）**：`HcMixUpKernel` 模板化 `BN`，M≤16 用 BN=32（块数 32→64）；再把 hc
  个 group 拆到 `grid.z`（64×4=256 blocks，按 group 写 fp32 partial），新增 `HcMixUpReduceKernel` 按
  group 顺序归约并乘 `1/hc`（与寄存器累加顺序一致，逐位等价）。`hc_mix` 单次 GPU 时间
  ~26.6 µs → 11.0 µs（Up 1.62 → 0.56 ms/verify，Down 0.67 → 0.60 ms）。
- **mHC combine（`hc_combine.cu`）**：由「一行一个 block（rows=4，4 SM）」改为「(row, branch) 一个
  block」`grid(rows, hc)`（16 blocks），gate dot 求和顺序不变；`hc_combine` + `hc_combine_norm`
  0.71 ms → 0.21–0.27 ms/verify。
- **GDN causal conv（`causal_conv.cu`）**：`CausalConvKernel` 增加 `grid.y` 通道分块（每块
  kThreads 通道，channels=8192 时 32 块/行），verify T=4 时 4 blocks → 224 blocks；单次 22 µs →
  1.8 µs，verify 内 0.67 ms → 0.06 ms。
- **线性层（`linear.cu` / `linear_w8a8.cu`）**：`linear.cu` 新增 `LinearTinyNKernel`（N≤64 且 K≥512 时
  每个输出行一个 128-thread block，覆盖 GDN b/a 投影 N=32），`LinearTinyM` 0.47 ms → 0.17–0.23 ms/verify；
  `LinearW8A8GemvKernel` 对 kMaxM>1（verify M=4）也加入 2× 预取展开（原只有 M=1 有 4× 展开），
  `LinearW8A8Gemv` 3.09 ms → 2.86 ms/verify。
- **GDN in_proj qkv/z 与 b/a 合并（`qwen4.py` + `fused_qwen4.cu`）**：`Qwen4GDN` 用
  `in_proj_qkvz`（W8A8，`conv_dim+value_dim` 行）和 `in_proj_ba`（bf16，`2*num_v_heads` 行）两个
  线性层替代原 4 个；加载时按 `fused_qkvzba_split_reshape_cat` 的 per-qk-head 交错布局把 checkpoint
  的 `in_proj_qkv/z/b/a` 行 scatter 进合并权重（`Qwen4Linear.load_weight_scatter`，逐行量化结果不变），
  forward 用一次 `fused_qkvzba_split_reshape_cat` 输出连续的 mixed/z/b/a。每 GDN 层 kernel 数
  6（2 quantize + 2 W8A8 + 2 TinyN）→ 4（1 quantize + 1 W8A8 + 1 TinyN + 1 split）。
  该 split kernel 原为单 token 一 block 的标量拷贝（T=4 时 30 µs/次、0.90 ms/verify），新增
  `QkvzbaVecKernel`：按 16 字节向量（`16/sizeof(T)` 元素，bf16=8、fp32=4）拷贝并按 `(token, 128 向量
  块)` 二维 grid 展开（T=4 时 48 blocks），实测降到 <3 µs/次（<0.09 ms/verify）。
  verify 内 `QuantizeRowVec` 0.28 → 0.24 ms、`LinearTinyN` 0.17–0.23 → 0.09 ms、`LinearW8A8Gemv`
  2.86 → 2.82 ms。

**实测（5070 Ti，`--expert-cache --preload-ple`，同一环境）**

- warm verify graph（pre+post）**11.18–11.86 ms**（优化前 14.06 ms，约 −16–20%；GDN in_proj 合并后
  最佳 11.18 ms）；warm draft **1.50–1.65 ms**（原 1.74 ms）；verify 内 top kernel：
  GroupedGemmW4A8Gemv ~2.7–2.9 ms、LinearW8A8Gemv ~2.8 ms（两者均受 1.8–1.9 GB 权重读带宽限制，约
  640–660 GB/s）、MoE cache Fill warm 0.3–1.2 ms（真实轮次 PCIe 约 24 GB/s 受限）、mHC 合计
  ~1.6 ms、GDN recurrent ~0.32 ms。
- `diag_round2.py` 真实 `_round+_commit` **20.8–21.4 ms/round**（优化前 ~25 ms）；含 cache miss 的
  verify_sync 16.7–16.9 ms（原 20.0 ms）。
- `bench_dflash2_real.py`（5 prompts，96 token 上限，greedy 输出受 MoE atomicAdd 影响跨运行有波动）：
  k=3 **135.1–144.8 tok/s**（2.50–2.78 tok/round）、k=4 **130.5–134.8 tok/s**（2.68–2.83
  tok/round）；优化前同日 k=3 121.3 / k=4 120.6 tok/s（上一轮 124.7/128.6）。
- 真实 CLI 单 prompt 64 token：`elapsed=1.12 s / 56.92 tok/s`，`expert cache: 183/256`，
  allocated 13.94 GiB / peak 14.05 GiB。
- 测试：tinyops 相关 `test_hc_mix.py`（99）、`test_hc_combine.py`、`test_causal_conv*.py`、
  `test_linear.py`、`test_linear_w8a8.py`（82）、`test_attention_decode.py`、`test_fused_qwen4.py`
  （110）全部通过；tinyinfer `pytest tests/test_qwen4.py tests/test_weights.py tests/test_quantization.py -q`
  **27 passed**；`ruff check tinyinfer tests` 与 `compileall` 通过。（注：`QkvzbaVecKernel` 最初按固定
  8 元素向量实现，fp32 路径会只拷一半元素并产生未初始化数据，导致 tiny float 测试出现
  `cudaErrorIllegalAddress`；已改为 `16/sizeof(T)` 元素向量并对 fp32/bf16 与参考逐位校验。）
- 后续仍可挖的空间：MoE `grouped_gemm_w4a8` 用 128-bit 权重读取（当前 4B/lane）冲击 ~0.5 ms；
  `HcMixDown` split=64 的 partial 写入与 reduce 可调优；MoE cache 槽位受 16 GB 显存限制，
  misses/round 仍决定真实轮次波动。

### 20.10 双卡 DFlash2 投机解码（verify/rollback 跨卡拆分）

在 §20.8–20.9 的单卡 `--expert-cache` DFlash2 基础上，把 `_Qwen4SpecRunner` 从单设备推广到双卡按层切分
（3080 Ti 12GB `cuda:0` 16 层 + 5070 Ti 16GB `cuda:1` 24 层），并新增 `--dense-quantized` CLI 开关
（双卡非 expert-cache 路径把 dense 线性层加载时转 W8A8 int8）。

- **verify 图按设备分段**：`_Qwen4SpecRunner` 构造 `layer_groups`（连续设备层组）与 `stages`（每设备组
  一个图段，另在首个 host PLE 层前再切一段使 PLE host gather 与 pre 图重叠），每段独立 `CUDAGraph`
  捕获于该设备专用 stream；跨卡 hidden 用 `hidden_in[device]` staging + CUDA event（`stream.wait_event`
  后 `copy_`）在 host 循环中传递，不在 graph 内做跨卡拷贝；`pos_buf` / `multi_seq_lens` /
  `_arange_m` 按设备各一份；`_snapshot_gpu`、`_VerifyRecorder.flush`、`_run_rollback_ops` 的
  `torch._foreach_copy_` 全部按设备分组（`_foreach_copy_` 要求同设备）。
- **draft / commit / lm_head 在最后一张卡**：`embed_tokens` 在首卡时用 `draft_emb_buf`（末卡）承接
  block 嵌入（首卡 mask 行初始化 + 每轮跨卡 copy anchor 行）；tap 捕获层若不在 draft 卡则写本地
  `remote_taps` 并在 verify 后拷入 `taps_buf`（当前 16/24 切分下 capture 层 `[20,24,28,32,36]` 全在
  cuda:1，无 remote tap；tiny 2/2 切分覆盖该路径）；rollback 图按 `keep` × 设备分别捕获，回放时两卡
  可并行；`_commit` 的 attn `seq_lens` fill / MTP `kv_only` 等 eager 操作在对应设备 stream 上执行以保持
  与 graph 回放的顺序。MTP 仍限单设备。
- **`--dense-quantized`**：双卡非 expert-cache 路径原本 dense 为 bf16（单 token ~5 GB 权重读，47 tok/s
  端到端）；转 W8A8 后普通双卡 decode 稳态中位数 **9.08 ms/token（~110 tok/s）**，显存
  7.86 / 10.82 GiB（`_ref/bench_dual_gpu.py`）。
- **实测（双卡 + `--dense-quantized --preload-ple`，k=3，`_ref/diag_dual_spec.py`）**：
  `_round+_commit` **15.15–15.44 ms/round**（单卡 expert-cache 同脚本 21.39 ms/round，约 −28%）；
  2.38–3.50 tok/round → **~157–227 tok/s**（code prompt 接受率高时 226.7 tok/s；greedy 输出受 MoE
  atomicAdd 影响跨运行波动，plain vs spec 不保证逐位一致）；verify 主体（stage 0 后两段）11.3–11.5 ms、
  draft+ids ~0.3 ms、PLE fill ~0.7–0.8 ms、commit ~0.5–0.6 ms、runner 捕获 ~90–96 ms；显存
  allocated 7.88 / 11.24 GiB、峰值 8.05 / 11.41 GiB。真实 CLI 128 token 端到端 1.80 s / 78 token
  （43.3 tok/s，含双卡 prefill ~0.63 s 与捕获 ~0.1 s）。
- **测试**：新增 `test_qwen4_dflash2_multidevice_tiny`（2 卡 tiny 模型 2/2 层切分，覆盖 remote tap、
  跨卡 hidden、rollback/commit，spec 与 plain greedy 逐位一致）；原 `test_qwen4.py` 全套通过。

## 21. Z-Image-Turbo 图像生成支持（M19）

目标：在 tinyinfer 内实现 Z-Image / Z-Image-Turbo 文生图（Qwen3-4B 文本塔 + S3-DiT + Flux 16 通道 VAE 解码），
复用现有 `LinearBase` / W8A8 与 `/v1/images/generations` 服务约定，并支持可选的 CFG 分支与 `steps` 参数覆盖。
文本塔默认 W8A8；Turbo 默认 `guidance_scale=0`（无 CFG），需要时可开启 CFG（`negative_prompt` +
`cfg_normalization` / `cfg_truncation`）。

本地 checkpoint：ModelScope / HF `Tongyi-MAI/Z-Image-Turbo`（raw 32.85 GB：`transformer/` fp32 分片 24.6 GB、
`text_encoder/` Qwen3-4B 8.0 GB、`vae/` 0.16 GB、`tokenizer/`、`scheduler/` 与各 `config.json`），W8A8 转换后位于
`D:\models\Z-Image-Turbo-tinyinfer-w8a8`（9.9 GB）。参考实现为 diffusers 的 `ZImagePipeline` /
`ZImageTransformer2DModel` / `AutoencoderKL` 与 transformers 的 `Qwen3Model`（仅开发期对照，非 tinyinfer 依赖）。

### 21.1 模型（`z_image.py` / `flux_vae.py` / `qwen3.py` 的 `Qwen3TextModel`）

| 模块 | 计算 | 算子 |
|---|---|---|
| `Qwen3TextModel` 35 层 | Qwen3-4B 文本塔（hidden 2560、32/8 头 GQA、head_dim 128、intermediate 9728、RoPE θ=1e6、q/k RMSNorm、SwiGLU）；Z-Image 取 `hidden_states[-2]`（transformers 5.17 下即第 34 层输出，跳过第 35 层与 final RMSNorm），转换时丢弃 `layers.35` 与 `norm`，模型返回末层输出（无 final norm） | `Embedding`、`RMSNorm`、`LinearBase`、`apply_rope` + `attention_prefill`（ragged cu_seqlens 因果） |
| `ZImageTransformer` | S3-DiT：dim 3840、30 头 × 128、30 主层 + 2 `noise_refiner`（adaLN 调制）+ 2 `context_refiner`（无调制）、FFN 10240 SwiGLU、`cap_feat_dim` 2560、`in_channels` 16、patch 2×2、`t_scale` 1000、qk RMSNorm eps 1e-5；3 轴 RoPE（`rope_theta` 256、`axes_dims` [32,48,48]、`axes_lens` [1536,512,512]，交错成对展开，fp32 旋转）；`t_embedder` 256→1024→256 带 bias；`cap_embedder` = RMSNorm + Linear；`all_x_embedder.2-1` / `all_final_layer.2-1`；最终层 LayerNorm(eps 1e-6, 无 affine) × `(1 + adaLN(silu(temb)))` → Linear → unpatchify | `RMSNorm`、`LinearBase`、`attention_prefill`（非因果）、`silu` |
| `FluxVAEDecoder` | Flux 16 通道 VAE 解码器（`decoder.*`）：conv_in → mid（2 ResNet + 单头 512 维空间 SDPA + ResNet）→ 4 个 up block（各 3 个 ResNet，前 3 个最近邻 2× 上采样 + 3×3 conv，第 1 个 ResNet 带 1×1 shortcut）→ GroupNorm(32, eps 1e-6) + SiLU + conv_out；`scaling_factor` 0.3611、`shift_factor` 0.1159，bf16 无 upcast | Conv、GroupNorm、SDPA、SiLU |

要点：

- 张量名与 diffusers checkpoint 完全一致；`load_weights` 严格全量加载（含 int8 层 `weight_scale` 检查）；
- **padding 语义**：图像与文本 token 数都补齐到 32 的倍数（`SEQ_MULTI_OF=32`），batch=1 时 diffusers 不构造
  attention mask，pad token 留在 attention 序列中并影响真实 token，因此实现保留 pad：caption pad 用
  `cap_pad_token`，RoPE 位置为 `(cap_len+1..cap_padded_len, 0, 0)`；image pad 用 `x_pad_token`，位置 `(0,0,0)`；
  真实图像 token 的 frame 位置为 `cap_padded_len + 1`，(h, w) 网格行优先；统一序列顺序 `[x_padded, cap_padded]`，
  final layer 只作用于前 `x_tokens` 行；unpatchify 在 `(F_t=1, H_t, W_t, 1, pH, pW, C)` 视图上
  permute `(6,0,3,1,4,2,5)`；
- **W8A8**：DiT 276 个线性层中 273 个量化（`t_embedder.*` / `cap_embedder.*` 共 3 个按 diffusers
  precision-sensitive 标记保持 bf16，`KEEP_FP_PREFIXES`）；文本塔 245 个线性层全部量化，`embed_tokens` 保持 bf16；
  VAE 保持 bf16；`--quantize` 默认 `w8a8`（`--quantize none` 可转换 bf16，但约 20 GiB 放不进 12 / 16 GiB 卡）；
- `tools/convert_z_image_checkpoint.py` 输出 `transformer/model.safetensors`、`text_encoder/model.safetensors`、
  `vae/model.safetensors`、`tokenizer/`、`config.json`（`model_type=z_image`、`vae_scale_factor=8`、
  `latent_channels=16`、`num_inference_steps=8`、`guidance_scale=0.0`、`shift=3.0`、`max_sequence_length=512`、
  `quantization`、三个子模型配置）；真实 checkpoint 转换耗时：transformer 133.6 s（521 张量）、
  text_encoder 67.7 s（386 张量）、vae 0.1 s（138 张量）。

### 21.2 管线（`tinyinfer/image/z_image_synthesizer.py`）

- 提示词模板 `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`，Qwen2 BPE tokenizer
  （`tokenizers.Tokenizer.from_file`，`add_special_tokens=False`），截断到 512 token，不 padding；
- 初始噪声 `randn((1, 16, H/8, W/8), generator=CPU, dtype=fp32)`；宽高向下取整到 `vae_scale_factor * patch_size = 16`
  的倍数；
- FlowMatch Euler（静态 shift 3.0）：`sigmas = linspace(1, 1/n, n)` → `3s/(1+2s)` → 追加终止 0；
  `t = sigma * 1000`，DiT 输入 `t_in = (1000 - t) / 1000`（模型内部乘 `t_scale=1000`）；
  `latents = latents + (sigma_next - sigma) * (-pred)`（fp32 累加）；
- 可选 CFG 分支（`guidance_scale > 0`）：`pred = pos + g * (pos - neg)`；`cfg_normalization > 0` 时把
  `||pred||`（全局向量范数）裁剪到 `cfg_norm * ||pos||`；`cfg_truncation <= 1` 时当 `t_norm = t_in > cfg_truncation`
  的早期步关闭 CFG（只算 pos）；`negative_prompt` 经同一模板编码；默认 `guidance_scale = 0`（Turbo，单次前向）；
- 解码：`latents / 0.3611 + 0.1159` → VAE decode（bf16）→ `(x / 2 + 0.5).clamp(0, 1)` → 四舍五入 uint8 → PIL RGB；
- 显存策略：W8A8 下文本塔 4.0 GiB、DiT 5.8 GiB、VAE 0.09 GiB；`offload=True`（默认）时文本塔与 DiT 常驻 CPU
  内存、按阶段搬上 GPU，VAE 常驻显存；`_check_memory` 校验 `max(文本塔, DiT) + VAE <= 0.9 × 显存`；
  预量化 checkpoint 由 `config.json` 的 `quantization` 自动识别，`quantization="w8a8"` 也可现场量化浮点 checkpoint；
- `generate(prompt, height=1024, width=1024, seed=None, num_images=1, steps=None, guidance_scale=None,
  negative_prompt=None, cfg_normalization=None, cfg_truncation=None, latents=None)` 返回 `list[PIL.Image]`（RGB），
  第 i 张使用 `seed + i`；`steps` 覆盖默认步数（`<= 0` 报 ValueError）；`encode_prompt` / `sample_latents` /
  `decode_latents` 可分段调用。

### 21.3 服务端与 GUI

- `POST /v1/images/generations` 新增 `steps: int | None` 扩展字段（覆盖默认去噪步数，Z-Image 默认 8；
  Qwen-Image 固定 8 步，传入其他值返回 400）；空 prompt / 非法 size / 非法格式 / `n` 越界 / `steps <= 0` 返回 400；
- `examples/run_image_server.py` 按 `config.json` 的 `model_type` 自动选择 `ZImageSynthesizer` /
  `QwenImageSynthesizer`，新增 `--steps`（Qwen-Image 传入时报错退出）；其余参数（`--no-offload`、
  `--no-kv-cache`、`--quantization`、`--seed` 等）沿用；
- GUI：图像任务更名「图像生成」，默认路径 `D:/models/Z-Image-Turbo-tinyinfer-w8a8`，`load_model` 按
  `model_type` 分发；新增高级字段 `steps`（默认去噪步数，留空用模型默认）与页面「去噪步数」输入框；
  `local_image` 传递 `steps`，`remote_image` 仅在 `steps` 非空时写入请求体。

### 21.4 验证结果（真实 checkpoint）

- tiny 模型（fp32 CPU）与官方实现逐元素对照：DiT 与 diffusers `ZImageTransformer2DModel` 最大误差 3e-6
  （cap 5 / 40、含 padding 与 3 轴 RoPE）；文本塔 2 层与 transformers `Qwen3Model` 的 `hidden_states[-2]`
  最大误差 7e-8；VAE 解码器与 diffusers `AutoencoderKL` 最大误差 0.0；
- 真实 checkpoint：VAE fp32 解码与 diffusers 余弦 > 0.99999、最大误差 < 5e-3；文本塔 2 层 fp32 切片与
  transformers 3 层模型 `hidden_states[-2]` 余弦 > 0.99999、最大误差 < 5e-3；DiT 2 主层 + 1 noise/context
  refiner fp32 切片与 diffusers 逐元素误差 < 2e-4（含 cap padding 与 image padding）；全量 W8A8 checkpoint
  严格加载（DiT 273 + 文本塔 245 个量化线性层）；
- 端到端（1024×1024、8 步、seed 42、prompt "A red apple on a wooden table, studio photo"）：提示词嵌入与
  diffusers bf16 参考余弦 0.985，最终 latents 余弦 0.991，解码图像像素余弦 0.998（平均绝对差 0.023）；
- 可选 CFG（256×256、4 步、seed 7、g=2.0、`cfg_normalization=1.0`、`cfg_truncation=0.6`）与 diffusers bf16
  参考 latents 余弦 0.974；全模型 W8A8 随机高斯 caption 输入与 bf16 余弦 0.968（真实提示词下 latents 0.991）；
- 生成图人工检查为干净写实的红苹果照片，W8A8 输出与 diffusers 参考图几乎一致。

### 21.5 性能（RTX 3080 Ti 12GB，W8A8，8 步，offload，2 次取最优）

| 分辨率 | 总耗时 | 文本编码 | 去噪 | VAE 解码 | 峰值显存 |
|---|---|---|---|---|---|
| 512×512 | 7.47 s | 2.71 s | 4.71 s | 0.06 s | 6.37 GiB |
| 1024×1024 | 10.95 s | 2.58 s | 8.12 s | 0.25 s | 6.37 GiB |

- 加载 2.6 s，加载后仅 VAE 常驻显存 0.10 GiB；峰值 6.37 GiB 出现在 DiT 阶段（5.8 GiB 权重 + 激活）；
  阶段换入/换出使文本编码包含 4.0 GiB 权重 H2D 拷贝（约 2.6 s）；
- 可选 CFG（512×512、g=2.0）去噪 5.67 s（相对无 CFG 4.71 s 约 +20%，每步多一次 DiT 前向），峰值显存不变；
- 测试：`tests/test_z_image.py` 15 项（tiny DiT / 文本塔 / VAE 与 diffusers、transformers 对照、W8A8 现场
  量化与预量化加载、转换器、合成器（含 steps / CFG 与 diffusers 参考循环对照）、HTTP 服务；真实 checkpoint
  的 VAE / 文本塔 / DiT 切片 / 全量加载 / W8A8 精度 / 合成器与服务），`tests/test_gui.py` 新增 1 项
  （图像 `steps` 本地与远程转发），`tests/test_qwen_image.py`、`tests/test_gui.py` 回归通过。
