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
- MTP / 投机解码、量化、LoRA、embedding 接口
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
│   ├── server/
│   │   ├── engine.py        # 后台调度线程 + 请求队列 + 流式输出事件
│   │   ├── tokenizer.py     # HF AutoTokenizer + chat template + 增量 detokenize
│   │   └── http.py          # FastAPI / uvicorn 接口
│   └── utils/
│       └── weights.py       # safetensors 流式加载、stacked 映射、mmap
├── tests/
├── benchmark/
└── examples/run_server.py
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

## 11. 数值与正确性注意点

- GDN recurrent kernel 与 HF 的 chunked 算法数学等价但累加顺序不同，fp32 状态允许小幅差异，验收以 logits 容差 + 贪心 token 一致为准
- `rmsnorm_silu_mul` 在 fp32 下计算后单次舍入，HF 是 `weight * norm(x).to(bf16) * silu(gate.float())`，可能有 1 ulp 差异
- q/gate 拆分得到的是 strided view，喂给 `gemma_rmsnorm` / `apply_rope` 前需 `.contiguous()`
- `apply_rope` 的 cos/sin 必须是半重复布局 `cat(freqs, freqs)`，与 HF `recomposition_frequencies` 一致
- `attention_gdn` 的 state 形状为 `(HV, D_v, D_k)`（value 维在前），与 tinyops 文档保持一致
