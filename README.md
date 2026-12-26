# tinyinfer

一个小型推理框架（仅服务端），参考 SGLang 的模块划分但大幅裁剪：支持 **Qwen3.5-4B** 文本模型（24 层 GatedDeltaNet + 8 层 Full Attention）与 **pi0.5 VLA**（SigLIP + 双专家 Gemma + flow matching），全部算子来自同目录的 [tinyops](../tinyops)。

## 特性

- **Qwen3.5-4B 推理**：混合 GDN / Full Attention 架构，dense SwiGLU MLP，tied embedding
- **Paged KV Cache**（仅 Full Attention 层）+ **GDN 状态池**（conv state / recurrent state），按槽位复用
- **Continuous batching**：混合 prefill + decode 调度，支持中止、stop 字符串、增量 detokenize
- **OpenAI 兼容 HTTP 服务**：`/health`、`/v1/models`、`/v1/completions`、`/v1/chat/completions`（含 SSE 流式）
- **W8A8 int8 量化**：权重 per-channel 对称 int8 + 激活 per-token 动态 int8，支持现场量化与直接加载预量化 checkpoint
- **pi0.5 VLA**：orbax 权重转换、图像/状态/提示词预处理、流式 RNG、RUABench `ruabench.pi05.v1` 协议服务（`/metadata`、`/infer`、`/reset`）
- **TP / PP 接口**：`ParallelContext`、`CommBackend`（gloo）、分片线性层 / 词表层、`PPProxyTensors`（默认 `tp=pp=1`）

## 环境与安装

- Python ≥ 3.10、PyTorch、CUDA（tinyops 首次调用会编译 CUDA 扩展，需要 nvcc + MSVC）
- 依赖：`torch`、`safetensors`、`transformers`、`fastapi`、`uvicorn`

```bash
pip install -e ../tinyops      # 同级目录的 tinyops（不发布到 PyPI）
pip install -e .
```

## 快速开始

### 1. 启动 Qwen3.5-4B 服务（bf16）

```bash
python examples/run_server.py --model-path D:/models/Qwen3.5-4B --port 8000
```

### 2. W8A8 int8 量化

两种方式，均无需改代码：

```bash
# (a) 现场量化：加载 bf16 权重后就地量化（153 个线性层，含 lm_head），权重 7.83 GiB → 5.11 GiB
python examples/run_server.py --model-path D:/models/Qwen3.5-4B --quantization w8a8

# (b) 预量化 checkpoint（compressed-tensors 格式，config.json 自动识别，无需 --quantization）
python examples/run_server.py --model-path D:/models/Qwen3.5-4B-W8A8
```

预量化 checkpoint 可直接从 ModelScope 下载（如 `hygon/Qwen3.5-4B-Channel-INT8-w8a8`）：

```python
from modelscope import snapshot_download
snapshot_download("hygon/Qwen3.5-4B-Channel-INT8-w8a8", local_dir=r"D:\models\Qwen3.5-4B-W8A8")
```

混合 checkpoint（只量化了部分线性层）也可加载：int8 层直接读入 `weight_q` / `weight_scale`，其余线性层加载后自动补量化。

### 3. 请求示例

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen", "messages": [{"role": "user", "content": "用一句话介绍巴黎。"}], "max_tokens": 64, "temperature": 0}'
```

流式请求加 `"stream": true`（SSE）。常用启动参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model-path` | 必填 | bf16 或预量化 checkpoint 目录 |
| `--device` | `cuda:0` | 推理设备 |
| `--dtype` | `bfloat16` | 权重与激活 dtype |
| `--quantization` | `None` | `w8a8` 现场量化；预量化 checkpoint 自动识别 |
| `--max-running-reqs` | `8` | 最大并发请求数 |
| `--max-num-batched-tokens` | `8192` | 单步最大 token 数（prefill 需一次放下） |
| `--block-size` | `16` | paged KV 块大小 |
| `--kv-cache-mb` | `1024` | KV cache 显存预算（MB） |
| `--max-context-len` | `32768` | 最大上下文长度 |

### 4. pi0.5 策略服务

先用 openpi / jax 环境把 orbax checkpoint 转成单文件 safetensors（见 [docs/plan.md](docs/plan.md) 第 12 节）：

```bash
python tools/convert_pi05_checkpoint.py \
  --checkpoint <orbax params 目录> --assets <含 norm_stats.json 的目录> \
  --tokenizer <paligemma_tokenizer.model> --output D:/work2027/models/pi05-rbench-panda
python examples/run_pi05_server.py --model-path D:/work2027/models/pi05-rbench-panda --port 8780
```

## 测试

```bash
pytest tests -q
```

覆盖：权重加载与合并（`test_weights`）、与 HF 参考的 logits / 贪心 token 对照（`test_forward`，含真实 Qwen3.5-4B）、调度与块分配（`test_scheduler`）、HTTP 端到端（`test_server`）、TP/PP 接口（`test_parallel`）、W8A8 量化与预量化 checkpoint 加载（`test_quantization`）、pi0.5 数值与协议（`test_pi05`）。缺少真实 checkpoint 的测试会自动 `pytest.skip`。

## 实测数据（RTX 3080 Ti 12GB，Qwen3.5-4B）

| 指标 | bf16 | W8A8（现场量化） | W8A8（hygon 预量化） |
|---|---|---|---|
| 权重显存 | 7.83 GiB | 5.11 GiB | 5.11 GiB |
| 加载耗时 | 4.1 s | 4.2 s | 2.9 s |
| decode 中位耗时 | 15.1 ms/tok | 14.1 ms/tok | 14.8 ms/tok |
| 同前缀 16 步 logits 最小余弦 | — | 0.9736（top-1 14/16） | 0.963（top-1 15/16） |

- 预量化 checkpoint 与 `tinyops.quantize_per_channel(bf16 权重)` 逐元素对比：约 92–93% 的 int8 值一致，其余差 1 LSB；
- 现场量化与预量化两者同前缀 logits 最小余弦 0.971（top-1 15/16），误差量级一致；
- 注意：GDN 递推会把 1 LSB 权重差异在个别 decode 步放大（状态更新跨阈值），同一前缀下 logits 最大差可达 ~15 而 argmax 仍一致，详见 [docs/plan.md](docs/plan.md) 13.3 节。

## 目录结构

```
tinyinfer/
├── pyproject.toml
├── docs/plan.md              # 设计、架构事实、各里程碑验收与实测记录
├── tinyinfer/
│   ├── config.py             # ModelConfig + ServerArgs
│   ├── models/               # qwen3_5.py / pi05.py / registry.py
│   ├── layers/               # linear.py（含 W8A8）/ attention.py / linear_attn.py / norm.py / rotary.py
│   ├── cache/                # kv_pool.py / gdn_state_pool.py / scheduler.py
│   ├── executor/             # forward_batch.py / model_runner.py
│   ├── parallel/             # context.py / comm.py / pp.py
│   ├── sampling/             # sampler.py
│   ├── vla/                  # pi05_policy.py（预处理、norm stats、流式 RNG）
│   ├── server/               # engine.py / tokenizer.py / http.py / pi05_http.py
│   └── utils/                # weights.py（safetensors 流式加载）
├── examples/                 # run_server.py / run_pi05_server.py
├── tools/                    # convert_pi05_checkpoint.py / gen_pi05_reference.py
└── tests/
```

## 文档

- [docs/plan.md](docs/plan.md)：范围、Qwen3.5-4B 架构事实、模块划分、里程碑 M0–M6、pi0.5 与 W8A8 细节
- [../tinyops/README.md](../tinyops/README.md)：算子库与每个算子的接口 / 语义

## License

[Apache-2.0](LICENSE) © 2026 yunfei-liu-coding
