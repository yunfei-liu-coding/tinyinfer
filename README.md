# tinyinfer

一个小型推理框架（仅服务端），参考 SGLang 的模块划分但大幅裁剪：支持文本、VLA 与语音模型的推理及 OpenAI 兼容服务，全部算子来自同目录的 [tinyops](../tinyops)。

## 特性

- **文本推理**：paged KV cache + GDN 状态池、continuous batching、CUDA Graph decode、OpenAI 兼容 `/v1/completions`、`/v1/chat/completions`（含 SSE 流式）
- **W8A8 int8 量化**：权重 per-channel + 激活 per-token 动态量化，支持现场量化与直接加载预量化 checkpoint
- **VLA 策略服务**：权重转换、图像/状态/提示词预处理、流式 RNG、RUABench 协议（`/metadata`、`/infer`、`/reset`）
- **语音转写**：增量 KV cache 贪心解码、语言自动检测、转写 / 翻译，OpenAI 兼容 `/v1/audio/transcriptions`（json / text / verbose_json）
- **TP / PP 接口**：`ParallelContext`、`CommBackend`（gloo）、分片线性层 / 词表层、`PPProxyTensors`（默认 `tp=pp=1`）

## 模型支持列表

| 模型 | 精度 | FPS |
|---|---|---|
| Qwen3.5-4B | bf16 | 82 tok/s（decode） |
| Qwen3.5-4B | W8A8 int8 | 130 tok/s（现场量化） |
| pi0.5 VLA | bf16 | 8（125 ms/次） |
| Whisper-large-v3 | bf16 | 22× 实时（3.8 s 音频 0.17 s） |
| Whisper-large-v3 | W8A8 int8 | 12× 实时（3.8 s 音频 0.32 s） |

> FPS 口径：文本为 decode tokens/s，VLA 为每秒推理次数，Whisper 为音频秒/推理秒（实时倍率）；RTX 3080 Ti 12GB 实测（pi0.5 为 5070 Ti 16GB）。

## 环境与安装

Python ≥ 3.10、PyTorch、CUDA（tinyops 首次调用会编译 CUDA 扩展，需要 nvcc + MSVC）；依赖 `torch`、`safetensors`、`transformers`、`fastapi`、`uvicorn`、`numpy`、`python-multipart`。

```bash
pip install -e ../tinyops      # 同级目录的 tinyops（不发布到 PyPI）
pip install -e .
```

## 快速开始

### Qwen3.5-4B 文本服务

```bash
python examples/run_server.py --model-path D:/models/Qwen3.5-4B --port 8000

# W8A8 现场量化（153 个线性层，权重 7.83 → 5.11 GiB）；预量化 checkpoint 自动识别，无需 --quantization
python examples/run_server.py --model-path D:/models/Qwen3.5-4B --quantization w8a8
python examples/run_server.py --model-path D:/models/Qwen3.5-4B-W8A8   # 如 hygon/Qwen3.5-4B-Channel-INT8-w8a8

curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen", "messages": [{"role": "user", "content": "用一句话介绍巴黎。"}], "max_tokens": 64, "temperature": 0}'
```

流式请求加 `"stream": true`（SSE）。decode 默认启用 CUDA Graph（`--no-cuda-graph` 可关闭；CPU 或 `tp/pp > 1` 自动退化 eager）。其他参数：`--device`（`cuda:0`）、`--dtype`（`bfloat16`）、`--max-running-reqs`（8）、`--kv-cache-mb`（1024）、`--max-context-len`（32768）等。

### pi0.5 策略服务

先用 openpi / jax 环境转换 orbax checkpoint（见 [docs/plan.md](docs/plan.md) 第 12 节）：

```bash
python tools/convert_pi05_checkpoint.py \
  --checkpoint <orbax params 目录> --assets <含 norm_stats.json 的目录> \
  --tokenizer <paligemma_tokenizer.model> --output D:/work2027/models/pi05-rbench-panda
python examples/run_pi05_server.py --model-path D:/work2027/models/pi05-rbench-panda --port 8780
```

### Whisper 语音转写服务

下载 `whisper-large-v3`（`model.safetensors` 3.09 GB + tokenizer / preprocessor 配置）：

```python
from modelscope import snapshot_download
snapshot_download(
    "AI-ModelScope/whisper-large-v3",
    local_dir=r"D:\models\whisper-large-v3",
    allow_patterns=[
        "config.json", "generation_config.json", "preprocessor_config.json", "normalizer.json",
        "added_tokens.json", "vocab.json", "merges.txt", "special_tokens_map.json",
        "tokenizer.json", "tokenizer_config.json", "model.safetensors",
    ],
)
```

```bash
python examples/run_whisper_server.py --model-path D:/models/whisper-large-v3 --port 8781

# 指定语言转写 / 自动检测语言并翻译成英文
curl http://127.0.0.1:8781/v1/audio/transcriptions \
  -F file=@speech.wav -F model=whisper-large-v3 -F language=en -F response_format=json
curl http://127.0.0.1:8781/v1/audio/transcriptions \
  -F file=@zh.wav -F task=translate -F response_format=verbose_json
```

Python API：

```python
from tinyinfer.audio.whisper_transcriber import WhisperTranscriber
from tinyinfer.server.whisper_http import decode_wav_bytes

audio, rate = decode_wav_bytes(open("speech.wav", "rb").read())  # 任意采样率 WAV -> 16 kHz 单声道
transcriber = WhisperTranscriber(r"D:\models\whisper-large-v3", device="cuda:0")
print(transcriber.transcribe(audio, sample_rate=rate, task="transcribe"))  # {"text", "language", ...}
```

仅支持 WAV（PCM）输入；超过 30 s 的音频按 30 s 分块转写（文本拼接，不输出时间戳）。

## 测试

```bash
pytest tests -q
```

覆盖权重加载、与 HF 的 logits / 贪心 token 对照、调度与 paged KV、HTTP 端到端、TP/PP、W8A8、CUDA Graph、pi0.5 与 Whisper（`test_weights / test_forward / test_scheduler / test_server / test_parallel / test_quantization / test_cuda_graph / test_pi05 / test_whisper`）；缺少真实 checkpoint 的测试自动 `pytest.skip`。

## 实测数据（RTX 3080 Ti 12GB）

| 模型 | 指标 | bf16 | W8A8（现场量化） |
|---|---|---|---|
| Qwen3.5-4B | 权重显存 / 加载 | 7.83 GiB / 4.1 s | 5.11 GiB / 4.2 s |
| Qwen3.5-4B | decode（CUDA Graph） | 12.3 ms/tok（82 tok/s） | 7.7 ms/tok（130 tok/s） |
| Whisper-large-v3 | 权重显存 / 加载 | 3.00 GiB / 4.6 s | 1.58 GiB / 2.4 s |
| Whisper-large-v3 | 3.8 s 英文 / 4.9 s 中文转写 | 0.17 s / 0.25 s | 0.32 s / 0.33 s |

- Qwen3.5 CUDA Graph decode 相对 eager 提速 1.17×（bf16）/ ~1.33×（W8A8），输出 token 与 logits 逐位一致；
  W8A8 每步 kernel 启动 833 → 386、`aten::empty` 860 → 364（`empty_like` 176 → 80，总分配 684 → 444）、`copy_` 132 → 20，
  eager decode 15.0 → 10.2–11.3 ms/tok（~90–98 tok/s）；
  融合与 profile 数据见 [docs/plan.md](docs/plan.md) 15 节；
- Qwen3.5 W8A8 与 bf16 同前缀 logits 最小余弦 0.97（top-1 14–15/16），细节见 [docs/plan.md](docs/plan.md) 13 节；
- Whisper 与 HF `generate` 的 decoder logits 余弦 0.99996、top-1 12/12，中/英转写与翻译文本完全一致，W8A8 token 与 bf16 一致，详见 [docs/plan.md](docs/plan.md) 14 节。

## 目录结构

```
tinyinfer/
├── tinyinfer/
│   ├── models/       # qwen3_5.py / pi05.py / whisper.py / registry.py
│   ├── layers/       # linear.py（含 W8A8）/ attention.py / linear_attn.py / norm.py / rotary.py
│   ├── cache/        # kv_pool.py / gdn_state_pool.py / scheduler.py
│   ├── executor/     # forward_batch.py / model_runner.py
│   ├── parallel/     # context.py / comm.py / pp.py
│   ├── sampling/     # sampler.py
│   ├── vla/          # pi05_policy.py
│   ├── audio/        # whisper_transcriber.py
│   ├── server/       # engine.py / tokenizer.py / http.py / pi05_http.py / whisper_http.py
│   └── utils/        # weights.py
├── examples/         # run_server.py / run_pi05_server.py / run_whisper_server.py
├── tools/            # convert_pi05_checkpoint.py / gen_pi05_reference.py
├── tests/
└── docs/plan.md      # 设计、里程碑 M0–M8、数值与实测记录
```

## 文档与 License

- [docs/plan.md](docs/plan.md)：范围、架构事实、模块划分、里程碑 M0–M8、pi0.5 / W8A8 / Whisper / CUDA Graph 细节
- [../tinyops/README.md](../tinyops/README.md)：算子库接口与语义
- [Apache-2.0](LICENSE) © 2026 yunfei-liu-coding
