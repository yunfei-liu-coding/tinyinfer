# Qwen3.5-4B

混合线性注意力（GatedDeltaNet）+ 全注意力文本模型，支持 bf16 与 W8A8 int8（现场量化）。

## 下载模型

HF / ModelScope 仓库均为 `Qwen/Qwen3.5-4B`（约 8.4 GB）：

```bash
# 方式一：ModelScope
modelscope download --model Qwen/Qwen3.5-4B --local-dir D:/models/Qwen3.5-4B

# 方式二：HuggingFace（或 hf-mirror）
hf download Qwen/Qwen3.5-4B --local-dir D:/models/Qwen3.5-4B
```

## 启动服务

```bash
# bf16
python examples/run_server.py --model-path D:/models/Qwen3.5-4B --port 8000

# W8A8 现场量化（153 个线性层，权重 7.83 → 5.11 GiB）；预量化 checkpoint 自动识别，无需 --quantization
python examples/run_server.py --model-path D:/models/Qwen3.5-4B --quantization w8a8
python examples/run_server.py --model-path D:/models/Qwen3.5-4B-W8A8   # 如 hygon/Qwen3.5-4B-Channel-INT8-w8a8
```

## 调用

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen", "messages": [{"role": "user", "content": "用一句话介绍巴黎。"}], "max_tokens": 64, "temperature": 0}'
```

流式请求加 `"stream": true`（SSE）。decode 默认启用 CUDA Graph（`--no-cuda-graph` 可关闭；CPU 或 `tp/pp > 1` 自动退化 eager）。其他参数：`--device`（`cuda:0`）、`--dtype`（`bfloat16`）、`--max-running-reqs`（8）、`--kv-cache-mb`（1024）、`--max-context-len`（32768）等。

## 实测（RTX 3080 Ti 12GB）

| 指标 | bf16 | W8A8 |
|---|---|---|
| 权重显存 / 加载 | 7.83 GiB / 4.1 s | 5.11 GiB / 4.2 s |
| decode（CUDA Graph） | 12.3 ms/tok（82 tok/s） | 7.7 ms/tok（130 tok/s） |

细节见 [docs/plan.md](../plan.md) 第 13、15 节。
