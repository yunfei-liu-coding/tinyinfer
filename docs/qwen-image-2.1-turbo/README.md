# Qwen-Image-2.1-Turbo

文生图模型（Qwen3-VL 文本塔 + flow matching DiT 8 步 Euler + 单帧 VAE 解码），仅支持 W8A8 转换 checkpoint，
提供 OpenAI 兼容 `/v1/images/generations` 服务（b64_json / png）。

## 下载并转换模型

HF `Qwen/Qwen-Image-2.1-Turbo`（raw 32.4 GB：`transformer/` 两个分片 14.2 GB、`text_encoder/model.safetensors`
17.5 GB、`vae/` 0.68 GB、`processor/` 与各 `config.json`）：

```bash
hf download Qwen/Qwen-Image-2.1-Turbo --local-dir D:/models/Qwen-Image-2.1-Turbo
```

转换为 tinyinfer W8A8 checkpoint（约 15.4 GB）：

```bash
python tools/convert_qwen_image_checkpoint.py \
  --source D:/models/Qwen-Image-2.1-Turbo \
  --output D:/models/Qwen-Image-2.1-Turbo-tinyinfer-w8a8 --quantize w8a8
```

## 启动服务

```bash
python examples/run_image_server.py --model-path D:/models/Qwen-Image-2.1-Turbo-tinyinfer-w8a8 --port 8785
```

参数：`--host`、`--port`（默认 8785）、`--device`（`cuda:0`）、`--dtype`（`bfloat16`）、`--seed`、
`--no-offload`（文本塔与 DiT 常驻显存，需更大显存）、`--no-kv-cache`（关闭文本前缀 KV cache）。

## 调用

```bash
curl http://127.0.0.1:8785/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen-image-2.1-turbo", "prompt": "A red apple on a wooden table, studio photo", "size": "1024x1024", "seed": 42, "response_format": "png"}' \
  -o out.png
```

Python API：

```python
from tinyinfer.image.qwen_image_synthesizer import QwenImageSynthesizer

synth = QwenImageSynthesizer(r"D:\models\Qwen-Image-2.1-Turbo-tinyinfer-w8a8", device="cuda:0")
image = synth.generate("A red apple on a wooden table, studio photo", height=1024, width=1024, seed=42)[0]
image.save("out.png")  # RGBA PIL Image
```

`size` 为 `WxH`（宽高均为 32 的倍数，`auto` → 1024×1024），`n` 为 1–4（`response_format=png` 时仅 `n=1`），
输出 RGBA PNG；`seed` 为扩展字段（同 seed 同图，`n` 张图依次使用 `seed + i`）。默认阶段换入/换出（文本塔与
DiT 常驻 CPU 内存、按阶段搬上 GPU，VAE 常驻显存），12 GiB 卡峰值 8.1 GiB。仅支持文生图（CFG=1、默认 8 步
sigma 表），不支持图像编辑 / 参考图输入；12 GiB 卡建议不超过 1536×1024。

## 实测（RTX 3080 Ti 12GB）

| 指标 | W8A8 |
|---|---|
| 权重显存 / 加载 | 0.47 GiB 常驻 / 峰值 8.11 GiB / 5.1 s |
| 512×512 8 步生成（含文本编码） | 10.8 s（编码 5.2 / 去噪 5.5 / 解码 0.12） |
| 1024×1024 8 步生成 | 15.0 s（编码 5.3 / 去噪 9.2 / 解码 0.47） |
| 1536×1024 8 步生成 | 18.8 s（编码 5.3 / 去噪 12.9 / 解码 0.70） |

细节见 [docs/plan.md](../plan.md) 第 19 节。
