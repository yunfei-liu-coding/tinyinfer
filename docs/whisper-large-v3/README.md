# Whisper-large-v3

语音转写 / 翻译模型（conv encoder + causal decoder + 增量 KV cache 贪心解码），提供 OpenAI 兼容
`/v1/audio/transcriptions` 服务。

## 下载模型

ModelScope `AI-ModelScope/whisper-large-v3`（`model.safetensors` 3.09 GB + tokenizer / preprocessor 配置）：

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

## 启动服务

```bash
python examples/run_whisper_server.py --model-path D:/models/whisper-large-v3 --port 8781
# 可选 --quantization w8a8 现场量化（权重 3.00 → 1.58 GiB）
```

参数：`--host`、`--port`（默认 8781）、`--device`（`cuda:0`）、`--dtype`（`bfloat16`）、
`--quantization w8a8`、`--served-model-name`。

## 调用

```bash
# 指定语言转写
curl http://127.0.0.1:8781/v1/audio/transcriptions \
  -F file=@speech.wav -F model=whisper-large-v3 -F language=en -F response_format=json

# 自动检测语言并翻译成英文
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

## 实测（RTX 3080 Ti 12GB）

| 指标 | bf16 | W8A8 |
|---|---|---|
| 权重显存 / 加载 | 3.00 GiB / 4.6 s | 1.58 GiB / 2.4 s |
| 3.8 s 英文 / 4.9 s 中文转写 | 0.17 s / 0.25 s | 0.32 s / 0.33 s |

细节见 [docs/plan.md](../plan.md) 第 14 节。
