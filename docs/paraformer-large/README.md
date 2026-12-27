# Paraformer-large

中文非自回归语音识别模型（kaldi fbank / LFR / CMVN 前端 + CIF 单次前向解码），提供 OpenAI 兼容
`/v1/audio/transcriptions` 服务。

## 下载并转换模型

ModelScope `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`
（`model.pt` 881 MB + `config.yaml` / `am.mvn` / `tokens.json`）：

```python
from modelscope import snapshot_download

snapshot_download(
    "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    local_dir=r"D:\models\paraformer-large",
)
```

```bash
python tools/convert_paraformer_checkpoint.py \
  --input D:/models/paraformer-large --output D:/models/paraformer-large-tinyinfer
```

## 启动服务

```bash
python examples/run_paraformer_server.py --model-path D:/models/paraformer-large-tinyinfer --port 8783
# 可选 --quantization w8a8 现场量化（权重 0.40 → 0.20 GiB）
```

参数：`--host`、`--port`（默认 8783）、`--device`（`cuda:0`）、`--dtype`（`bfloat16`）、
`--quantization w8a8`、`--served-model-name`。

## 调用

```bash
curl http://127.0.0.1:8783/v1/audio/transcriptions \
  -F file=@speech.wav -F model=paraformer-large -F response_format=json
```

Python API：

```python
from tinyinfer.audio.paraformer_transcriber import ParaformerTranscriber

transcriber = ParaformerTranscriber(r"D:\models\paraformer-large-tinyinfer", device="cuda:0")
print(transcriber.transcribe_bytes(open("speech.wav", "rb").read()))  # {"text", "tokens", "duration", ...}
```

仅支持 WAV（PCM）输入（自动重采样到 16 kHz）；非自回归模型单次前向出整句文本，超过 20 s 的音频按低能量点
切分后逐段识别再拼接（不输出时间戳 / 热词）。

## 实测（RTX 3080 Ti 12GB）

| 指标 | bf16 | W8A8 |
|---|---|---|
| 权重显存 / 加载 | 0.40 GiB / 0.5 s | 0.20 GiB / 0.4 s |
| 5.55 s 中文识别（含前端） | 57 ms（97× 实时） | 53 ms（106× 实时） |

细节见 [docs/plan.md](../plan.md) 第 17 节。
