# F5-TTS Base

零样本声音克隆 TTS（参考音频 + 参考文本）：非自回归 flow matching DiT + ConvNeXt-V2 文本编码器 + Vocos 声码器，
32 步 Euler / CFG 采样，输出 24 kHz 单声道音频。

## 下载并转换模型

- HF `SWivid/F5-TTS`：`F5TTS_v1_Base/model_1250000.safetensors`（1.3 GB）与 `F5TTS_v1_Base/vocab.txt`
- HF `charactr/vocos-mel-24khz`：`config.yaml` + `pytorch_model.bin`

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "SWivid/F5-TTS",
    local_dir=r"D:\models\F5-TTS",
    allow_patterns=["F5TTS_v1_Base/model_1250000.safetensors", "F5TTS_v1_Base/vocab.txt"],
)
snapshot_download(
    "charactr/vocos-mel-24khz",
    local_dir=r"D:\models\vocos-mel-24khz",
    allow_patterns=["config.yaml", "pytorch_model.bin"],
)
```

```bash
python tools/convert_f5tts_checkpoint.py \
  --f5 D:/models/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors \
  --vocab D:/models/F5-TTS/F5TTS_v1_Base/vocab.txt \
  --vocos D:/models/vocos-mel-24khz --output D:/models/F5-TTS-tinyinfer
```

中文前端（jieba 分词 + pypinyin TONE3）另需 `pip install "pypinyin==0.54.0"`（可选 `jieba` / `rjieba`）。

## 启动服务

```bash
python examples/run_tts_server.py --backend f5 --model-path D:/models/F5-TTS-tinyinfer \
  --ref-audio ref.wav --ref-text "参考音频对应的文字。" --port 8784
# 可选 --quantization w8a8 现场量化、--steps 采样步数、--seed
```

## 调用

```bash
curl http://127.0.0.1:8784/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model": "f5", "input": "你好，欢迎使用语音合成系统。", "voice": "default", "response_format": "wav"}' \
  -o out.wav
```

Python API：

```python
from tinyinfer.audio.f5tts_synthesizer import F5TTSSynthesizer

synth = F5TTSSynthesizer(
    r"D:\models\F5-TTS-tinyinfer", device="cuda:0",
    ref_audio=r"D:\models\ref.wav", ref_text="参考音频对应的文字。",
)
audio, rate = synth.synthesize("你好，欢迎使用语音合成系统。", voice="default", speed=1.0, seed=0)
```

参考音频不超过 30 s（建议 3–10 s 清晰单人语音），支持 `register_voice` 注册多个音色、`speed` 语速、`seed` 复现；
长文本按句切分后逐段合成并在段间交叉淡入淡出。`GET /v1/audio/voices` 列出已注册音色。

## 实测（RTX 3080 Ti 12GB）

| 指标 | bf16 | W8A8 |
|---|---|---|
| 权重显存 / 加载 | 0.77 GiB / 1.4 s | 0.46 GiB / 2.4 s |
| 9.1 s 中文合成（32 步流匹配 + Vocos） | 1.88 s（4.8× 实时） | 1.69 s（5.4× 实时） |

细节见 [docs/plan.md](../plan.md) 第 18 节。
