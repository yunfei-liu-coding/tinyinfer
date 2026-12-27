# CosyVoice2-0.5B

零样本声音克隆 TTS（参考音频 + 参考文本）：自回归 Qwen2.5-0.5B 语音 token LM + 语音 tokenizer v2 + CAM++ 说话人
编码 + causal conformer flow matching（10 步 CFG Euler）+ HiFTNet 声码器，输出 24 kHz 单声道音频。

## 下载并转换模型

ModelScope `iic/CosyVoice2-0.5B`（`llm.pt` / `flow.pt` / `hift.pt` / `speech_tokenizer_v2.onnx` / `campplus.onnx` /
`CosyVoice-BlankEN/`）：

```bash
modelscope download --model iic/CosyVoice2-0.5B --local-dir D:/models/CosyVoice2-0.5B

python tools/convert_cosyvoice2_checkpoint.py \
  --model-dir D:/models/CosyVoice2-0.5B --output D:/models/CosyVoice2-tinyinfer
```

## 启动服务

```bash
python examples/run_tts_server.py --backend cosyvoice2 --model-path D:/models/CosyVoice2-tinyinfer \
  --ref-audio ref.wav --ref-text "参考音频对应的文字。" --port 8784
# 可选 --quantization w8a8 现场量化、--seed
```

## 调用

```bash
curl http://127.0.0.1:8784/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model": "cosyvoice2", "input": "你好，欢迎使用语音合成系统。", "voice": "default", "response_format": "wav"}' \
  -o out.wav
```

Python API：

```python
from tinyinfer.audio.cosyvoice2_synthesizer import CosyVoice2Synthesizer

synth = CosyVoice2Synthesizer(
    r"D:\models\CosyVoice2-tinyinfer", device="cuda:0",
    ref_audio=r"D:\models\ref.wav", ref_text="参考音频对应的文字。",
)
audio, rate = synth.synthesize("你好，欢迎使用语音合成系统。", voice="default", speed=1.0, seed=0)
```

参考音频不超过 30 s（建议 3–10 s 清晰单人语音），支持 `register_voice` 注册多个音色、`speed` 语速、`seed` 复现；
中英混合文本按句切分后逐段合成并直接拼接。`response_format=pcm` 返回 24 kHz 16-bit 小端单声道裸流；
`GET /v1/audio/voices` 列出已注册音色。

## 实测（RTX 3080 Ti 12GB）

| 指标 | bf16 | W8A8 |
|---|---|---|
| 权重显存 / 加载 | 1.90 GiB / 7.6 s | 1.53 GiB / 8.9 s |
| 10.2 s 中文合成（LLM + flow + HiFT） | 2.82 s（3.6× 实时） | 2.78 s（RTF 0.34） |

细节见 [docs/plan.md](../plan.md) 第 18 节。
