<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="TinyInfer logo" width="420">
  </picture>
</p>

# TinyInfer

一个可以部署在自己电脑上的推理框架，参考 SGLang 的模块划分但大幅裁剪：支持文本、VLA、语音、OCR 与图像生成模型的推理及 OpenAI 兼容服务，全部算子来自 [TinyOps](https://github.com/yunfei-liu-coding/tinyops)。

## 特性

- **文本推理**：paged KV cache + GDN 状态池、continuous batching、CUDA Graph decode、OpenAI 兼容 `/v1/completions`、`/v1/chat/completions`（含 SSE 流式）
- **W8A8 int8 量化**：权重 per-channel + 激活 per-token 动态量化，支持现场量化与直接加载预量化 checkpoint
- **MoE + 线性注意力混合文本模型**：W4A8 int4 路由专家 + 全注意力 q/k/v W8A8、GatedDeltaNet 与全注意力 3:1 混合、多流残差（mHC）、宿主 mmap 哈希 n-gram 嵌入（PLE），按显存自动按层切分到多卡，直接加载预量化 checkpoint；支持 GPU 专家缓存（全部专家在 pinned host，GPU LRU 槽位池 + CUDA Graph 内流式补入，dense 线性层 W8A8，单张 5070 Ti 16GB ~125 tok/s）与 CPU+GPU 混合 MoE（热点专家常驻 GPU、冷专家在 CPU 计算并动态重平衡），单张 16GB 显卡可跑 Qwen4-35B-A3B
- **VLA 策略服务**：权重转换、图像/状态/提示词预处理、流式 RNG、RUABench 协议（`/metadata`、`/infer`、`/reset`）
- **语音转写**：增量 KV cache 贪心解码、语言自动检测、转写 / 翻译，OpenAI 兼容 `/v1/audio/transcriptions`（json / text / verbose_json）
- **中文语音识别**：kaldi fbank / LFR / CMVN 前端 + 非自回归 CIF 解码（单次前向，无自回归循环），长音频按静音切分，OpenAI 兼容 `/v1/audio/transcriptions`
- **Qwen3-ASR 多语言语音识别**：24 层音频编码器（100 帧分块、8× 下采样、104 帧窗口注意力）+ 28 层 Qwen3 文本解码器（q/k norm、GQA、RoPE），支持 31 种语言自动 / 强制识别与上下文提示，OpenAI 兼容 `/v1/audio/transcriptions`
- **语音合成**：零样本声音克隆（参考音频 + 参考文本），支持非自回归流匹配、自回归语音 token + 声码器与 Qwen3-TTS（talker + 5 层 code predictor + ECAPA-TDNN 说话人编码器 + 12 Hz speech tokenizer 解码器，支持 ICL 与 x-vector-only 克隆），OpenAI 兼容 `/v1/audio/speech`（wav / pcm）
- **Web GUI**：`gui/` 提供本地 Web 工作台（FastAPI + 原生前端，浏览器打开即用），覆盖文本对话、语音识别（Qwen3-ASR / Whisper / Paraformer）、语音合成（Qwen3-TTS / F5-TTS / CosyVoice2）、OCR、图像生成与 pi0.5 VLA；每个模型支持进程内本地加载（模型路径 / 设备 / 精度 / W8A8 / 加载前卸载其他本地模型）或连接已有 tinyinfer HTTP 服务，支持浏览器录音、试听与下载
- **OCR 识别**：视觉编码器 + 多模态位置编码 + 增量 KV cache 贪心解码，支持文本 / 表格 / 公式 / 图表提示，`/v1/ocr` 接口
- **图像生成**：支持 Qwen-Image-2.1-Turbo（Qwen3-VL 文本塔 + flow matching DiT + 单帧 3D VAE，8 步、文本前缀 KV cache）与 Z-Image-Turbo（Qwen3-4B 文本塔 + S3-DiT + Flux 16 通道 VAE，默认 8 步、可选 CFG 分支），阶段换入/换出使 W8A8 checkpoint 可在 12 GiB 显存运行，OpenAI 兼容 `/v1/images/generations`（b64_json / png，`steps` 扩展字段覆盖默认去噪步数）
- **TP / PP 接口**：`ParallelContext`、`CommBackend`（gloo）、分片线性层 / 词表层、`PPProxyTensors`（默认 `tp=pp=1`）

## 模型支持列表

| 模型 | 精度 | FPS |
|---|---|---|
| Qwen3.5-4B | bf16 | 82 tok/s（decode） |
| Qwen3.5-4B | W8A8 int8 | 130 tok/s（现场量化） |
| Qwen4-35B-A3B | W4A8 + dense W8A8 | ~136 tok/s（decode，CUDA Graph，2 卡按层切分：3080 Ti + 5070 Ti，中位数 7.1 ms/tok） |
| Qwen4-35B-A3B | W4A8 + dense W8A8 + DFlash2（3 draft） | ~165–234 tok/s（贪心投机 decode，2 卡按层切分，13.0–13.2 ms/round，2.17–3.04 tok/round） |
| Qwen4-35B-A3B | W4A8 + GPU 专家缓存 | ~125 tok/s（decode 中位数 7.9 ms/tok，单张 5070 Ti 16GB，177/256 GPU LRU 槽位，94–97% 命中） |
| Qwen4-35B-A3B | W4A8 + GPU 专家缓存 + MTP（1 draft） | ~140–155 tok/s（贪心投机 decode，单张 5070 Ti 16GB，165/256 槽位，相对普通 decode 约 +25–30%） |
| Qwen4-35B-A3B | W4A8 + GPU 专家缓存 + DFlash2（3 draft） | ~150–165 tok/s（贪心投机 decode，单张 5070 Ti 16GB，183/256 槽位 + host embed + 热专家种子；hit 95–98%；k=3 154 / k=4 148 tok/s；warm verify 10.5–12.4 ms） |
| pi0.5 VLA | bf16 | 8.5（约 113–119 ms/次，中位数 113.4 ms） |
| Whisper-large-v3 | bf16 | 22× 实时（3.8 s 音频 0.17 s） |
| Whisper-large-v3 | W8A8 int8 | 12× 实时（3.8 s 音频 0.32 s） |
| Paraformer-large | bf16 | 97× 实时（5.55 s 音频 57 ms） |
| Paraformer-large | W8A8 int8 | 106× 实时（5.55 s 音频 53 ms） |
| F5-TTS Base | bf16 | 4.8× 实时（9.1 s 音频 1.88 s，RTF 0.21） |
| F5-TTS Base | W8A8 int8 | 5.4× 实时（9.1 s 音频 1.69 s，RTF 0.19） |
| CosyVoice2-0.5B | bf16 | 3.6× 实时（10.2 s 音频 2.82 s，RTF 0.28） |
| CosyVoice2-0.5B | W8A8 int8 | 2.9× 实时（8.2 s 音频 2.78 s，RTF 0.34） |
| Qwen3-ASR-1.7B | bf16 | 15.8× 实时（6.76 s 中文 0.43 s） |
| Qwen3-ASR-1.7B | W8A8 int8 | 14.1× 实时（6.76 s 中文 0.48 s） |
| Qwen3-TTS-12Hz-1.7B-Base | bf16 | 1.1× 实时（3.5 s 中文 3.17 s，RTF 0.90） |
| Qwen3-TTS-12Hz-1.7B-Base | W8A8 int8 | 0.89× 实时（4.0 s 中文 4.50 s，RTF 1.13） |
| PaddleOCR-VL | bf16 | 0.28 s/张（640×200 小图 34 token） |
| PaddleOCR-VL | W8A8 int8 | 0.35 s/张（现场量化） |
| Qwen-Image-2.1-Turbo | W8A8 int8 | 1024×1024 15.0 s/张（8 步，峰值 8.1 GiB） |
| Z-Image-Turbo | W8A8 int8 | 1024×1024 11.0 s/张（8 步，峰值 6.4 GiB） |

> FPS 口径：文本为 decode tokens/s，VLA 为每秒推理次数，Whisper / Paraformer / Qwen3-ASR 为音频秒/推理秒（实时倍率），TTS 为端到端合成的音频秒/推理秒（含前端、采样与声码器），OCR 为单张图片端到端识别耗时，图像生成为单张 1024×1024 端到端耗时（含文本编码、8 步去噪与 VAE 解码）；RTX 3080 Ti 12GB 实测（pi0.5 为 5070 Ti 16GB；Qwen4 双卡为 3080 Ti 12GB + 5070 Ti 16GB 按层切分；Qwen4 单卡两条 MoE 路径均为 5070 Ti 16GB，宿主内存约 16.4 GB）。Qwen-Image / Z-Image 默认只转换 W8A8 checkpoint（bf16 权重分别约 30 / 20 GiB，12 / 16 GiB 显卡放不下）。

## 环境与安装

Python ≥ 3.10、PyTorch、CUDA（TinyOps 首次调用会编译 CUDA 扩展，需要 nvcc + MSVC）；依赖 `torch`、`safetensors`、`transformers`、`fastapi`、`uvicorn`、`numpy`、`python-multipart`、`httpx`（Web GUI 远程代理）。中文 TTS 前端（F5-TTS 拼音化）另需 `pypinyin`（建议 0.54.x），可选 `jieba` / `rjieba` 分词。

```bash
pip install git+https://github.com/yunfei-liu-coding/tinyops.git   # TinyOps（不发布到 PyPI，从 GitHub 安装）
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

流式请求加 `"stream": true`（SSE）。decode 默认启用 CUDA Graph（`--no-cuda-graph` 可关闭；CPU 或 `tp/pp > 1` 自动退化 eager）。前缀缓存默认启用（vLLM 风格满 block 哈希链 + 引用计数/LRU 驱逐；GDN 层在 `--prefix-cache-state-interval`（256，须为 block_size 整数倍）整数倍边界、prompt 末尾满 block 边界及 decode 每写满一个 block 时保存 state checkpoint，`--prefix-cache-state-dtype`（`int8` 量化 / `bfloat16` / `float32`）选择精度，`--prefix-cache-max-states`（4）控制 LRU 数量，超限时间隔边界在最早边界与尾部之间均匀选取；KV block 被驱逐时同步丢弃其 state checkpoint；无新快照边界的命中前缀走整批 ragged GDN 预填充，全注意力前缀 KV 由 `attention_prefill` 按 block table 直接读取（无 gather 拷贝），短 suffix + 长前缀自动启用 split-K；超过 `--max-num-batched-tokens` 的长 prompt 自动按 token 预算分块预填充，可与 decode 混批；`--no-enable-prefix-caching` 可关闭）。其他参数：`--device`（`cuda:0`）、`--dtype`（`bfloat16`）、`--max-running-reqs`（8）、`--kv-cache-mb`（1024）、`--max-context-len`（32768）等。

### Qwen4-35B-A3B 多卡文本生成

msModelSlim W4A8 预量化 checkpoint（`Eco-Tech/Qwen4-35B-A3B-w4a8`，`model.language_model.*` + `lm_head.*`，
14 个 shard，48.9 GB：语言权重 21.2 GB + PLE n-gram 表 23.0 GB int8）可直接加载，按显存自动把 40 层切分到
多张卡（PLE 表常驻宿主机 mmap，不占显存）：

```bash
python examples/run_qwen4.py --prompt "用一句话介绍杭州。" --max-new-tokens 128
python examples/run_qwen4.py --prompt "用一句话介绍杭州。" --reasoning-effort off --max-new-tokens 64
python examples/run_qwen4.py --raw-prompt --prompt "The capital of France is" --max-new-tokens 16

# 单卡 5070 Ti 16GB：GPU 专家缓存（推荐，~125 tok/s；全部专家在 pinned host，GPU LRU 槽位池）
python examples/run_qwen4.py --devices cuda:1 --expert-cache --preload-ple \
  --prompt "用三句话介绍一下杭州的历史文化和现代发展。" --reasoning-effort off --max-new-tokens 128

# 单卡 5070 Ti 16GB：CPU+GPU 混合 MoE（每层约 149/256 热点专家常驻 GPU，其余在 CPU 计算，~35 tok/s）
python examples/run_qwen4.py --devices cuda:1 --hybrid-moe \
  --prompt "用三句话介绍一下杭州的历史文化和现代发展。" --reasoning-effort off --max-new-tokens 128

# 单卡 5070 Ti 16GB：MTP 贪心投机解码（加载 checkpoint mtp.* 权重，每轮 1 个 draft，~140–155 tok/s）
python examples/run_qwen4.py --devices cuda:1 --expert-cache --preload-ple --mtp-steps 1 \
  --raw-prompt --prompt "The capital of France is" --max-new-tokens 64

# 单卡 5070 Ti 16GB：DFlash2 独立 drafter 贪心投机解码（默认每轮 3 个 draft，~150–165 tok/s）
python examples/run_qwen4.py --devices cuda:1 --expert-cache --preload-ple \
  --dflash2-path "D:\work2026\seppia\work\modelscope\Qwen4-35B-A3B\DFlash2" \
  --raw-prompt --prompt "The capital of France is" --max-new-tokens 64

# 双卡按层切分（3080 Ti + 5070 Ti）：dense W8A8 + DFlash2（~165–234 tok/s）
python examples/run_qwen4.py --devices cuda:0,cuda:1 --dense-quantized --preload-ple \
  --dflash2-path "D:\work2026\seppia\work\modelscope\Qwen4-35B-A3B\DFlash2" \
  --prompt "用三句话介绍一下杭州的历史文化和现代发展。" --reasoning-effort off --max-new-tokens 128
```

`--model-path`（默认 `D:\models\Qwen4-35B-A3B-w4a8`）、`--devices`（默认 `cuda:0,cuda:1`）、
`--expert-cache`（GPU LRU 专家缓存：全部专家在 pinned host，GPU 每层保留 LRU 槽位池，dense 线性层
加载时转 W8A8，decode 在 CUDA Graph 内 remap + 流式补入）、`--preload-ple`（加载时把 PLE 表预读进
OS page cache，显著降低 decode 缺页）、`--hybrid-moe`（单卡 CPU+GPU 混合 MoE，热点专家常驻 GPU、
冷专家在 CPU 计算）、`--gpu-experts N`（每层 GPU 槽位数，`auto` 为按显存自动计算，hybrid 模式下 0 为
全部在 CPU 计算）、`--mtp-steps N`（MTP 贪心投机解码，每轮提议 N 个 draft token；加载 checkpoint
`mtp.*` 权重，需单设备，`temperature > 0` 自动回退普通采样；当前 checkpoint 无 DFlash2 draft 权重）、
`--dflash2-path DIR`（加载独立 DFlash2 draft 模型做贪心投机解码，与 `--mtp-steps` 互斥；支持单卡
expert-cache 或双卡层切分（verify/rollback 按设备分段捕获、跨卡 hidden 经事件+staging 传递）；
`--dflash2-bf16` 保留 bf16，`--dflash2-drafts N` 每轮 draft 数默认 3）、`--dense-quantized`（加载时把
dense 线性层转 W8A8 int8，双卡非 expert-cache 路径显著降低 decode 权重带宽，如 47 → ~136 tok/s）、
`--reasoning-effort off|low|high|xhigh`（默认 `low`，chat template 默认 `high`）、
`--system`、`--temperature` / `--top-k` / `--top-p` / `--seed`、`--verbose`。仅支持单序列文本生成；
序列长度上限 2051（QSA 稀疏索引器路径未实现，超过报错）。单卡 5070 Ti 实测：`--expert-cache
--preload-ple` 稳态 decode 中位数 7.9 ms/tok（均值 7.89 ms，~125 tok/s），177/256 槽位命中率
94–97%，graph 捕获约 37 ms，显存 allocated 13.74 GiB / max reserved 14.40 GiB；启用 `--mtp-steps 1`
时 MTP 权重约 0.48 GiB、槽位 165/256，端到端约 140–155 tok/s（同口径普通 decode 约 115 tok/s）。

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

### Paraformer 中文语音识别服务

下载 FunASR `paraformer-large`（`model.pt` 881 MB + `config.yaml` / `am.mvn` / `tokens.json`）并转换为 tinyinfer 格式：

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
python examples/run_paraformer_server.py --model-path D:/models/paraformer-large-tinyinfer --port 8783

curl http://127.0.0.1:8783/v1/audio/transcriptions \
  -F file=@speech.wav -F model=paraformer-large -F response_format=json
```

Python API：

```python
from tinyinfer.audio.paraformer_transcriber import ParaformerTranscriber

transcriber = ParaformerTranscriber(r"D:\models\paraformer-large-tinyinfer", device="cuda:0")
print(transcriber.transcribe_bytes(open("speech.wav", "rb").read()))  # {"text", "tokens", "duration", ...}
```

仅支持 WAV（PCM）输入（自动重采样到 16 kHz）；非自回归模型单次前向出整句文本，超过 20 s 的音频按低能量点切分后逐段识别再拼接（不输出时间戳 / 热词）。

### Qwen3-ASR 多语言语音识别服务

下载 ModelScope `Qwen/Qwen3-ASR-1.7B`（`model-00001-of-00002.safetensors` + `model-00002-of-00002.safetensors` 约 4.2 GB + 配置 / tokenizer 文件，无需转换）：

```python
from modelscope import snapshot_download
snapshot_download("Qwen/Qwen3-ASR-1.7B", local_dir=r"D:\models\Qwen3-ASR-1.7B")
```

```bash
python examples/run_qwen3_asr_server.py --model-path D:/models/Qwen3-ASR-1.7B --port 8785

curl http://127.0.0.1:8785/v1/audio/transcriptions \
  -F file=@speech.wav -F response_format=json
```

Python API：

```python
from tinyinfer.audio.qwen3_asr_transcriber import Qwen3ASRTranscriber

transcriber = Qwen3ASRTranscriber(r"D:\models\Qwen3-ASR-1.7B", device="cuda:0")
print(transcriber.transcribe(audio, sample_rate=rate))  # {"text", "language", "task", "duration", "tokens"}
print(transcriber.transcribe(audio, sample_rate=rate, language="Chinese", context="专有名词提示"))
```

仅支持 WAV（PCM）输入（自动重采样到 16 kHz）；`language` 可填 31 种受支持语言的全名（如 `Chinese` / `English`）或 ISO 代码（如 `zh` / `en`），留空为自动识别；`context` 为可选的 system 上下文提示。超过 20 分钟的音频按静音切分后逐段识别再拼接；`--quantization w8a8` 可现场量化（权重 3.80 → 2.49 GiB）。

### TTS 语音合成服务

三个后端共用同一套 OpenAI 兼容接口（`/v1/audio/speech`、`/v1/audio/voices`、`/v1/models`、`/health`），输出 24 kHz 单声道音频（`response_format` 支持 `wav` / `pcm`）。

**F5-TTS**（非自回归流匹配 + Vocos 声码器）：下载 HF `SWivid/F5-TTS` 的 `F5TTS_v1_Base/model_1250000.safetensors` 与 `vocab.txt`、以及 `charactr/vocos-mel-24khz` 的 `config.yaml` + `pytorch_model.bin`，转换为 tinyinfer 格式：

```bash
python tools/convert_f5tts_checkpoint.py \
  --f5 D:/models/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors \
  --vocab D:/models/F5-TTS/F5TTS_v1_Base/vocab.txt \
  --vocos D:/models/vocos-mel-24khz --output D:/models/F5-TTS-tinyinfer
```

**CosyVoice2-0.5B**（Qwen2.5-0.5B 语音 token LM + flow matching + HiFTNet 声码器）：下载 ModelScope `iic/CosyVoice2-0.5B`（含 `llm.pt` / `flow.pt` / `hift.pt` / `speech_tokenizer_v2.onnx` / `campplus.onnx` / `CosyVoice-BlankEN/`）后转换：

```bash
python tools/convert_cosyvoice2_checkpoint.py \
  --model-dir D:/models/CosyVoice2-0.5B --output D:/models/CosyVoice2-tinyinfer
```

**Qwen3-TTS-12Hz-1.7B-Base**（28 层 Qwen3 talker + 5 层 code predictor + ECAPA-TDNN 说话人编码器 + 12 Hz speech tokenizer 解码器）：下载 ModelScope `Qwen/Qwen3-TTS-12Hz-1.7B-Base`（`model.safetensors` + `speech_tokenizer/` 约 4.6 GB，无需转换）：

```python
from modelscope import snapshot_download
snapshot_download("Qwen/Qwen3-TTS-12Hz-1.7B-Base", local_dir=r"D:\models\Qwen3-TTS-12Hz-1.7B-Base")
```

启动服务（`--backend f5|cosyvoice2|qwen3_tts`，默认端口 8784；`--quantization w8a8` 可现场量化）：

```bash
python examples/run_tts_server.py --backend f5 --model-path D:/models/F5-TTS-tinyinfer \
  --ref-audio ref.wav --ref-text "参考音频对应的文字。" --port 8784
python examples/run_tts_server.py --backend cosyvoice2 --model-path D:/models/CosyVoice2-tinyinfer \
  --ref-audio ref.wav --ref-text "参考音频对应的文字。" --port 8784
python examples/run_tts_server.py --backend qwen3_tts --model-path D:/models/Qwen3-TTS-12Hz-1.7B-Base \
  --ref-audio ref.wav --ref-text "参考音频对应的文字。" --port 8784

curl http://127.0.0.1:8784/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model": "cosyvoice2", "input": "你好，欢迎使用语音合成系统。", "voice": "default", "response_format": "wav"}' \
  -o out.wav
```

Python API（合成器接口一致，支持 `register_voice` 注册多个参考音色、`speed` 语速、`seed` 复现）：

```python
from tinyinfer.audio.f5tts_synthesizer import F5TTSSynthesizer
from tinyinfer.audio.cosyvoice2_synthesizer import CosyVoice2Synthesizer
from tinyinfer.audio.qwen3_tts_synthesizer import Qwen3TTSSynthesizer

synth = CosyVoice2Synthesizer(
    r"D:\models\CosyVoice2-tinyinfer", device="cuda:0",
    ref_audio=r"D:\models\ref.wav", ref_text="参考音频对应的文字。",
)
audio, rate = synth.synthesize("你好，欢迎使用语音合成系统。", voice="default", speed=1.0, seed=0)
# 或 F5TTSSynthesizer(r"D:\models\F5-TTS-tinyinfer", device="cuda:0", ref_audio=..., ref_text=...)

qwen_tts = Qwen3TTSSynthesizer(
    r"D:\models\Qwen3-TTS-12Hz-1.7B-Base", device="cuda:0",
    ref_audio=r"D:\models\ref.wav", ref_text="参考音频对应的文字。",
)
audio, rate = qwen_tts.synthesize("你好，欢迎使用语音合成系统。", voice="default", seed=0)
# 不给 ref_text（或 ref_text=None）时使用 x-vector-only 克隆；language="Chinese" 指定语种（默认 Auto）；
# register_voice(name, wav, ref_text=None) 可注册 x-vector-only 音色；non_streaming_mode=True 对齐文本与参考 codec。
```

参考音频不超过 30 s，建议 3–10 s 的清晰单人语音；长文本自动按句切分后逐段合成（F5-TTS 段间交叉淡入淡出，CosyVoice2 直接拼接；Qwen3-TTS 单次生成直到 EOS）。CosyVoice2 / Qwen3-TTS 的 `response_format=pcm` 返回 24 kHz 16-bit 小端单声道裸流。`GET /v1/audio/voices` 列出已注册音色。

### PaddleOCR-VL OCR 服务

下载 `PaddleOCR-VL`（`model.safetensors` 1.92 GB + 配置 / 处理器 / tokenizer 文件）：

```python
from modelscope import snapshot_download
snapshot_download("PaddlePaddle/PaddleOCR-VL", local_dir=r"D:\models\PaddleOCR-VL")
```

```bash
python examples/run_ocr_server.py --model-path D:/models/PaddleOCR-VL --port 8782

# 文本识别 / 表格 / 公式 / 图表（task=ocr|table|formula|chart），或用 prompt 传自定义提示
curl http://127.0.0.1:8782/v1/ocr \
  -F file=@page.png -F model=PaddleOCR-VL -F task=ocr -F response_format=json
curl http://127.0.0.1:8782/v1/ocr -F file=@table.png -F task=table -F response_format=text
```

Python API：

```python
from PIL import Image
from tinyinfer.ocr.paddleocr_vl import PaddleOCRVLRecognizer

recognizer = PaddleOCRVLRecognizer(r"D:\models\PaddleOCR-VL", device="cuda:0")
print(recognizer.recognize(Image.open("page.png"), task="ocr"))  # {"text", "task", "prompt", "tokens"}
```

输入为单张图片（PNG / JPEG 等任意 PIL 可读格式），按元素级识别输出文本 / Markdown / LaTeX；`--quantization w8a8` 可现场量化（此 0.9B 模型解码为访存瓶颈，W8A8 略慢于 bf16）。

### 图像生成服务（Qwen-Image / Z-Image）

`examples/run_image_server.py` 按 `config.json` 的 `model_type` 自动选择管线（`qwen_image21` / `z_image`），共用同一个 `/v1/images/generations` 接口。

#### Qwen-Image-2.1-Turbo

下载 HF `Qwen/Qwen-Image-2.1-Turbo`（`transformer/` 两个分片 14.2 GB、`text_encoder/model.safetensors` 17.5 GB、`vae/` 0.68 GB、`processor/` 与各 `config.json`，共约 32.4 GB）并转换为 tinyinfer W8A8 checkpoint（约 15.4 GB）：

```bash
python tools/convert_qwen_image_checkpoint.py \
  --source D:/models/Qwen-Image-2.1-Turbo \
  --output D:/models/Qwen-Image-2.1-Turbo-tinyinfer-w8a8 --quantize w8a8
python examples/run_image_server.py --model-path D:/models/Qwen-Image-2.1-Turbo-tinyinfer-w8a8 --port 8785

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

`size` 为 `WxH`（宽高均为 32 的倍数，`auto` → 1024×1024），`n` 为 1–4（`response_format=png` 时仅 `n=1`），输出 RGBA PNG；`seed` 为扩展字段（同 seed 同图，`n` 张图依次使用 `seed + i`）。默认阶段换入/换出（文本塔与 DiT 常驻 CPU 内存、按阶段搬上 GPU，VAE 常驻显存，12 GiB 卡峰值 8.1 GiB），`--no-offload` 让三者常驻显存，`--no-kv-cache` 关闭文本前缀 KV cache。仅支持文生图（默认 8 步 sigma 表），不支持图像编辑 / 参考图输入；12 GiB 卡建议不超过 1536×1024（2048×2048 在 16 GiB 卡峰值 11.2 GiB，12 GiB 卡会因显存溢出导致 VAE 解码极慢）。

#### Z-Image-Turbo

下载 ModelScope / HF `Tongyi-MAI/Z-Image-Turbo`（`transformer/` fp32 分片 24.6 GB、`text_encoder/` Qwen3-4B 8.0 GB、`vae/` 0.16 GB、`tokenizer/`、`scheduler/` 与各 `config.json`，共约 32.9 GB）并转换为 tinyinfer W8A8 checkpoint（约 9.9 GB；默认 `--quantize w8a8`，文本塔与 DiT 一起量化，`t_embedder` / `cap_embedder` 保持 bf16，VAE 保持 bf16）：

```bash
python tools/convert_z_image_checkpoint.py \
  --source D:/models/Z-Image-Turbo \
  --output D:/models/Z-Image-Turbo-tinyinfer-w8a8 --quantize w8a8
python examples/run_image_server.py --model-path D:/models/Z-Image-Turbo-tinyinfer-w8a8 --port 8785

curl http://127.0.0.1:8785/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model": "z-image-turbo", "prompt": "A red apple on a wooden table, studio photo", "size": "1024x1024", "seed": 42, "steps": 8, "response_format": "png"}' \
  -o out.png
```

Python API：

```python
from tinyinfer.image.z_image_synthesizer import ZImageSynthesizer

synth = ZImageSynthesizer(r"D:\models\Z-Image-Turbo-tinyinfer-w8a8", device="cuda:0")
image = synth.generate("A red apple on a wooden table, studio photo", height=1024, width=1024, seed=42)[0]
image.save("out.png")  # RGB PIL Image
# 可选 CFG 分支（Turbo 默认 guidance_scale=0 关闭；开启后每步两次 DiT 前向）
cfg = synth.generate(
    "A red apple on a wooden table, studio photo", height=1024, width=1024, seed=42,
    guidance_scale=2.0, negative_prompt="blurry, low quality", cfg_normalization=1.0,
)[0]
```

- 管线：Qwen3-4B 文本塔（只保留 0..34 层，取 `hidden_states[-2]`、无 final norm；默认 W8A8）→ S3-DiT（30 主层 + 2 noise refiner + 2 context refiner，3 轴 RoPE，pad 到 32 的倍数）→ 静态 shift 3.0 的 8 步 FlowMatch Euler → Flux 16 通道 VAE 解码，输出 RGB PNG；
- `steps` 可覆盖默认去噪步数（HTTP `steps` 字段 / GUI「去噪步数」/ `run_image_server.py --steps` / `generate(steps=...)`），Turbo 默认 8 步；
- CFG 分支：`guidance_scale > 0` 时 `pred = pos + g * (pos - neg)`，`negative_prompt` 经同一模板编码；`cfg_normalization > 0` 将 `||pred||` 裁剪到 `cfg_norm * ||pos||`，`cfg_truncation <= 1` 时在 `t_norm > cfg_truncation` 的早期步关闭 CFG；默认 `guidance_scale=0`（无 CFG，单次前向）；
- 合成器宽高向下取整到 16 的倍数（HTTP 接口仍按 32 的倍数校验），`seed` 同图、`n` 张依次 `seed + i`；默认阶段换入/换出（W8A8 文本塔 4.0 GiB、DiT 5.8 GiB、VAE 0.09 GiB，12 GiB 卡峰值 6.4 GiB），`--no-offload` 让文本塔与 DiT 常驻显存（约 9.9 GiB，需 16 GiB 卡）。

## Web GUI

`gui/` 是一个本地 Web 工作台（FastAPI + 原生 HTML/JS，无额外前端构建），在仓库根目录运行：

```bash
python gui/app.py --port 8790
# 浏览器打开 http://127.0.0.1:8790
```

- **页面**：文本对话（OpenAI chat，SSE 流式与参数调节）、语音识别（Qwen3-ASR / Whisper / Paraformer，支持上传 WAV 或浏览器录音、语言 / 翻译 / 上下文提示）、语音合成（Qwen3-TTS / F5-TTS / CosyVoice2，试听与下载 WAV、注册参考音色）、OCR 识别（文本 / 表格 / 公式 / 图表 / 自定义提示）、图像生成（尺寸 / 数量 / seed / 去噪步数，按 checkpoint 自动选择 Qwen-Image 或 Z-Image 管线）、VLA 策略（pi0.5 状态 + 相机图像 → 动作）、模型管理（状态总览与一键卸载）。
- **两种使用方式**：每个模型可在页面顶部「配置 / 加载」中选择 **本地加载**（在 GUI 进程内加载 checkpoint，可配置模型路径、设备、dtype、W8A8 量化与高级参数，默认勾选“加载前卸载其他本地模型”以适配 12–16 GiB 显存）或 **远程服务**（填写已启动的 `examples/run_*_server.py` 地址，由 GUI 转发请求并检测 `/health`）。模型配置保存在浏览器 localStorage。
- **目录**：`gui/app.py`（FastAPI 路由与静态资源）、`gui/backend.py`（任务注册、本地加载器、远程代理与推理封装）、`gui/static/`（`index.html` / `style.css` / `app.js`）。

## 测试

```bash
pytest tests -q
```

覆盖权重加载、与 HF / FunASR / 官方实现 / ONNX / diffusers 的 logits / token / 波形 / 像素对照、调度与 paged KV、HTTP 端到端、Web GUI 路由 / 本地加载与远程代理、TP/PP、W8A8、CUDA Graph、pi0.5、Whisper、Paraformer、Qwen3-ASR、TTS（F5-TTS / CosyVoice2 / Qwen3-TTS）、OCR、图像生成（Qwen-Image / Z-Image）与 MoE / 线性注意力文本模型（`test_weights / test_forward / test_scheduler / test_server / test_gui / test_parallel / test_quantization / test_cuda_graph / test_pi05 / test_whisper / test_paraformer / test_qwen3_asr / test_f5_tts / test_cosyvoice2 / test_qwen3_tts / test_ocr / test_qwen_image / test_z_image / test_qwen4`）；缺少真实 checkpoint 的测试自动 `pytest.skip`。

## 实测数据（RTX 3080 Ti 12GB）

| 模型 | 指标 | bf16 | W8A8（现场量化） |
|---|---|---|---|
| Qwen3.5-4B | 权重显存 / 加载 | 7.83 GiB / 4.1 s | 5.11 GiB / 4.2 s |
| Qwen3.5-4B | decode（CUDA Graph） | 12.3 ms/tok（82 tok/s） | 7.7 ms/tok（130 tok/s） |
| Whisper-large-v3 | 权重显存 / 加载 | 3.00 GiB / 4.6 s | 1.58 GiB / 2.4 s |
| Whisper-large-v3 | 3.8 s 英文 / 4.9 s 中文转写 | 0.17 s / 0.25 s | 0.32 s / 0.33 s |
| Paraformer-large | 权重显存 / 加载 | 0.40 GiB / 0.5 s | 0.20 GiB / 0.4 s |
| Paraformer-large | 5.55 s 中文识别（含前端） | 57 ms（97× 实时） | 53 ms（106× 实时） |
| PaddleOCR-VL | 权重显存 / 加载 | 1.69 GiB / 5.4 s | 0.95 GiB / 2.6 s |
| PaddleOCR-VL | 单图识别（640×200，34 token） | 0.28 s | 0.35 s |
| PaddleOCR-VL | 单图识别（1024×768，475 token） | 3.68 s | 3.96 s |
| F5-TTS Base | 权重显存 / 加载 | 0.77 GiB / 1.4 s | 0.46 GiB / 2.4 s |
| F5-TTS Base | 9.1 s 中文合成（32 步流匹配 + Vocos） | 1.88 s（4.8× 实时） | 1.69 s（5.4× 实时） |
| CosyVoice2-0.5B | 权重显存 / 加载 | 1.90 GiB / 7.6 s | 1.53 GiB / 8.9 s |
| CosyVoice2-0.5B | 10.2 s 中文合成（LLM + flow + HiFT） | 2.82 s（3.6× 实时） | 2.78 s（RTF 0.34） |
| Qwen3-ASR-1.7B | 权重显存 / 加载 | 3.80 GiB / 6.4 s | 2.49 GiB / 2.3 s |
| Qwen3-ASR-1.7B | 6.76 s 中文识别（含 mel 前端与 15 token 解码） | 0.43 s（15.8× 实时） | 0.48 s（14.1× 实时） |
| Qwen3-TTS-12Hz-1.7B-Base | 权重显存 / 加载（含 speech tokenizer 与 Mimi 编码器） | 3.95 GiB / 4.9 s | 2.52 GiB / 3.1 s |
| Qwen3-TTS-12Hz-1.7B-Base | 3.5 s 中文合成（ICL 克隆，含 16 codebook 采样与 12 Hz 解码） | 3.17 s（1.1× 实时，RTF 0.90） | 4.50 s（0.89× 实时，RTF 1.13） |
| Qwen-Image-2.1-Turbo | 权重显存 / 加载 | —（bf16 约 30 GiB） | 0.47 GiB 常驻 / 峰值 8.11 GiB / 5.1 s |
| Qwen-Image-2.1-Turbo | 512×512 8 步生成（含文本编码） | — | 10.8 s（编码 5.2 / 去噪 5.5 / 解码 0.12） |
| Qwen-Image-2.1-Turbo | 1024×1024 8 步生成 | — | 15.0 s（编码 5.3 / 去噪 9.2 / 解码 0.47） |
| Qwen-Image-2.1-Turbo | 1536×1024 8 步生成 | — | 18.8 s（编码 5.3 / 去噪 12.9 / 解码 0.70） |
| Z-Image-Turbo | 权重显存 / 加载 | —（bf16 约 20 GiB） | 0.10 GiB 常驻 / 峰值 6.37 GiB / 2.6 s |
| Z-Image-Turbo | 512×512 8 步生成（含文本编码） | — | 7.5 s（编码 2.7 / 去噪 4.7 / 解码 0.06） |
| Z-Image-Turbo | 1024×1024 8 步生成 | — | 11.0 s（编码 2.6 / 去噪 8.1 / 解码 0.25） |

- Qwen3.5 CUDA Graph decode 相对 eager 提速 1.17×（bf16）/ ~1.33×（W8A8），输出 token 与 logits 逐位一致；
  W8A8 每步 kernel 启动 833 → 386、`aten::empty` 860 → 364（`empty_like` 176 → 80，总分配 684 → 444）、`copy_` 132 → 20，
  eager decode 15.0 → 10.2–11.3 ms/tok（~90–98 tok/s）；
  融合与 profile 数据见 [docs/plan.md](docs/plan.md) 15 节；
- Qwen3.5 W8A8 与 bf16 同前缀 logits 最小余弦 0.97（top-1 14–15/16），细节见 [docs/plan.md](docs/plan.md) 13 节；
- Whisper 与 HF `generate` 的 decoder logits 余弦 0.99996、top-1 12/12，中/英转写与翻译文本完全一致，W8A8 token 与 bf16 一致，详见 [docs/plan.md](docs/plan.md) 14 节；
- Paraformer-large 与 FunASR 参考实现对照：encoder 最大误差 4.7e-7、CIF alphas 1.5e-9、acoustic embeddings 1.8e-7、decoder log_softmax 最大误差 1.5e-4（余弦 > 0.9999），token 完全一致（"欢迎大家来体验达摩院推出的语音识别模型"），详见 [docs/plan.md](docs/plan.md) 17 节；
- F5-TTS 与官方实现对照：DiT 前向最大误差 1.1e-5、CFG 9.5e-6、采样 3.5e-4（余弦 1.0）；端到端波形与官方 CFM + Vocos 最大误差 4.2e-3（余弦 1.0，采样点数一致），中文合成结果经 Paraformer 识别为 "欢迎使用语音合成系统今天天气很好"，详见 [docs/plan.md](docs/plan.md) 18 节；
- CosyVoice2 与官方实现 / ONNX 对照：SpeechTokenizerV2 token 919/919 完全一致、CAM++ 说话人向量余弦 0.999999、flow encoder 最大误差 1.4e-6、decoder 与官方 ONNX 最大误差 4.5e-5（CPU fp32）、CFM 与官方求解循环逐位一致、HiFT 波形最大误差 2.4e-3（余弦 0.999999）、Qwen2.5-0.5B 隐藏态与 transformers 最大误差 1.3e-5 且同 seed 生成 320 token 完全一致；端到端中文输出经 Paraformer 识别为 "你好欢迎使用语音合成系统今天的天气非常好"，详见 [docs/plan.md](docs/plan.md) 18 节；
- Qwen3-ASR-1.7B 与官方 `qwen_asr` 实现对照：音频编码器输出最大差 8e-3（bf16）、文本 logits 平均差约 0.1（bf16 舍入量级），中文参考音频贪心 token 15/15 完全一致（"对，这就是我万人敬仰的太乙真人。"），W8A8 输出文本仅 1 字差异；
- Qwen3-TTS-12Hz-1.7B-Base 与官方 `qwen_tts` 实现对照：ECAPA-TDNN 说话人编码器与 24 kHz mel 前端最大误差 0.0、talker 提示词嵌入最大差 2.4e-4（bf16）、12 Hz speech tokenizer 解码器 fp32 最大误差约 2e-5（chunked 解码一致）；端到端中文合成经 Qwen3-ASR 回读与输入完全一致（"你好，欢迎使用语音合成系统。"），ICL / x-vector-only / 指定语种 / 非流式 / 倍速模式均通过，W8A8 回读一致；
- PaddleOCR-VL 与 HF 参考实现 last-position logits 余弦 0.9997、贪心 20/20 token 一致，W8A8 输出文本与 bf16 一致，详见 [docs/plan.md](docs/plan.md) 16 节；
- Qwen-Image-2.1-Turbo（W8A8）与官方 diffusers 管线（bf16）对照：256×256 同 seed 8 步采样初始 latents 完全一致，逐步速度场余弦 0.9992 → 0.9963，最终图像像素余弦 0.998（平均绝对差 4.4/255）；DiT 2 层 fp32 切片逐元素误差 < 2e-4、32 层 bf16 余弦 0.99945，文本塔 bf16 与 diffusers 嵌入余弦 0.9994（W8A8 0.925），VAE 解码 fp32 最大误差 4.1e-6，详见 [docs/plan.md](docs/plan.md) 19 节。
- Z-Image-Turbo（W8A8）与官方 diffusers 管线（bf16）对照：1024×1024、8 步、seed 42 的提示词嵌入余弦 0.985，最终 latents 余弦 0.991，解码图像像素余弦 0.998（平均绝对差 0.023）；可选 CFG（256×256、4 步、g=2.0 + 归一化 + 截断）latents 余弦 0.974；DiT 2 层 fp32 切片逐元素误差 < 2e-4、全模型 W8A8 随机输入余弦 0.968，文本塔 2 层 fp32 切片与 transformers 余弦 > 0.99999，VAE 解码 fp32 余弦 > 0.99999，详见 [docs/plan.md](docs/plan.md) 21 节。
- Qwen4-35B-A3B（W4A8）tiny fp32 模型与 transformers `Qwen4ExpForCausalLM` 对照：prefill logits 最大误差 < 2e-3、余弦 > 0.9999，cached decode 逐 token 一致；量化格式（dense int8 / embed 打包 / int4 专家重打包）与官方 bf16 checkpoint 逐元素核对；真实 msModelSlim W4A8 checkpoint（14 shard，加载 17.4 s）在 3080 Ti 12GB + 5070 Ti 16GB 双卡按层切分（16 / 24 层）可运行；开启 `--dense-quantized` 后稳态 decode ~136 tok/s（7.1 ms/tok 中位数，显存 allocated 7.73 / 10.63 GiB），checkpoint smoke 测试（"The capital of France is" → " Paris"）通过，详见 [docs/qwen4-35b-a3b/README.md](docs/qwen4-35b-a3b/README.md)。

## 目录结构

```
tinyinfer/
├── tinyinfer/
│   ├── models/       # qwen3_5.py / qwen4.py / qwen3.py / qwen3_asr.py / qwen3_tts.py / qwen3_tts_tokenizer.py / pi05.py / whisper.py / paraformer.py / f5_tts.py / vocos.py / qwen2.py / s3tokenizer.py / campplus.py / cosyvoice2_flow.py / hift.py / paddleocr_vl.py / qwen3_vl.py / qwen_image21.py / qwen_image_vae.py / z_image.py / flux_vae.py / registry.py
│   ├── layers/       # linear.py（含 W8A8）/ attention.py / linear_attn.py / norm.py / rotary.py
│   ├── cache/        # kv_pool.py / gdn_state_pool.py / scheduler.py
│   ├── executor/     # forward_batch.py / model_runner.py
│   ├── parallel/     # context.py / comm.py / pp.py
│   ├── sampling/     # sampler.py
│   ├── vla/          # pi05_policy.py
│   ├── audio/        # whisper_transcriber.py / fbank.py / paraformer_transcriber.py / qwen3_asr_transcriber.py / f5tts_synthesizer.py / cosyvoice2_synthesizer.py / qwen3_tts_synthesizer.py
│   ├── ocr/          # paddleocr_vl.py
│   ├── image/        # qwen_image_synthesizer.py / z_image_synthesizer.py
│   ├── server/       # engine.py / tokenizer.py / http.py / pi05_http.py / whisper_http.py / asr_http.py / tts_http.py / ocr_http.py / image_http.py
│   └── utils/        # weights.py
├── examples/         # run_server.py / run_qwen4.py / run_pi05_server.py / run_whisper_server.py / run_paraformer_server.py / run_qwen3_asr_server.py / run_tts_server.py / run_ocr_server.py / run_image_server.py
├── gui/              # app.py / backend.py / static/（index.html / style.css / app.js）
├── tools/            # convert_pi05_checkpoint.py / convert_paraformer_checkpoint.py / convert_f5tts_checkpoint.py / convert_cosyvoice2_checkpoint.py / convert_qwen_image_checkpoint.py / convert_z_image_checkpoint.py / gen_pi05_reference.py
├── tests/
└── docs/plan.md      # 设计、里程碑 M0–M13、数值与实测记录
```

## 参考与致谢

模型实现、算子语义与推理流程参考了以下开源项目（仅用于语义对齐 / 数值对照，非运行时依赖）：

- [SGLang](https://github.com/sgl-project/sglang)：整体模块划分与 `forward` 签名、paged KV cache / slot 映射、Qwen3.5 模型移植与 mHC（`hyperconnection` / `hc_combine_norm`）算子语义
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer)：paged KV cache 追加、`merge_state` / base-2 LSE、RMSNorm 与门控激活等 TinyOps 算子语义
- [vLLM](https://github.com/vllm-project/vllm)：`moe_align_block_size` MoE 分块布局、`reshape_and_cache_flash` 写入语义、AWQ 打包顺序约定
- [AutoAWQ](https://github.com/casper-hansen/AutoAWQ)：AWQ int4 打包顺序与量化语义对照
- [CUTLASS](https://github.com/NVIDIA/cutlass)：TinyOps `linear` / `linear_w8a8` 的 int8 Tensor Core GEMM 后端
- [seppia](https://github.com/sfumato-ai/seppia)：Qwen4 单卡 GPU 专家缓存（pinned host + GPU LRU 槽位池）、spill MoE、fill split / shared expert 重叠、DFlash2 投机解码参考与 profile 基线
- [TinyOps](https://github.com/yunfei-liu-coding/tinyops)：全部手写算子库
- [HuggingFace transformers](https://github.com/huggingface/transformers)：Qwen3.5-4B、Qwen4Exp、Whisper-large-v3、Qwen2（CosyVoice2 LLM）、Qwen3-VL 文本塔与 PaddleOCR-VL 的参考实现与精度基准
- [HuggingFace diffusers](https://github.com/huggingface/diffusers)：Qwen-Image-2.1 与 Z-Image 的 DiT / VAE / pipeline 参考实现
- [openpi](https://github.com/Physical-Intelligence/openpi)（RUABench-Policy/upstream_deps/openpi）：pi0.5 VLA 模型结构、预处理管线与 JAX 参考输出；RUABench 提供 `ruabench.pi05.v1` 协议与 checkpoint
- [FunASR](https://github.com/modelscope/FunASR)：Paraformer-large 模型、CIF、WavFrontend / LFR / CMVN 与 fbank 语义
- [F5-TTS](https://github.com/SWivid/F5-TTS)、[Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS)、[Vocos](https://github.com/gemelo-ai/vocos)、[x-transformers](https://github.com/lucidrains/x-transformers)：F5-TTS 流匹配 DiT、CFM 调度器、RoPE 布局与 mel 声码器参考实现
- [CosyVoice](https://github.com/FunAudioLLM/CosyVoice)、[3D-Speaker](https://github.com/modelscope/3D-Speaker)：CosyVoice2 LLM / flow / HiFT 声码器、SpeechTokenizerV2（s3tokenizer）与 CAM++ 说话人编码器参考实现（并与 onnxruntime 导出对照）
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)：PaddleOCR-VL 模型（checkpoint 自带 `modeling_paddleocr_vl.py`）与图像预处理参考
- [Whisper](https://github.com/openai/whisper)：Whisper-large-v3 模型与转写流程参考（经 transformers 对照）
- [Qwen3-ASR / Qwen3-TTS](https://github.com/QwenLM/Qwen3-ASR-TTS)（`qwen-asr` / `qwen-tts` 官方包）：Qwen3-ASR 音频编码器与 prompt / 解码流程、Qwen3-TTS talker / code predictor / ECAPA-TDNN 说话人编码器 / 12 Hz speech tokenizer 解码器与声音克隆管线参考实现；Mimi 语音 tokenizer 编码器复用 transformers `MimiModel`
- [ModelScope](https://github.com/modelscope/modelscope)：预量化 / 公开 checkpoint 来源（如 `Eco-Tech/Qwen4-35B-A3B-w4a8`、`iic/CosyVoice2-0.5B`、`AI-ModelScope/whisper-large-v3`、`PaddlePaddle/PaddleOCR-VL`、`Qwen/Qwen3-ASR-1.7B`、`Qwen/Qwen3-TTS-12Hz-1.7B-Base`），Qwen4 权重为 msModelSlim W4A8 格式
- [PyTorch](https://github.com/pytorch/pytorch)：自定义算子扩展（`TORCH_LIBRARY`）与 CUDA Graph 基础设施

## 文档与 License

- [docs/plan.md](docs/plan.md)：范围、架构事实、模块划分、里程碑 M0–M13、pi0.5 / W8A8 / Whisper / Paraformer / F5-TTS / CosyVoice2 / CUDA Graph / OCR / 图像生成 / MoE 与线性注意力文本模型 细节
- [tinyops/README.md](https://github.com/yunfei-liu-coding/tinyops/blob/main/README.md)：算子库接口与语义
- [Apache-2.0](LICENSE) © 2026 yunfei-liu-coding
