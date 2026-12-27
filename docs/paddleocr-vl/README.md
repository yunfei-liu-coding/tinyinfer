# PaddleOCR-VL

OCR / 表格 / 公式 / 图表识别模型（视觉编码器 + 多模态位置编码 + 增量 KV cache 贪心解码），提供 `/v1/ocr` 服务。

## 下载模型

ModelScope `PaddlePaddle/PaddleOCR-VL`（`model.safetensors` 1.92 GB + 配置 / 处理器 / tokenizer 文件）：

```python
from modelscope import snapshot_download

snapshot_download("PaddlePaddle/PaddleOCR-VL", local_dir=r"D:\models\PaddleOCR-VL")
```

## 启动服务

```bash
python examples/run_ocr_server.py --model-path D:/models/PaddleOCR-VL --port 8782
# 可选 --quantization w8a8 现场量化（权重 1.69 → 0.95 GiB；此 0.9B 模型解码为访存瓶颈，W8A8 略慢于 bf16）
```

参数：`--host`、`--port`（默认 8782）、`--device`（`cuda:0`）、`--dtype`（`bfloat16`）、
`--quantization w8a8`、`--served-model-name`。

## 调用

```bash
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

输入为单张图片（PNG / JPEG 等任意 PIL 可读格式），按元素级识别输出文本 / Markdown / LaTeX。

## 实测（RTX 3080 Ti 12GB）

| 指标 | bf16 | W8A8 |
|---|---|---|
| 权重显存 / 加载 | 1.69 GiB / 5.4 s | 0.95 GiB / 2.6 s |
| 单图识别（640×200，34 token） | 0.28 s | 0.35 s |
| 单图识别（1024×768，475 token） | 3.68 s | 3.96 s |

细节见 [docs/plan.md](../plan.md) 第 16 节。
