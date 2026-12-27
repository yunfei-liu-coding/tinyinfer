"""PaddleOCR-VL element recognition pipeline: prompt, greedy decoding and text output.

Follows the checkpoint's README: build the chat prompt
``<|begin_of_sentence|>User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|><prompt>\\nAssistant: ``,
expand the image placeholder to ``(h/2) * (w/2)`` tokens, run the vision tower
and text prefill once, then greedily decode up to ``max_new_tokens`` tokens with
the per-layer KV cache (1-D positions offset by ``prompt_len + rope_delta``).
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import torch
from PIL import Image

from ..models.paddleocr_vl import PaddleOCRVLConfig, PaddleOCRVLModel
from ..utils.weights import iter_safetensors

TASK_PROMPTS = {
    "ocr": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
}


def _to_pil_rgb(image) -> Image.Image:
    """Accept a PIL image, path, raw bytes or numpy/torch array and return RGB PIL."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image)).convert("RGB")
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            return img.convert("RGB")
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu()
    import numpy as np

    array = np.asarray(image)
    if array.ndim == 2:
        array = array[..., None].repeat(3, axis=-1)
    if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = array.transpose(1, 2, 0)
    if array.dtype != np.uint8:
        array = np.clip(array, 0.0, 1.0) * 255.0 if array.max() <= 1.0 else array
        array = array.astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


class PaddleOCRVLRecognizer:
    """Load a PaddleOCR-VL checkpoint and recognize document elements."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        quantization: str | None = None,
        served_model_name: str | None = None,
    ) -> None:
        from transformers import AutoProcessor

        self.model_path = model_path
        self.device = torch.device(device)
        self.dtype = dtype
        self.config = PaddleOCRVLConfig.from_pretrained(model_path)
        self.model = PaddleOCRVLModel(
            self.config, dtype=dtype, device=self.device, quantization=quantization
        )
        self.model.load_weights(iter_safetensors(model_path))
        self.model.quantize_weights()
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer
        self.eos_token_id = int(self.config.eos_token_id)
        self.model_name = (
            served_model_name or os.path.basename(os.path.normpath(model_path)) or "paddleocr-vl"
        )

    @torch.no_grad()
    def recognize(
        self,
        image,
        *,
        task: str = "ocr",
        prompt: str | None = None,
        max_new_tokens: int = 1024,
    ) -> dict:
        """Recognize one image; returns ``text``, ``task``, ``prompt``, ``tokens``."""
        if prompt is None:
            if task not in TASK_PROMPTS:
                raise ValueError(
                    f"unsupported task: {task!r} (supported: {', '.join(TASK_PROMPTS)})"
                )
            prompt = TASK_PROMPTS[task]
        else:
            task = "custom"
        pil_image = _to_pil_rgb(image)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"][0].to(device=self.device)
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)
        image_grid_thw = inputs["image_grid_thw"].tolist()

        logits, past_kvs, rope_delta, prompt_len = self.model.prefill(
            input_ids, pixel_values, image_grid_thw
        )
        next_id = int(logits[0].argmax().item())
        tokens: list[int] = []
        position = prompt_len + rope_delta
        for step in range(max_new_tokens):
            if next_id == self.eos_token_id:
                break
            tokens.append(next_id)
            if step + 1 >= max_new_tokens:
                break
            logits, past_kvs = self.model.decode_step(next_id, position, past_kvs)
            position += 1
            next_id = int(logits[0].argmax().item())
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        return {"text": text, "task": task, "prompt": prompt, "tokens": tokens}
