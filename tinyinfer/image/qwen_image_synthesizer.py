"""Qwen-Image 2.1-Turbo text-to-image pipeline.

Follows diffusers' ``QwenImage21Pipeline`` text-to-image path (CFG = 1):

1. prompt template (system message + user prompt + assistant header) tokenized
   with the checkpoint's Qwen2 BPE tokenizer; the leading system-message tokens
   are dropped from the text embeddings;
2. text encoder: Qwen3-VL text tower, last decoder layer output *before* the
   final RMSNorm -> ``(1, T', 4096)`` prompt embeddings;
3. 8-step FlowMatch Euler denoising with the checkpoint's ``sample_sigmas``
   (no classifier-free guidance); the DiT caches the text prefix K/V after the
   first step (valid because text tokens are modulated from ``t = 0``);
4. packed 64-channel latents -> ``* latents_std + latents_mean`` -> single-frame
   VAE decode (RGBA in [-1, 1]) -> ``(x / 2 + 0.5)`` -> PIL image (mode RGBA).

Memory strategy: the int8 text tower (~7.6 GiB) and DiT (~7.1 GiB) do not fit
on a 12 GiB card together.  With ``offload=True`` (default) both live in CPU
RAM and are moved to the GPU only while their stage runs; the VAE (~0.7 GiB)
stays resident.
"""
from __future__ import annotations

import json
import os

import torch
from PIL import Image
from tokenizers import Tokenizer

from ..models.qwen3_vl import (
    Qwen3VLTextConfig,
    Qwen3VLTextModel,
    normalize_quantization,
)
from ..models.qwen_image21 import QwenImage21Config, QwenImage21Transformer
from ..models.qwen_image_vae import QwenImageVAEConfig, QwenImageVAEDecoder
from ..utils.weights import iter_safetensors

SYS_PROMPT = "Comprehend and analyze the provided prompt."
SYSTEM_PREFIX = f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
PROMPT_TEMPLATE = (
    f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
    "<|im_start|>user\n{prompt}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
VAE_SCALE_FACTOR = 16
PIXEL_MULTIPLE = 2 * VAE_SCALE_FACTOR  # 2x the VAE spatial compression


def _module_bytes(module: torch.nn.Module) -> int:
    total = sum(p.numel() * p.element_size() for p in module.parameters())
    total += sum(
        b.numel() * b.element_size()
        for b in module.buffers()
        if b is not None and (b.is_floating_point() or b.dtype == torch.int8)
    )
    return total


class QwenImageSynthesizer:
    """Load a converted Qwen-Image 2.1 checkpoint and generate PIL images."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        quantization: str | None = None,
        served_model_name: str | None = None,
        seed: int | None = None,
        sigmas: list[float] | None = None,
        use_kv_cache: bool = True,
        offload: bool = True,
    ) -> None:
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        self.model_path = model_path
        self.device = torch.device(device)
        self.dtype = dtype
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            self.config = json.load(f)
        model_type = self.config.get("model_type", "qwen_image21")
        if model_type != "qwen_image21":
            raise ValueError(f"unsupported model_type: {model_type!r}")
        self.quantization = normalize_quantization(
            quantization or self.config.get("quantization")
        )
        self.offload = bool(offload)

        processor_dir = os.path.join(model_path, self.config.get("processor_dir", "processor"))
        self.tokenizer = Tokenizer.from_file(os.path.join(processor_dir, "tokenizer.json"))
        self._drop_idx = len(self.tokenizer.encode(SYSTEM_PREFIX).ids)

        # Text tower: built and loaded on CPU (bf16 weights are ~15 GiB).
        text_cfg = Qwen3VLTextConfig.from_dict(self.config["text_encoder"])
        self.text_encoder = Qwen3VLTextModel(
            text_cfg, dtype=dtype, device="cpu", quantization=self.quantization
        )
        self.text_encoder.load_weights(
            iter_safetensors(os.path.join(model_path, self.config.get("text_encoder_dir", "text_encoder")))
        )
        self.text_encoder.quantize_weights()
        self.text_encoder.eval()

        dit_cfg = QwenImage21Config.from_dict(self.config["transformer"])
        self.transformer = QwenImage21Transformer(
            dit_cfg, dtype=dtype, device="cpu", quantization=self.quantization
        )
        self.transformer.load_weights(
            iter_safetensors(os.path.join(model_path, self.config.get("transformer_dir", "transformer")))
        )
        self.transformer.quantize_weights()
        self.transformer.eval()

        vae_cfg = QwenImageVAEConfig.from_dict(self.config["vae"])
        self.vae = QwenImageVAEDecoder(vae_cfg, dtype=dtype, device="cpu")
        self.vae.load_weights(
            iter_safetensors(os.path.join(model_path, self.config.get("vae_dir", "vae")))
        )
        self.vae.eval()

        self.vae_scale_factor = int(self.config.get("vae_scale_factor", VAE_SCALE_FACTOR))
        self.latent_channels = int(self.config.get("latent_channels", vae_cfg.z_dim))
        if self.latent_channels != self.transformer.config.in_channels:
            raise ValueError(
                f"latent_channels={self.latent_channels} does not match transformer "
                f"in_channels={self.transformer.config.in_channels}"
            )
        if self.latent_channels != vae_cfg.z_dim:
            raise ValueError(
                f"latent_channels={self.latent_channels} does not match vae z_dim={vae_cfg.z_dim}"
            )
        self.sigmas = [float(s) for s in (self.config.get("sample_sigmas", []) if sigmas is None else sigmas)]
        if not self.sigmas:
            raise ValueError("no sampling sigmas: pass sigmas= or provide sample_sigmas in config.json")
        if any(s <= 0.0 for s in self.sigmas) or any(
            a <= b for a, b in zip(self.sigmas[:-1], self.sigmas[1:])
        ):
            raise ValueError("sigmas must be positive and strictly decreasing")
        self.use_kv_cache = bool(use_kv_cache)

        self._latents_mean = torch.tensor(vae_cfg.latents_mean, dtype=dtype, device=self.device)
        self._latents_std = torch.tensor(vae_cfg.latents_std, dtype=dtype, device=self.device)
        if self._latents_mean.numel() != self.latent_channels or self._latents_std.numel() != self.latent_channels:
            raise ValueError("latents_mean / latents_std must have latent_channels entries")

        self._check_memory()
        self.vae.to(self.device)
        if not self.offload:
            self.text_encoder.to(self.device)
            self.transformer.to(self.device)
        self.seed = seed
        self.model_name = (
            served_model_name
            or os.path.basename(os.path.normpath(model_path))
            or "qwen-image-2.1-turbo"
        )

    # ------------------------------------------------------------------ setup
    def _check_memory(self) -> None:
        if self.device.type != "cuda":
            return
        total = torch.cuda.get_device_properties(self.device).total_memory
        text_bytes = _module_bytes(self.text_encoder)
        dit_bytes = _module_bytes(self.transformer)
        vae_bytes = _module_bytes(self.vae)
        stage_bytes = max(text_bytes, dit_bytes) if self.offload else text_bytes + dit_bytes
        needed = stage_bytes + vae_bytes
        if needed > total * 0.9:
            raise ValueError(
                f"{self.model_name}: weights need {needed / 2**30:.1f} GiB on {self.device} "
                f"(text encoder {text_bytes / 2**30:.1f}, transformer {dit_bytes / 2**30:.1f}, "
                f"vae {vae_bytes / 2**30:.1f}) but the device has {total / 2**30:.1f} GiB; "
                "use quantization='w8a8' or the W8A8 checkpoint"
            )

    # ------------------------------------------------------------------ stages
    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> torch.Tensor:
        """Prompt -> text embeddings ``(1, T', hidden)`` on the device."""
        text = PROMPT_TEMPLATE.format(prompt=prompt if prompt else " ")
        ids = self.tokenizer.encode(text).ids
        if len(ids) <= self._drop_idx:
            raise ValueError("prompt produced no tokens after the system prefix")
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        if self.offload:
            self.text_encoder.to(self.device)
        try:
            hidden = self.text_encoder(input_ids)
        finally:
            if self.offload:
                self.text_encoder.to("cpu")
        return hidden[:, self._drop_idx :].contiguous()

    def _normalize_size(self, height: int, width: int) -> tuple[int, int]:
        if height <= 0 or width <= 0:
            raise ValueError("height and width must be positive")
        multiple = 2 * self.vae_scale_factor
        height = int(height) // multiple * multiple
        width = int(width) // multiple * multiple
        if height <= 0 or width <= 0:
            raise ValueError(f"height and width must be at least {multiple} pixels")
        return height, width

    def _initial_latents(
        self, height: int, width: int, seed: int | None
    ) -> torch.Tensor:
        h_lat = height // self.vae_scale_factor
        w_lat = width // self.vae_scale_factor
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn(
            (1, self.latent_channels, h_lat, w_lat),
            generator=generator,
            device="cpu",
            dtype=self.dtype,
        )
        latents = noise.to(self.device)
        return latents.reshape(1, self.latent_channels, h_lat * w_lat).transpose(1, 2).contiguous()

    @torch.no_grad()
    def sample_latents(
        self,
        prompt_embeds: torch.Tensor,
        height: int,
        width: int,
        *,
        seed: int | None = None,
        latents: torch.Tensor | None = None,
        use_kv_cache: bool | None = None,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Denoise packed latents ``(1, H_lat * W_lat, 64)`` with the Euler solver."""
        height, width = self._normalize_size(height, width)
        h_lat = height // self.vae_scale_factor
        w_lat = width // self.vae_scale_factor
        img_shape = (h_lat, w_lat)
        if latents is None:
            latents = self._initial_latents(height, width, self.seed if seed is None else seed)
        else:
            latents = latents.to(device=self.device, dtype=self.dtype)
            if latents.shape[1] != h_lat * w_lat:
                raise ValueError(
                    f"latents have {latents.shape[1]} tokens but {height}x{width} needs {h_lat * w_lat}"
                )
        use_cache = self.use_kv_cache if use_kv_cache is None else use_kv_cache
        use_cache = use_cache and self.transformer.config.causal_condition
        cache = (
            [[None, None] for _ in range(self.transformer.config.num_layers)]
            if use_cache
            else None
        )
        sigmas = torch.tensor(self.sigmas + [0.0], dtype=torch.float32, device=self.device)
        if self.offload:
            self.transformer.to(self.device)
        try:
            for step in range(len(self.sigmas)):
                if use_cache:
                    kv_mode = "extract" if step == 0 else "cached"
                else:
                    kv_mode = None
                # diffusers passes ``timestep = (sigma * 1000).to(dtype) / 1000``,
                # i.e. the sigma itself after one bf16 rounding of ``sigma * 1000``.
                timestep = (sigmas[step] * 1000.0).expand(1).to(self.dtype) / 1000.0
                noise_pred = self.transformer(
                    latents,
                    prompt_embeds,
                    timestep,
                    img_shape,
                    kv_cache=cache,
                    kv_mode=kv_mode,
                )
                dt = sigmas[step + 1] - sigmas[step]
                latents = (latents.float() + dt * noise_pred).to(noise_pred.dtype)
        finally:
            if self.offload:
                self.transformer.to("cpu")
        return latents, img_shape

    @torch.no_grad()
    def decode_latents(
        self, latents: torch.Tensor, img_shape: tuple[int, int]
    ) -> Image.Image:
        """Decode packed latents to an RGBA PIL image."""
        h_lat, w_lat = img_shape
        latents = latents.to(device=self.device, dtype=self.dtype)
        latents = latents.transpose(1, 2).reshape(
            1, self.latent_channels, h_lat, w_lat
        )
        latents = (
            latents * self._latents_std.view(1, -1, 1, 1)
            + self._latents_mean.view(1, -1, 1, 1)
        )
        image = self.vae.decode(latents)
        image = (image * 0.5 + 0.5).clamp(0.0, 1.0)
        array = image[0].permute(1, 2, 0).float().cpu().numpy()
        array = (array * 255.0).round().astype("uint8")
        return Image.fromarray(array)

    # ------------------------------------------------------------------ generate
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        *,
        height: int = 1024,
        width: int = 1024,
        seed: int | None = None,
        num_images: int = 1,
        steps: int | None = None,
        use_kv_cache: bool | None = None,
        latents: torch.Tensor | None = None,
    ) -> list[Image.Image]:
        """Generate ``num_images`` RGBA images for ``prompt`` (seed ``seed + i`` per image)."""
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if num_images <= 0:
            raise ValueError("num_images must be positive")
        if steps is not None and int(steps) != len(self.sigmas):
            raise ValueError(
                f"Qwen-Image 2.1-Turbo uses a fixed {len(self.sigmas)}-step schedule "
                f"(got steps={steps})"
            )
        height, width = self._normalize_size(height, width)
        prompt_embeds = self.encode_prompt(prompt)
        images: list[Image.Image] = []
        for index in range(num_images):
            image_seed = None if seed is None else int(seed) + index
            final_latents, img_shape = self.sample_latents(
                prompt_embeds,
                height,
                width,
                seed=image_seed,
                latents=latents if index == 0 else None,
                use_kv_cache=use_kv_cache,
            )
            images.append(self.decode_latents(final_latents, img_shape))
        return images
