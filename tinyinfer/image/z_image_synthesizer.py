"""Z-Image / Z-Image-Turbo text-to-image pipeline.

Follows diffusers' ``ZImagePipeline`` text-to-image path:

1. the user prompt is wrapped in the Qwen3 chat template
   (``<|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n``,
   truncated to 512 tokens) and tokenized with the checkpoint's Qwen2 BPE
   tokenizer; padding is unnecessary because attention is causal;
2. text encoder: Qwen3-4B tower with the last decoder layer dropped, i.e. the
   second-to-last hidden state (``hidden_states[-2]``) without the final
   RMSNorm -> ``(1, T, 2560)`` caption embeddings;
3. static-shift FlowMatch Euler denoising (8 steps by default): raw sigmas
   ``linspace(1, 1/n, n)`` are shifted with ``shift = 3``
   (``3s / (1 + 2s)``), a terminal 0 is appended, the DiT is called at
   ``t = (1000 - 1000*sigma) / 1000`` and its output is negated before the
   Euler step ``x += (sigma_next - sigma) * (-pred)``.  Turbo uses
   ``guidance_scale = 0`` (no CFG); with ``guidance_scale > 0`` the optional
   CFG branch follows diffusers exactly:
   ``pred = pos + g * (pos - neg)`` with optional global-norm clipping
   (``cfg_normalization``) and early-step cutoff (``cfg_truncation``);
4. latents ``(1, 16, H/8, W/8)`` -> ``latents / 0.3611 + 0.1159`` -> Flux
   16-channel VAE decoder (bfloat16, no upcast) -> ``(x / 2 + 0.5)`` ->
   RGB PIL image.

Memory strategy: the int8 text tower (~4.4 GiB) and DiT (~5.8 GiB) are moved
to the GPU only while their stage runs when ``offload=True`` (default); the
VAE (~0.1 GiB) stays resident.
"""
from __future__ import annotations

import json
import os

import torch
from PIL import Image
from tokenizers import Tokenizer

from ..models.flux_vae import FluxVAEConfig, FluxVAEDecoder
from ..models.qwen3 import Qwen3Config, Qwen3TextModel
from ..models.qwen3_vl import normalize_quantization
from ..models.z_image import ZImageConfig, ZImageTransformer
from ..utils.weights import iter_safetensors

PROMPT_TEMPLATE = (
    "<|im_start|>user\n{prompt}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
DEFAULT_STEPS = 8
DEFAULT_SHIFT = 3.0
MAX_SEQUENCE_LENGTH = 512


def _module_bytes(module: torch.nn.Module) -> int:
    total = sum(p.numel() * p.element_size() for p in module.parameters())
    total += sum(
        b.numel() * b.element_size()
        for b in module.buffers()
        if b is not None and (b.is_floating_point() or b.dtype == torch.int8)
    )
    return total


class ZImageSynthesizer:
    """Load a converted Z-Image checkpoint and generate PIL images."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        quantization: str | None = None,
        served_model_name: str | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        negative_prompt: str | None = None,
        cfg_normalization: float | None = None,
        cfg_truncation: float | None = None,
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
        model_type = self.config.get("model_type", "z_image")
        if model_type != "z_image":
            raise ValueError(f"unsupported model_type: {model_type!r}")
        self.quantization = normalize_quantization(
            quantization or self.config.get("quantization")
        )
        self.offload = bool(offload)

        tokenizer_dir = os.path.join(model_path, self.config.get("tokenizer_dir", "tokenizer"))
        self.tokenizer = Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))
        self.max_sequence_length = int(
            self.config.get("max_sequence_length", MAX_SEQUENCE_LENGTH)
        )

        # Text tower: Qwen3-4B, layers 0..34 only (hidden_states[-2]).
        text_cfg = Qwen3Config.from_dict(self.config["text_encoder"])
        self.text_encoder = Qwen3TextModel(
            text_cfg, dtype=dtype, device="cpu", quantization=self.quantization
        )
        self.text_encoder.load_weights(
            iter_safetensors(
                os.path.join(model_path, self.config.get("text_encoder_dir", "text_encoder"))
            )
        )
        self.text_encoder.quantize_weights()
        self.text_encoder.eval()

        dit_cfg = ZImageConfig.from_dict(self.config["transformer"])
        self.transformer = ZImageTransformer(
            dit_cfg, dtype=dtype, device="cpu", quantization=self.quantization
        )
        self.transformer.load_weights(
            iter_safetensors(
                os.path.join(model_path, self.config.get("transformer_dir", "transformer"))
            )
        )
        self.transformer.quantize_weights()
        self.transformer.eval()

        vae_cfg = FluxVAEConfig.from_dict(self.config["vae"])
        self.vae = FluxVAEDecoder(vae_cfg, dtype=dtype, device="cpu")
        self.vae.load_weights(
            iter_safetensors(os.path.join(model_path, self.config.get("vae_dir", "vae")))
        )
        self.vae.eval()

        self.vae_scale_factor = int(
            self.config.get("vae_scale_factor", vae_cfg.vae_scale_factor)
        )
        if self.vae_scale_factor != vae_cfg.vae_scale_factor:
            raise ValueError(
                f"vae_scale_factor={self.vae_scale_factor} does not match VAE "
                f"block_out_channels ({vae_cfg.vae_scale_factor})"
            )
        self.latent_channels = int(
            self.config.get("latent_channels", vae_cfg.latent_channels)
        )
        if self.latent_channels != self.transformer.config.in_channels:
            raise ValueError(
                f"latent_channels={self.latent_channels} does not match transformer "
                f"in_channels={self.transformer.config.in_channels}"
            )
        if self.latent_channels != vae_cfg.latent_channels:
            raise ValueError(
                f"latent_channels={self.latent_channels} does not match VAE "
                f"latent_channels={vae_cfg.latent_channels}"
            )
        if text_cfg.hidden_size != self.transformer.config.cap_feat_dim:
            raise ValueError(
                f"text hidden_size={text_cfg.hidden_size} does not match transformer "
                f"cap_feat_dim={self.transformer.config.cap_feat_dim}"
            )
        self.patch_size = self.transformer.config.patch_size
        self.pixel_multiple = self.vae_scale_factor * self.patch_size
        self.vae_scaling_factor = float(
            self.config.get("scaling_factor", vae_cfg.scaling_factor)
        )
        self.vae_shift_factor = float(self.config.get("shift_factor", vae_cfg.shift_factor))

        self.shift = float(self.config.get("shift", DEFAULT_SHIFT))
        self.num_inference_steps = int(
            self.config.get("num_inference_steps", DEFAULT_STEPS)
            if num_inference_steps is None
            else num_inference_steps
        )
        if self.num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        self.guidance_scale = float(
            self.config.get("guidance_scale", 0.0)
            if guidance_scale is None
            else guidance_scale
        )
        self.negative_prompt = str(
            self.config.get("negative_prompt", "")
            if negative_prompt is None
            else negative_prompt
        )
        self.cfg_normalization = float(
            self.config.get("cfg_normalization", 0.0)
            if cfg_normalization is None
            else cfg_normalization
        )
        self.cfg_truncation = float(
            self.config.get("cfg_truncation", 1.0)
            if cfg_truncation is None
            else cfg_truncation
        )

        self._check_memory()
        self.vae.to(self.device)
        if not self.offload:
            self.text_encoder.to(self.device)
            self.transformer.to(self.device)
        self.seed = seed
        self.model_name = (
            served_model_name
            or os.path.basename(os.path.normpath(model_path))
            or "z-image-turbo"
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
        """Prompt -> caption embeddings ``(1, T, hidden)`` on the device (no padding)."""
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        text = PROMPT_TEMPLATE.format(prompt=prompt)
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) > self.max_sequence_length:
            ids = ids[: self.max_sequence_length]
        if not ids:
            raise ValueError("prompt produced no tokens")
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        if self.offload:
            self.text_encoder.to(self.device)
        try:
            hidden = self.text_encoder(input_ids)
        finally:
            if self.offload:
                self.text_encoder.to("cpu")
        return hidden.contiguous()

    def _normalize_size(self, height: int, width: int) -> tuple[int, int]:
        if height <= 0 or width <= 0:
            raise ValueError("height and width must be positive")
        multiple = self.pixel_multiple
        height = int(height) // multiple * multiple
        width = int(width) // multiple * multiple
        if height <= 0 or width <= 0:
            raise ValueError(f"height and width must be at least {multiple} pixels")
        return height, width

    def _resolve_steps(self, steps: int | None) -> int:
        if steps is None:
            return self.num_inference_steps
        steps = int(steps)
        if steps <= 0:
            raise ValueError("steps must be positive")
        return steps

    def _sigmas(self, steps: int) -> torch.Tensor:
        """Static-shift FlowMatch sigmas (fp32, length ``steps + 1``, terminal 0)."""
        base = torch.linspace(1.0, 1.0 / steps, steps, dtype=torch.float32)
        shifted = self.shift * base / (1.0 + (self.shift - 1.0) * base)
        return torch.cat([shifted, torch.zeros(1, dtype=torch.float32)])

    def _initial_latents(self, h_lat: int, w_lat: int, seed: int | None) -> torch.Tensor:
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn(
            (1, self.latent_channels, h_lat, w_lat),
            generator=generator,
            device="cpu",
            dtype=torch.float32,
        )
        return noise.to(self.device)

    @torch.no_grad()
    def sample_latents(
        self,
        prompt_embeds: torch.Tensor,
        height: int,
        width: int,
        *,
        steps: int | None = None,
        seed: int | None = None,
        latents: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        guidance_scale: float | None = None,
        cfg_normalization: float | None = None,
        cfg_truncation: float | None = None,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Denoise latents ``(1, 16, H/8, W/8)`` in fp32 with the Euler solver."""
        height, width = self._normalize_size(height, width)
        h_lat = height // self.vae_scale_factor
        w_lat = width // self.vae_scale_factor
        img_shape = (h_lat, w_lat)
        if latents is None:
            latents = self._initial_latents(h_lat, w_lat, self.seed if seed is None else seed)
        else:
            latents = latents.to(device=self.device, dtype=torch.float32)
            if latents.ndim == 3:
                latents = latents.unsqueeze(0)
            expected = (1, self.latent_channels, h_lat, w_lat)
            if tuple(latents.shape) != expected:
                raise ValueError(
                    f"latents have shape {tuple(latents.shape)}, expected {expected}"
                )
        num_steps = self._resolve_steps(steps)
        sigmas = self._sigmas(num_steps).to(self.device)
        g = self.guidance_scale if guidance_scale is None else float(guidance_scale)
        cfg_norm = (
            self.cfg_normalization
            if cfg_normalization is None
            else float(cfg_normalization)
        )
        cfg_trunc = (
            self.cfg_truncation if cfg_truncation is None else float(cfg_truncation)
        )
        apply_cfg = g > 0.0
        if apply_cfg and negative_prompt_embeds is None:
            raise ValueError("guidance_scale > 0 requires negative_prompt_embeds")
        if self.offload:
            self.transformer.to(self.device)
        try:
            for index in range(num_steps):
                sigma = sigmas[index]
                sigma_next = sigmas[index + 1]
                t = sigma * 1000.0
                t_in = (1000.0 - t) / 1000.0
                current_g = g
                if apply_cfg and cfg_trunc <= 1.0 and float(t_in) > cfg_trunc:
                    current_g = 0.0
                latents_in = latents.to(self.dtype)
                pos = self.transformer(latents_in, prompt_embeds, t_in).float()
                if apply_cfg and current_g > 0.0:
                    neg = self.transformer(
                        latents_in, negative_prompt_embeds, t_in
                    ).float()
                    pred = pos + current_g * (pos - neg)
                    if cfg_norm > 0.0:
                        ori_norm = torch.linalg.vector_norm(pos)
                        new_norm = torch.linalg.vector_norm(pred)
                        max_norm = ori_norm * cfg_norm
                        if new_norm > max_norm:
                            pred = pred * (max_norm / new_norm)
                else:
                    pred = pos
                dt = sigma_next - sigma
                latents = latents + dt * (-pred)
        finally:
            if self.offload:
                self.transformer.to("cpu")
        return latents, img_shape

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor) -> Image.Image:
        """Decode latents ``(1, 16, H/8, W/8)`` to an RGB PIL image."""
        latents = latents.to(device=self.device, dtype=self.dtype)
        latents = (latents / self.vae_scaling_factor) + self.vae_shift_factor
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
        guidance_scale: float | None = None,
        negative_prompt: str | None = None,
        cfg_normalization: float | None = None,
        cfg_truncation: float | None = None,
        latents: torch.Tensor | None = None,
    ) -> list[Image.Image]:
        """Generate ``num_images`` RGB images for ``prompt`` (seed ``seed + i`` per image)."""
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if num_images <= 0:
            raise ValueError("num_images must be positive")
        height, width = self._normalize_size(height, width)
        num_steps = self._resolve_steps(steps)
        g = self.guidance_scale if guidance_scale is None else float(guidance_scale)
        prompt_embeds = self.encode_prompt(prompt)
        negative_prompt_embeds = None
        if g > 0.0:
            neg = self.negative_prompt if negative_prompt is None else negative_prompt
            if not isinstance(neg, str):
                raise TypeError("negative_prompt must be a string")
            negative_prompt_embeds = self.encode_prompt(neg)
        images: list[Image.Image] = []
        for index in range(num_images):
            image_seed = None if seed is None else int(seed) + index
            final_latents, _ = self.sample_latents(
                prompt_embeds,
                height,
                width,
                steps=num_steps,
                seed=image_seed,
                latents=latents if index == 0 else None,
                negative_prompt_embeds=negative_prompt_embeds,
                guidance_scale=g,
                cfg_normalization=cfg_normalization,
                cfg_truncation=cfg_truncation,
            )
            images.append(self.decode_latents(final_latents))
        return images
