"""Wan2.2-TI2V-5B text/image-to-video pipeline (W8A8 DiT + W8A8 UMT5 + bf16 VAE).

Follows diffusers' ``WanPipeline`` / ``WanImageToVideoPipeline`` paths for the
5B TI2V model (``expand_timesteps=True``):

1. prompt cleaning (ftfy + html.unescape + whitespace) and T5 tokenization
   (``</s>`` appended, truncated to 511 tokens + EOS);
2. text encoder: UMT5-XXL encoder on the real (unpadded) tokens -> last hidden
   states zero-padded to ``max_sequence_length=512``;
3. image-to-video: the first frame is resized to the output size (PIL LANCZOS),
   normalized to [-1, 1], encoded by the 3-D causal VAE encoder to the posterior
   mean and normalized to ``(z - latents_mean) / latents_std``; latent frame 0 is
   pinned to that condition through ``first_frame_mask`` and gets timestep 0
   in the per-token timestep vector;
4. 50-step UniPC multistep denoising (flow sigmas with ``flow_shift=5``):
   each step calls the 3-D DiT with a per-token timestep ``(B, num_tokens)``
   (``expand_timesteps``), CFG ``neg + g * (pos - neg)`` for ``g > 1``;
5. latents ``(1, 48, T, H/16, W/16)`` -> ``latents / (1/std) + mean`` -> 3-D
   causal VAE decoder (bf16, frame-by-frame with feature cache) -> RGB frames.

Memory strategy: the int8 UMT5 (~6.7 GiB) and int8 DiT (~5.1 GiB) live in CPU
RAM and are moved to the GPU only while their stage runs when ``offload=True``
(default); the bf16 VAE (~1.0 GiB) stays resident.
"""
from __future__ import annotations

import html
import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tokenizers import Tokenizer

from ..models.qwen3_vl import normalize_quantization
from ..models.umt5 import UMT5Config, UMT5EncoderModel
from ..models.wan2_2 import Wan22Transformer, Wan22TransformerConfig
from ..models.wan_vae import WanVAE, WanVAEConfig
from ..sampling.unipc import UniPCConfig, UniPCMultistepScheduler
from ..utils.weights import iter_safetensors

DEFAULT_NEGATIVE_PROMPT = ""
DEFAULT_STEPS = 50
DEFAULT_GUIDANCE_SCALE = 5.0
DEFAULT_HEIGHT = 480
DEFAULT_WIDTH = 832
DEFAULT_NUM_FRAMES = 81
MAX_SEQUENCE_LENGTH = 512


def _module_bytes(module: torch.nn.Module) -> int:
    total = sum(p.numel() * p.element_size() for p in module.parameters())
    total += sum(
        b.numel() * b.element_size()
        for b in module.buffers()
        if b is not None and (b.is_floating_point() or b.dtype == torch.int8)
    )
    return total


def prompt_clean(text: str) -> str:
    """Same cleanup as diffusers ``WanPipeline._get_t5_prompt_embeds``."""
    try:
        import ftfy

        text = ftfy.fix_text(text)
    except ImportError:
        pass
    text = html.unescape(html.unescape(text))
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class Wan22Synthesizer:
    """Load a converted Wan2.2-TI2V-5B checkpoint and generate video frames."""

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
        model_type = self.config.get("model_type", "wan2_2")
        if model_type != "wan2_2":
            raise ValueError(f"unsupported model_type: {model_type!r}")
        self.quantization = normalize_quantization(
            quantization or self.config.get("quantization")
        )
        self.offload = bool(offload)

        tokenizer_dir = os.path.join(model_path, self.config.get("tokenizer_dir", "tokenizer"))
        self.tokenizer = Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))
        eos_id = self.tokenizer.token_to_id("</s>")
        self.eos_token_id = int(eos_id) if eos_id is not None else 1
        self.max_sequence_length = int(
            self.config.get("max_sequence_length", MAX_SEQUENCE_LENGTH)
        )
        if self.max_sequence_length <= 1:
            raise ValueError("max_sequence_length must be > 1")

        text_cfg = UMT5Config.from_dict(self.config["text_encoder"])
        self.text_encoder = UMT5EncoderModel(
            text_cfg, dtype=dtype, device="cpu", quantization=self.quantization
        )
        self.text_encoder.load_weights(
            iter_safetensors(
                os.path.join(model_path, self.config.get("text_encoder_dir", "text_encoder"))
            )
        )
        self.text_encoder.quantize_weights()
        self.text_encoder.eval()

        dit_cfg = Wan22TransformerConfig.from_dict(self.config["transformer"])
        self.transformer = Wan22Transformer(
            dit_cfg, dtype=dtype, device="cpu", quantization=self.quantization
        )
        self.transformer.load_weights(
            iter_safetensors(
                os.path.join(model_path, self.config.get("transformer_dir", "transformer"))
            )
        )
        self.transformer.quantize_weights()
        self.transformer.eval()

        vae_cfg = WanVAEConfig.from_dict(self.config["vae"])
        self.vae = WanVAE(vae_cfg, dtype=dtype, device="cpu")
        self.vae.load_weights(
            iter_safetensors(os.path.join(model_path, self.config.get("vae_dir", "vae")))
        )
        self.vae.eval()

        self.vae_scale_factor_temporal = int(
            self.config.get("vae_scale_factor_temporal", vae_cfg.scale_factor_temporal)
        )
        self.vae_scale_factor_spatial = int(
            self.config.get("vae_scale_factor_spatial", vae_cfg.scale_factor_spatial)
        )
        if self.vae_scale_factor_temporal != vae_cfg.scale_factor_temporal:
            raise ValueError(
                f"vae_scale_factor_temporal={self.vae_scale_factor_temporal} does not match VAE "
                f"scale_factor_temporal={vae_cfg.scale_factor_temporal}"
            )
        if self.vae_scale_factor_spatial != vae_cfg.scale_factor_spatial:
            raise ValueError(
                f"vae_scale_factor_spatial={self.vae_scale_factor_spatial} does not match VAE "
                f"scale_factor_spatial={vae_cfg.scale_factor_spatial}"
            )
        self.latent_channels = int(self.config.get("latent_channels", vae_cfg.z_dim))
        if self.latent_channels != self.transformer.config.in_channels:
            raise ValueError(
                f"latent_channels={self.latent_channels} does not match transformer "
                f"in_channels={self.transformer.config.in_channels}"
            )
        if self.latent_channels != vae_cfg.z_dim:
            raise ValueError(
                f"latent_channels={self.latent_channels} does not match VAE z_dim={vae_cfg.z_dim}"
            )
        if text_cfg.d_model != self.transformer.config.text_dim:
            raise ValueError(
                f"text encoder d_model={text_cfg.d_model} does not match transformer "
                f"text_dim={self.transformer.config.text_dim}"
            )
        if len(vae_cfg.latents_mean) != self.latent_channels or len(vae_cfg.latents_std) != self.latent_channels:
            raise ValueError(
                f"VAE latents_mean/latents_std must have {self.latent_channels} entries"
            )
        self.patch_size = self.transformer.config.patch_size
        self.pixel_multiple = self.vae_scale_factor_spatial * self.patch_size[1]
        if self.patch_size[1] != self.patch_size[2]:
            raise ValueError("only square spatial patch_size is supported")

        mean = torch.tensor(vae_cfg.latents_mean, dtype=dtype)
        std = torch.tensor(vae_cfg.latents_std, dtype=dtype)
        self._latents_mean = mean.view(1, -1, 1, 1, 1).to(self.device)
        self._latents_inv_std = (1.0 / std).view(1, -1, 1, 1, 1).to(self.device)
        mean_f32 = torch.tensor(vae_cfg.latents_mean, dtype=torch.float32)
        std_f32 = torch.tensor(vae_cfg.latents_std, dtype=torch.float32)
        self._latents_mean_f32 = mean_f32.view(1, -1, 1, 1, 1).to(self.device)
        self._latents_inv_std_f32 = (1.0 / std_f32).view(1, -1, 1, 1, 1).to(self.device)

        self.scheduler_config = UniPCConfig.from_dict(
            self.config.get("scheduler", {"flow_shift": self.config.get("flow_shift", 5.0)})
        )

        self.num_inference_steps = int(
            self.config.get("num_inference_steps", DEFAULT_STEPS)
            if num_inference_steps is None
            else num_inference_steps
        )
        if self.num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        self.guidance_scale = float(
            self.config.get("guidance_scale", DEFAULT_GUIDANCE_SCALE)
            if guidance_scale is None
            else guidance_scale
        )
        self.negative_prompt = str(
            self.config.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT)
            if negative_prompt is None
            else negative_prompt
        )
        self.default_height = int(self.config.get("height", DEFAULT_HEIGHT))
        self.default_width = int(self.config.get("width", DEFAULT_WIDTH))
        self.default_num_frames = int(self.config.get("num_frames", DEFAULT_NUM_FRAMES))

        self._check_memory()
        self.vae.to(self.device)
        if not self.offload:
            self.text_encoder.to(self.device)
            self.transformer.to(self.device)
        self.seed = seed
        self.model_name = (
            served_model_name
            or os.path.basename(os.path.normpath(model_path))
            or "wan2.2-ti2v-5b"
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
                "use the W8A8 checkpoint"
            )

    # ------------------------------------------------------------------ stages
    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> torch.Tensor:
        """Prompt -> UMT5 embeddings ``(1, max_sequence_length, d_model)`` on device."""
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        clean = prompt_clean(prompt)
        ids = self.tokenizer.encode(clean, add_special_tokens=False).ids
        if len(ids) > self.max_sequence_length - 1:
            ids = ids[: self.max_sequence_length - 1]
        ids = ids + [self.eos_token_id]
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        if self.offload:
            self.text_encoder.to(self.device)
        try:
            hidden = self.text_encoder(input_ids)
        finally:
            if self.offload:
                self.text_encoder.to("cpu")
        pad_len = self.max_sequence_length - hidden.shape[1]
        if pad_len > 0:
            hidden = F.pad(hidden, (0, 0, 0, pad_len))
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

    def _normalize_frames(self, num_frames: int) -> int:
        num_frames = int(num_frames)
        if num_frames <= 0:
            raise ValueError("num_frames must be positive")
        temporal = self.vae_scale_factor_temporal
        if num_frames % temporal != 1:
            num_frames = num_frames // temporal * temporal + 1
        return max(num_frames, 1)

    def _resolve_steps(self, steps: int | None) -> int:
        if steps is None:
            return self.num_inference_steps
        steps = int(steps)
        if steps <= 0:
            raise ValueError("steps must be positive")
        return steps

    def _initial_latents(
        self, t_lat: int, h_lat: int, w_lat: int, seed: int | None
    ) -> torch.Tensor:
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn(
            (1, self.latent_channels, t_lat, h_lat, w_lat),
            generator=generator,
            device="cpu",
            dtype=torch.float32,
        )
        return noise.to(self.device)

    @torch.no_grad()
    def encode_image_condition(self, image: Image.Image, height: int, width: int) -> torch.Tensor:
        """First-frame image -> normalized latent condition ``(1, C, 1, H/16, W/16)`` in fp32."""
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")
        height, width = self._normalize_size(height, width)
        if image.mode != "RGB":
            image = image.convert("RGB")
        resized = image.resize((width, height), resample=Image.Resampling.LANCZOS)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
        tensor = (tensor * 2.0 - 1.0).to(device=self.device, dtype=self.vae.dtype)
        latent = self.vae.encode(tensor).to(dtype=torch.float32)
        return (latent - self._latents_mean_f32) * self._latents_inv_std_f32

    @torch.no_grad()
    def sample_latents(
        self,
        prompt_embeds: torch.Tensor,
        height: int,
        width: int,
        num_frames: int,
        *,
        steps: int | None = None,
        seed: int | None = None,
        latents: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        guidance_scale: float | None = None,
        condition: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Denoise latents ``(1, C, T, H/16, W/16)`` in fp32 with UniPC.

        ``condition`` is the normalized first-frame latent condition
        ``(1, C, 1, H/16, W/16)`` for image-to-video; when given, latent frame 0
        is pinned to it and receives timestep 0 in the per-token timestep.
        """
        height, width = self._normalize_size(height, width)
        num_frames = self._normalize_frames(num_frames)
        temporal = self.vae_scale_factor_temporal
        spatial = self.vae_scale_factor_spatial
        t_lat = (num_frames - 1) // temporal + 1
        h_lat = height // spatial
        w_lat = width // spatial
        latent_shape = (t_lat, h_lat, w_lat)
        if latents is None:
            latents = self._initial_latents(
                t_lat, h_lat, w_lat, self.seed if seed is None else seed
            )
        else:
            latents = latents.to(device=self.device, dtype=torch.float32)
            if latents.ndim == 4:
                latents = latents.unsqueeze(0)
            expected = (1, self.latent_channels, t_lat, h_lat, w_lat)
            if tuple(latents.shape) != expected:
                raise ValueError(
                    f"latents have shape {tuple(latents.shape)}, expected {expected}"
                )
        first_frame_mask = None
        if condition is not None:
            condition = condition.to(device=self.device, dtype=torch.float32)
            if condition.ndim == 4:
                condition = condition.unsqueeze(0)
            expected_condition = (1, self.latent_channels, 1, h_lat, w_lat)
            if tuple(condition.shape) != expected_condition:
                raise ValueError(
                    f"condition latents have shape {tuple(condition.shape)}, "
                    f"expected {expected_condition}"
                )
            first_frame_mask = torch.ones(
                (1, 1, t_lat, h_lat, w_lat), dtype=torch.float32, device=self.device
            )
            first_frame_mask[:, :, 0] = 0
        num_steps = self._resolve_steps(steps)
        g = self.guidance_scale if guidance_scale is None else float(guidance_scale)
        apply_cfg = g > 1.0
        if apply_cfg and negative_prompt_embeds is None:
            raise ValueError("guidance_scale > 1 requires negative_prompt_embeds")
        prompt_embeds = prompt_embeds.to(device=self.device, dtype=self.dtype)
        if negative_prompt_embeds is not None:
            negative_prompt_embeds = negative_prompt_embeds.to(device=self.device, dtype=self.dtype)

        scheduler = UniPCMultistepScheduler(self.scheduler_config)
        scheduler.set_timesteps(num_steps, device=self.device)
        p_t, p_h, p_w = self.patch_size
        seq_len = (t_lat // p_t) * (h_lat // p_h) * (w_lat // p_w)

        if self.offload:
            self.transformer.to(self.device)
        try:
            for t in scheduler.timesteps:
                if condition is not None:
                    latent_model_input = (
                        (1 - first_frame_mask) * condition + first_frame_mask * latents
                    ).to(self.dtype)
                    temp_ts = (first_frame_mask[0][0][:, ::p_h, ::p_w] * float(t)).flatten()
                else:
                    latent_model_input = latents.to(self.dtype)
                    temp_ts = torch.full(
                        (seq_len,), float(t), dtype=torch.float32, device=self.device
                    )
                timestep = temp_ts.unsqueeze(0).expand(latents.shape[0], -1)
                pos = self.transformer(latent_model_input, timestep, prompt_embeds).float()
                if apply_cfg:
                    neg = self.transformer(
                        latent_model_input, timestep, negative_prompt_embeds
                    ).float()
                    noise_pred = neg + g * (pos - neg)
                else:
                    noise_pred = pos
                latents = scheduler.step(noise_pred, t, latents)
        finally:
            if self.offload:
                self.transformer.to("cpu")
        if condition is not None:
            latents = (1 - first_frame_mask) * condition + first_frame_mask * latents
        return latents, latent_shape

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor) -> list[Image.Image]:
        """Decode latents ``(1, C, T, H/16, W/16)`` to RGB PIL frames."""
        latents = latents.to(device=self.device, dtype=self.dtype)
        latents = latents / self._latents_inv_std + self._latents_mean
        video = self.vae.decode(latents)
        video = video[0].float().cpu()
        frames: list[Image.Image] = []
        for index in range(video.shape[1]):
            frame = (video[:, index] * 0.5 + 0.5).clamp(0.0, 1.0)
            array = (frame.permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")
            frames.append(Image.fromarray(array))
        return frames

    # ------------------------------------------------------------------ generate
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        *,
        image: Image.Image | None = None,
        height: int | None = None,
        width: int | None = None,
        num_frames: int | None = None,
        seed: int | None = None,
        steps: int | None = None,
        guidance_scale: float | None = None,
        negative_prompt: str | None = None,
        latents: torch.Tensor | None = None,
    ) -> list[Image.Image]:
        """Generate a video for ``prompt`` (optionally from a first-frame ``image``)."""
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if image is not None and not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image or None")
        height = self.default_height if height is None else int(height)
        width = self.default_width if width is None else int(width)
        num_frames = self.default_num_frames if num_frames is None else int(num_frames)
        height, width = self._normalize_size(height, width)
        num_frames = self._normalize_frames(num_frames)
        num_steps = self._resolve_steps(steps)
        g = self.guidance_scale if guidance_scale is None else float(guidance_scale)
        condition = None
        if image is not None:
            condition = self.encode_image_condition(image, height, width)
        prompt_embeds = self.encode_prompt(prompt)
        negative_prompt_embeds = None
        if g > 1.0:
            neg = self.negative_prompt if negative_prompt is None else negative_prompt
            if not isinstance(neg, str):
                raise TypeError("negative_prompt must be a string")
            negative_prompt_embeds = self.encode_prompt(neg)
        final_latents, _ = self.sample_latents(
            prompt_embeds,
            height,
            width,
            num_frames,
            steps=num_steps,
            seed=self.seed if seed is None else seed,
            latents=latents,
            negative_prompt_embeds=negative_prompt_embeds,
            guidance_scale=g,
            condition=condition,
        )
        return self.decode_latents(final_latents)
