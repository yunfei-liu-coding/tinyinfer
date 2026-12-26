"""pi0.5 VLA model: SigLIP vision tower + PaliGemma prefix + action expert.

Architecture follows openpi's ``Pi0`` (pi05 mode):

* SigLIP So400m/14 vision tower (27 layers, 16 heads, head_dim 72) encodes each
  224x224 camera frame into 256 tokens, projected to the prefix width 2048.
* The PaliGemma language model (Gemma 2B, 18 layers, width 2048) processes the
  prefix (image tokens + prompt tokens, bidirectional attention).
* The action expert (Gemma 300M, 18 layers, width 1024, adaRMSNorm) denoises
  the action chunk with flow matching; both experts share one MQA attention
  (8 query heads, 1 KV head, head_dim 256) over prefix + suffix tokens.

All weights are bfloat16; small scalar projections (time MLP, action input)
run in float32 like the JAX reference.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass

import tinyops
import torch
from torch import nn

from ..utils.weights import default_weight_loader
from .base import BaseModel


@dataclass
class Pi05Config:
    """pi0.5 model configuration (parsed from the converted ``config.json``)."""

    model_type: str = "pi05"
    vision_hidden_size: int = 1152
    vision_num_layers: int = 27
    vision_intermediate_size: int = 4304
    vision_num_heads: int = 16
    vision_head_dim: int = 72
    vision_patch_size: int = 14
    vision_image_size: int = 224
    vision_output_dim: int = 2048
    prefix_hidden_size: int = 2048
    prefix_intermediate_size: int = 16384
    suffix_hidden_size: int = 1024
    suffix_intermediate_size: int = 4096
    num_hidden_layers: int = 18
    num_attention_heads: int = 8
    num_key_value_heads: int = 1
    head_dim: int = 256
    vocab_size: int = 257152
    rms_norm_eps: float = 1e-6
    layer_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 200
    num_steps: int = 10
    dtype: str = "bfloat16"

    @classmethod
    def from_pretrained(cls, model_path: str) -> Pi05Config:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f)
        vision = raw.get("vision", {})
        prefix = raw.get("prefix", {})
        suffix = raw.get("suffix", {})
        return cls(
            model_type=raw.get("model_type", "pi05"),
            vision_hidden_size=int(vision.get("hidden_size", 1152)),
            vision_num_layers=int(vision.get("num_hidden_layers", 27)),
            vision_intermediate_size=int(vision.get("intermediate_size", 4304)),
            vision_num_heads=int(vision.get("num_attention_heads", 16)),
            vision_head_dim=int(vision.get("head_dim", 72)),
            vision_patch_size=int(vision.get("patch_size", 14)),
            vision_image_size=int(vision.get("image_size", 224)),
            vision_output_dim=int(vision.get("output_dim", 2048)),
            prefix_hidden_size=int(prefix.get("hidden_size", 2048)),
            prefix_intermediate_size=int(prefix.get("intermediate_size", 16384)),
            suffix_hidden_size=int(suffix.get("hidden_size", 1024)),
            suffix_intermediate_size=int(suffix.get("intermediate_size", 4096)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 18)),
            num_attention_heads=int(raw.get("num_attention_heads", 8)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 1)),
            head_dim=int(raw.get("head_dim", 256)),
            vocab_size=int(raw.get("vocab_size", 257152)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            layer_norm_eps=float(raw.get("layer_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            action_dim=int(raw.get("action_dim", 32)),
            action_horizon=int(raw.get("action_horizon", 50)),
            max_token_len=int(raw.get("max_token_len", 200)),
            num_steps=int(raw.get("num_steps", 10)),
            dtype=raw.get("dtype", "bfloat16"),
        )


class Linear(nn.Module):
    """``y = x @ weight.T + bias`` backed by ``tinyops.linear``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype, device=device))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.empty(out_features, dtype=dtype, device=device)
            )
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tinyops.linear(x.contiguous(), self.weight, self.bias)


class RMSNorm(nn.Module):
    """Gemma-style RMSNorm ``x * rsqrt(mean(x^2) + eps) * (1 + weight)``."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tinyops.gemma_rmsnorm(x.contiguous(), self.weight, self.eps)


class LayerNorm(nn.Module):
    """LayerNorm backed by ``tinyops.layernorm``."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=dtype, device=device))
        self.bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tinyops.layernorm(x.contiguous(), self.weight, self.bias, self.eps)


def rope_cos_sin(
    positions: torch.Tensor, head_dim: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """NeoX rotate-half cos/sin tables in the half-repeated layout of ``apply_rope``."""
    exponents = torch.arange(head_dim // 2, dtype=torch.float32, device=device) * (2.0 / head_dim)
    timescale = theta**exponents
    angles = positions.to(torch.float32)[:, None] / timescale[None, :]
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    return torch.cat([cos, cos], dim=-1), torch.cat([sin, sin], dim=-1)


class VisionAttention(nn.Module):
    def __init__(self, config: Pi05Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.num_heads = config.vision_num_heads
        self.head_dim = config.vision_head_dim
        hidden = config.vision_hidden_size
        self.qkv = Linear(hidden, 3 * hidden, bias=True, dtype=dtype, device=device)
        self.proj = Linear(hidden, hidden, bias=True, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, hidden) with T = num_heads * head_dim
        batch, tokens, hidden = x.shape
        qkv = self.qkv(x).view(batch, tokens, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        out = tinyops.attention_prefill(
            q.contiguous(), k.contiguous(), v.contiguous(), is_causal=False
        )
        out = out.transpose(1, 2).reshape(batch, tokens, hidden).contiguous()
        return self.proj(out)


class VisionMLP(nn.Module):
    def __init__(self, config: Pi05Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.fc1 = Linear(
            config.vision_hidden_size, config.vision_intermediate_size, True, dtype, device
        )
        self.fc2 = Linear(
            config.vision_intermediate_size, config.vision_hidden_size, True, dtype, device
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(tinyops.gelu_tanh(self.fc1(x).contiguous()))


class VisionBlock(nn.Module):
    def __init__(self, config: Pi05Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.norm1 = LayerNorm(config.vision_hidden_size, config.layer_norm_eps, dtype, device)
        self.attn = VisionAttention(config, dtype, device)
        self.norm2 = LayerNorm(config.vision_hidden_size, config.layer_norm_eps, dtype, device)
        self.mlp = VisionMLP(config, dtype, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class VisionTower(nn.Module):
    """SigLIP So400m/14 encoder + linear projection into the prefix width."""

    def __init__(self, config: Pi05Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.patch_embed = Linear(
            config.vision_patch_size**2 * 3,
            config.vision_hidden_size,
            bias=True,
            dtype=dtype,
            device=device,
        )
        self.pos_embed = nn.Parameter(
            torch.empty(1, (config.vision_image_size // config.vision_patch_size) ** 2, config.vision_hidden_size, dtype=dtype, device=device)
        )
        self.blocks = nn.ModuleList(
            [VisionBlock(config, dtype, device) for _ in range(config.vision_num_layers)]
        )
        self.norm = LayerNorm(config.vision_hidden_size, config.layer_norm_eps, dtype, device)
        self.head = Linear(
            config.vision_hidden_size, config.vision_output_dim, True, dtype, device
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``images (B, 3, H, W)`` float32 in [-1, 1] into ``(B, 256, 2048)``."""
        patch = self.config.vision_patch_size
        hidden = self.config.vision_hidden_size
        # Patch embedding + positional embedding run in float32 (as in the JAX model).
        weight = self.patch_embed.weight.float().view(hidden, 3, patch, patch)
        x = tinyops.patch_embed(images.float().contiguous(), weight, self.patch_embed.bias.float())
        x = x + self.pos_embed.float()
        x = x.to(self.dtype)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.head(x)


class GemmaBlock(nn.Module):
    """One layer of the joint PaliGemma prefix + action expert stack."""

    def __init__(self, config: Pi05Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.config = config
        p_hidden = config.prefix_hidden_size
        s_hidden = config.suffix_hidden_size
        q_size = config.num_attention_heads * config.head_dim
        kv_size = config.num_key_value_heads * config.head_dim
        self.q_size = q_size
        self.kv_size = kv_size

        # Prefix expert (PaliGemma 2B, plain RMSNorm, no bias).
        self.prefix_norm = RMSNorm(p_hidden, config.rms_norm_eps, dtype, device)
        self.prefix_qkv = Linear(p_hidden, q_size + 2 * kv_size, False, dtype, device)
        self.prefix_o = Linear(q_size, p_hidden, False, dtype, device)
        self.prefix_ffw_norm = RMSNorm(p_hidden, config.rms_norm_eps, dtype, device)
        self.prefix_gate_up = Linear(p_hidden, 2 * config.prefix_intermediate_size, False, dtype, device)
        self.prefix_down = Linear(config.prefix_intermediate_size, p_hidden, False, dtype, device)

        # Action expert (Gemma 300M, adaRMSNorm driven by the timestep embedding).
        self.suffix_attn_mod = Linear(s_hidden, 3 * s_hidden, True, dtype, device)
        self.suffix_qkv = Linear(s_hidden, q_size + 2 * kv_size, False, dtype, device)
        self.suffix_o = Linear(q_size, s_hidden, False, dtype, device)
        self.suffix_ffw_mod = Linear(s_hidden, 3 * s_hidden, True, dtype, device)
        self.suffix_gate_up = Linear(s_hidden, 2 * config.suffix_intermediate_size, False, dtype, device)
        self.suffix_down = Linear(config.suffix_intermediate_size, s_hidden, False, dtype, device)

    def _split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = qkv.shape[0]
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = q.view(tokens, self.config.num_attention_heads, self.config.head_dim)
        k = k.view(tokens, self.config.num_key_value_heads, self.config.head_dim)
        v = v.view(tokens, self.config.num_key_value_heads, self.config.head_dim)
        return q, k, v

    def prefix_forward(
        self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the prefix expert; returns ``(hidden_states, k, v)`` with post-RoPE k/v."""
        residual = hidden_states
        x = self.prefix_norm(hidden_states)
        q, k, v = self._split_qkv(self.prefix_qkv(x))
        q, k = tinyops.apply_rope(q.contiguous(), k.contiguous(), cos, sin)
        q = q.transpose(0, 1).unsqueeze(0).contiguous()
        k = k.transpose(0, 1).unsqueeze(0).contiguous()
        v = v.transpose(0, 1).unsqueeze(0).contiguous()
        attn = tinyops.attention_prefill(q, k, v, is_causal=False)
        tokens = residual.shape[0]
        attn = attn[0].transpose(0, 1).reshape(tokens, self.q_size).contiguous()
        hidden_states = residual + self.prefix_o(attn)

        residual = hidden_states
        x = self.prefix_ffw_norm(hidden_states)
        act = tinyops.gated_activation(self.prefix_gate_up(x).contiguous(), "gelu_tanh")
        hidden_states = residual + self.prefix_down(act)
        return hidden_states, k, v

    def suffix_forward(
        self,
        hidden_states: torch.Tensor,
        cond: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        prefix_k: torch.Tensor,
        prefix_v: torch.Tensor,
    ) -> torch.Tensor:
        """Run one action-expert denoise step against the cached prefix K/V."""
        residual = hidden_states
        modulation = self.suffix_attn_mod(cond)
        x, gate = tinyops.adarmsnorm(hidden_states.contiguous(), modulation, self.config.rms_norm_eps)
        q, k, v = self._split_qkv(self.suffix_qkv(x))
        q, k = tinyops.apply_rope(q.contiguous(), k.contiguous(), cos, sin)
        k_all = torch.cat([prefix_k, k.transpose(0, 1).unsqueeze(0)], dim=2).contiguous()
        v_all = torch.cat([prefix_v, v.transpose(0, 1).unsqueeze(0)], dim=2).contiguous()
        q = q.transpose(0, 1).unsqueeze(0).contiguous()
        attn = tinyops.attention_prefill(q, k_all, v_all, is_causal=False)
        tokens = residual.shape[0]
        attn = attn[0].transpose(0, 1).reshape(tokens, self.q_size).contiguous()
        out = self.suffix_o(attn)
        hidden_states = tinyops.gated_residual(residual.contiguous(), out.contiguous(), gate)

        residual = hidden_states
        modulation = self.suffix_ffw_mod(cond)
        x, gate = tinyops.adarmsnorm(hidden_states.contiguous(), modulation, self.config.rms_norm_eps)
        act = tinyops.gated_activation(self.suffix_gate_up(x).contiguous(), "gelu_tanh")
        out = self.suffix_down(act)
        return tinyops.gated_residual(residual.contiguous(), out.contiguous(), gate)


class Pi05Model(BaseModel):
    """pi0.5 vision-language-action model (inference only)."""

    def __init__(
        self,
        config: Pi05Config,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.config = config
        self.dtype = dtype
        self.vision = VisionTower(config, dtype, device)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.prefix_hidden_size, dtype=dtype, device=device)
        self.layers = nn.ModuleList(
            [GemmaBlock(config, dtype, device) for _ in range(config.num_hidden_layers)]
        )
        self.final_norm = RMSNorm(config.prefix_hidden_size, config.rms_norm_eps, dtype, device)
        self.final_norm_mod = Linear(config.suffix_hidden_size, 3 * config.suffix_hidden_size, True, dtype, device)
        self.action_in_proj = Linear(config.action_dim, config.suffix_hidden_size, True, dtype, device)
        self.action_out_proj = Linear(config.suffix_hidden_size, config.action_dim, True, dtype, device)
        self.time_mlp_in = Linear(config.suffix_hidden_size, config.suffix_hidden_size, True, dtype, device)
        self.time_mlp_out = Linear(config.suffix_hidden_size, config.suffix_hidden_size, True, dtype, device)

    # ------------------------------------------------------------------ weights
    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name not in params:
                raise KeyError(f"unexpected pi05 weight: {name}")
            default_weight_loader(params[name], tensor)
            loaded.add(name)
        missing = set(params) - loaded
        if missing:
            raise RuntimeError(f"missing {len(missing)} pi05 weights, e.g. {sorted(missing)[:8]}")
        return loaded

    # ------------------------------------------------------------------ forward
    def encode_prefix(
        self, image_embeds: list[torch.Tensor], lang_tokens: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Run the prefix through all layers, returning per-layer ``(k, v)`` caches.

        ``image_embeds`` are ``(256, prefix_hidden)`` tensors from the vision
        tower; ``lang_tokens`` are the valid prompt token ids.
        """
        device = self.embed_tokens.weight.device
        parts = [embed.reshape(-1, self.config.prefix_hidden_size) for embed in image_embeds]
        lang = tinyops.embedding(self.embed_tokens.weight, lang_tokens)
        scale = torch.tensor(math.sqrt(self.config.prefix_hidden_size), dtype=self.dtype, device=device)
        parts.append(lang * scale)
        hidden_states = torch.cat(parts, dim=0).contiguous()
        positions = torch.arange(hidden_states.shape[0], device=device)
        cos, sin = rope_cos_sin(positions, self.config.head_dim, self.config.rope_theta, device)
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            hidden_states, k, v = layer.prefix_forward(hidden_states, cos, sin)
            kv_cache.append((k, v))
        return kv_cache

    def _suffix_embedding(self, noisy_actions: torch.Tensor, time: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed actions and timestep; returns ``(tokens, adaRMS cond)``."""
        device = noisy_actions.device
        # These projections follow the JAX reference: float32 compute with
        # bfloat16 weights, then cast back to the model dtype.
        tokens = tinyops.linear(
            noisy_actions.float().contiguous(),
            self.action_in_proj.weight.float().contiguous(),
            self.action_in_proj.bias.float().contiguous(),
        ).to(self.dtype)
        time_tensor = torch.tensor([time], dtype=torch.float32, device=device)
        time_emb = tinyops.sinusoidal_time_embed(time_tensor, self.config.suffix_hidden_size)
        time_emb = tinyops.linear(
            time_emb.contiguous(),
            self.time_mlp_in.weight.float().contiguous(),
            self.time_mlp_in.bias.float().contiguous(),
        )
        time_emb = tinyops.silu(time_emb.contiguous())
        time_emb = tinyops.linear(
            time_emb.contiguous(),
            self.time_mlp_out.weight.float().contiguous(),
            self.time_mlp_out.bias.float().contiguous(),
        )
        time_emb = tinyops.silu(time_emb.contiguous())
        return tokens, time_emb.to(self.dtype)

    def denoise_step(
        self,
        noisy_actions: torch.Tensor,
        time: float,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
        prefix_len: int,
    ) -> torch.Tensor:
        """One flow-matching velocity prediction for the action chunk."""
        device = noisy_actions.device
        hidden_states, cond = self._suffix_embedding(noisy_actions, time)
        positions = torch.arange(
            prefix_len, prefix_len + self.config.action_horizon, device=device
        )
        cos, sin = rope_cos_sin(positions, self.config.head_dim, self.config.rope_theta, device)
        for layer, (prefix_k, prefix_v) in zip(self.layers, kv_cache, strict=True):
            hidden_states = layer.suffix_forward(hidden_states, cond, cos, sin, prefix_k, prefix_v)
        modulation = self.final_norm_mod(cond)
        hidden_states, _ = tinyops.adarmsnorm(
            hidden_states.contiguous(), modulation, self.config.rms_norm_eps
        )
        return self.action_out_proj(hidden_states)

    @torch.no_grad()
    def sample_actions(
        self,
        image_embeds: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """Flow-matching sampler: ``noise (action_horizon, action_dim)`` fp32 -> actions."""
        kv_cache = self.encode_prefix(image_embeds, lang_tokens)
        prefix_len = kv_cache[0][0].shape[2]
        num_steps = self.config.num_steps
        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=noise.device)
        time = torch.tensor(1.0, dtype=torch.float32, device=noise.device)
        x_t = noise.float()
        while time >= -dt / 2:
            v_t = self.denoise_step(x_t, float(time), kv_cache, prefix_len)
            x_t = tinyops.flow_update(x_t, v_t.float(), float(dt))
            time = time + dt
        return x_t
