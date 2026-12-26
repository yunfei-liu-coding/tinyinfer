"""Whisper speech recognition model (encoder-decoder transformer).

Architecture follows HuggingFace ``WhisperForConditionalGeneration``
(``openai/whisper-large-v3``: 32+32 layers, d_model 1280, 20 heads, 128 mel
bins, 30 s window -> 1500 encoder positions, 448 decoder positions):

* Encoder: two strided conv1d (kernel 3, pad 1, stride 1/2) + GELU, learned
  positional embeddings, 32 pre-LayerNorm self-attention blocks, final LN.
* Decoder: learned token + positional embeddings, 32 pre-LayerNorm blocks
  (causal self-attention, cross-attention over encoder states, GELU MLP),
  final LN and a linear projection to the vocabulary.
* Attention scales queries by ``head_dim ** -0.5`` before ``attention_prefill``
  (``sm_scale=1.0``), matching HF's ordering.

Every linear layer is a :class:`LinearBase`, so ``quantization="w8a8"`` works
the same way as for Qwen3.5; the two conv layers use ``unfold + tinyops.linear``
because tinyops has no general strided conv1d.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass

import tinyops
import torch
from torch import nn

from ..layers.linear import Embedding, LinearBase
from ..utils.weights import default_weight_loader
from .base import BaseModel

_ACTIVATIONS = {
    "gelu": tinyops.gelu,
    "gelu_new": tinyops.gelu_tanh,
    "gelu_pytorch_tanh": tinyops.gelu_tanh,
    "gelu_tanh": tinyops.gelu_tanh,
}


def normalize_quantization(value: str | None) -> str | None:
    if value in (None, "", "none"):
        return None
    if value == "w8a8":
        return value
    raise ValueError(f"unsupported quantization: {value!r} (supported: 'w8a8')")


@dataclass
class WhisperConfig:
    """Whisper architecture configuration (parsed from the HF ``config.json``)."""

    model_type: str = "whisper"
    d_model: int = 1280
    encoder_layers: int = 32
    decoder_layers: int = 32
    encoder_attention_heads: int = 20
    decoder_attention_heads: int = 20
    encoder_ffn_dim: int = 5120
    decoder_ffn_dim: int = 5120
    num_mel_bins: int = 128
    max_source_positions: int = 1500
    max_target_positions: int = 448
    vocab_size: int = 51866
    activation_function: str = "gelu"
    scale_embedding: bool = False
    layer_norm_eps: float = 1e-5
    pad_token_id: int = 50256
    bos_token_id: int = 50257
    eos_token_id: int = 50257
    decoder_start_token_id: int = 50258
    dtype: str = "bfloat16"

    @classmethod
    def from_pretrained(cls, model_path: str) -> WhisperConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f)
        num_layers = raw.get("num_hidden_layers", 32)
        return cls(
            model_type=raw.get("model_type", "whisper"),
            d_model=int(raw.get("d_model", 1280)),
            encoder_layers=int(raw.get("encoder_layers", num_layers)),
            decoder_layers=int(raw.get("decoder_layers", num_layers)),
            encoder_attention_heads=int(raw.get("encoder_attention_heads", 20)),
            decoder_attention_heads=int(raw.get("decoder_attention_heads", 20)),
            encoder_ffn_dim=int(raw.get("encoder_ffn_dim", 5120)),
            decoder_ffn_dim=int(raw.get("decoder_ffn_dim", 5120)),
            num_mel_bins=int(raw.get("num_mel_bins", 128)),
            max_source_positions=int(raw.get("max_source_positions", 1500)),
            max_target_positions=int(raw.get("max_target_positions", 448)),
            vocab_size=int(raw.get("vocab_size", 51866)),
            activation_function=raw.get("activation_function", "gelu"),
            scale_embedding=bool(raw.get("scale_embedding", False)),
            layer_norm_eps=float(raw.get("layer_norm_eps", 1e-5)),
            pad_token_id=int(raw.get("pad_token_id", 50256)),
            bos_token_id=int(raw.get("bos_token_id", 50257)),
            eos_token_id=int(raw.get("eos_token_id", 50257)),
            decoder_start_token_id=int(raw.get("decoder_start_token_id", 50258)),
            dtype=raw.get("torch_dtype", raw.get("dtype", "bfloat16")),
        )


class Conv1d(nn.Module):
    """Whisper's symmetric-padded conv1d via ``unfold`` + ``tinyops.linear``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 1,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, dtype=dtype, device=device)
        )
        self.bias = nn.Parameter(torch.empty(out_channels, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, in_channels, frames)
        if self.padding:
            x = torch.nn.functional.pad(x, (self.padding, self.padding))
        cols = x.unfold(2, self.kernel_size, self.stride)  # (B, C, T_out, K)
        batch, channels, tokens, kernel = cols.shape
        cols = cols.permute(0, 2, 1, 3).reshape(batch, tokens, channels * kernel).contiguous()
        weight = self.weight.reshape(self.out_channels, self.in_channels * self.kernel_size)
        out = tinyops.linear(cols, weight, self.bias)  # (B, T_out, out_channels)
        return out.transpose(1, 2).contiguous()


class LayerNorm(nn.Module):
    """LayerNorm backed by ``tinyops.layernorm``."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device))
        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tinyops.layernorm(x.contiguous(), self.weight, self.bias, self.eps)


def _activation(name: str):
    if name not in _ACTIVATIONS:
        raise ValueError(f"unsupported whisper activation: {name!r}")
    return _ACTIVATIONS[name]


class WhisperAttention(nn.Module):
    """Multi-head attention; ``k_proj`` has no bias (matches HF Whisper)."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim**-0.5
        self.k_proj = LinearBase(
            embed_dim, embed_dim, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.v_proj = LinearBase(
            embed_dim, embed_dim, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.q_proj = LinearBase(
            embed_dim, embed_dim, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.out_proj = LinearBase(
            embed_dim, embed_dim, bias=True, dtype=dtype, device=device, quantization=quantization
        )

    def project_kv(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project hidden states to ``(k, v)`` of shape ``(B, H, T, D)``."""
        batch, tokens, _ = hidden_states.shape
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        k = k.view(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v = v.view(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        return k, v

    def forward(
        self,
        hidden_states: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run attention.

        ``kv`` is a precomputed cross-attention ``(k, v)`` pair; otherwise
        self-attention is run, appending to ``past_kv`` when given. Returns
        ``(output, present_kv)`` where ``present_kv`` is ``None`` for cross
        attention.
        """
        batch, tokens, embed_dim = hidden_states.shape
        q = self.q_proj(hidden_states) * self.scaling
        q = q.view(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        if kv is not None:
            k, v = kv
            out = tinyops.attention_prefill(q, k, v, is_causal=False, sm_scale=1.0)
            present = None
        else:
            k, v = self.project_kv(hidden_states)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2).contiguous()
                v = torch.cat([past_kv[1], v], dim=2).contiguous()
            out = tinyops.attention_prefill(q, k, v, is_causal=is_causal, sm_scale=1.0)
            present = (k, v)
        out = out.transpose(1, 2).reshape(batch, tokens, embed_dim).contiguous()
        return self.out_proj(out), present


class WhisperEncoderLayer(nn.Module):
    def __init__(
        self,
        config: WhisperConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.self_attn = WhisperAttention(
            config.d_model,
            config.encoder_attention_heads,
            dtype,
            device,
            quantization=quantization,
        )
        self.self_attn_layer_norm = LayerNorm(
            config.d_model, config.layer_norm_eps, dtype, device
        )
        self.fc1 = LinearBase(
            config.d_model,
            config.encoder_ffn_dim,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.fc2 = LinearBase(
            config.encoder_ffn_dim,
            config.d_model,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.final_layer_norm = LayerNorm(config.d_model, config.layer_norm_eps, dtype, device)
        self.activation = _activation(config.activation_function)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        attn_out, _ = self.self_attn(hidden_states)
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.activation(self.fc1(hidden_states).contiguous())
        hidden_states = self.fc2(hidden_states)
        return residual + hidden_states


class WhisperDecoderLayer(nn.Module):
    def __init__(
        self,
        config: WhisperConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.self_attn = WhisperAttention(
            config.d_model,
            config.decoder_attention_heads,
            dtype,
            device,
            quantization=quantization,
        )
        self.self_attn_layer_norm = LayerNorm(
            config.d_model, config.layer_norm_eps, dtype, device
        )
        self.encoder_attn = WhisperAttention(
            config.d_model,
            config.decoder_attention_heads,
            dtype,
            device,
            quantization=quantization,
        )
        self.encoder_attn_layer_norm = LayerNorm(
            config.d_model, config.layer_norm_eps, dtype, device
        )
        self.fc1 = LinearBase(
            config.d_model,
            config.decoder_ffn_dim,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.fc2 = LinearBase(
            config.decoder_ffn_dim,
            config.d_model,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.final_layer_norm = LayerNorm(config.d_model, config.layer_norm_eps, dtype, device)
        self.activation = _activation(config.activation_function)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cross_kv: tuple[torch.Tensor, torch.Tensor],
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        attn_out, present_kv = self.self_attn(
            hidden_states, past_kv=past_kv, is_causal=is_causal
        )
        assert present_kv is not None
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.encoder_attn_layer_norm(hidden_states)
        cross_out, _ = self.encoder_attn(hidden_states, kv=cross_kv)
        hidden_states = residual + cross_out

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.activation(self.fc1(hidden_states).contiguous())
        hidden_states = self.fc2(hidden_states)
        return residual + hidden_states, present_kv


class WhisperEncoder(nn.Module):
    def __init__(
        self,
        config: WhisperConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.conv1 = Conv1d(
            config.num_mel_bins, config.d_model, 3, stride=1, padding=1, dtype=dtype, device=device
        )
        self.conv2 = Conv1d(
            config.d_model, config.d_model, 3, stride=2, padding=1, dtype=dtype, device=device
        )
        self.embed_positions = Embedding(
            config.max_source_positions, config.d_model, dtype=dtype, device=device
        )
        self.layers = nn.ModuleList(
            [
                WhisperEncoderLayer(config, dtype, device, quantization=quantization)
                for _ in range(config.encoder_layers)
            ]
        )
        self.layer_norm = LayerNorm(config.d_model, config.layer_norm_eps, dtype, device)

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        expected_frames = self.config.max_source_positions * 2
        if input_features.shape[-1] != expected_frames:
            raise ValueError(
                f"Whisper expects {expected_frames} mel frames, got {input_features.shape[-1]}"
            )
        if input_features.dtype != self.conv1.weight.dtype:
            input_features = input_features.to(self.conv1.weight.dtype)
        hidden_states = tinyops.gelu(self.conv1(input_features).contiguous())
        hidden_states = tinyops.gelu(self.conv2(hidden_states.contiguous()))
        hidden_states = hidden_states.permute(0, 2, 1).contiguous()
        positions = torch.arange(self.embed_positions.num_embeddings, device=hidden_states.device)
        hidden_states = hidden_states + self.embed_positions(positions).unsqueeze(0)
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return self.layer_norm(hidden_states)


class WhisperDecoder(nn.Module):
    def __init__(
        self,
        config: WhisperConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = Embedding(
            config.vocab_size, config.d_model, dtype=dtype, device=device
        )
        self.embed_positions = Embedding(
            config.max_target_positions, config.d_model, dtype=dtype, device=device
        )
        self.layers = nn.ModuleList(
            [
                WhisperDecoderLayer(config, dtype, device, quantization=quantization)
                for _ in range(config.decoder_layers)
            ]
        )
        self.layer_norm = LayerNorm(config.d_model, config.layer_norm_eps, dtype, device)

    def forward(
        self,
        input_ids: torch.Tensor,
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]],
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run the decoder on ``input_ids (B, T)``.

        ``past_key_values`` holds per-layer self-attention ``(k, v)`` caches;
        with a cache only a single new token (``T == 1``) is supported.
        """
        tokens = input_ids.shape[1]
        if past_key_values is not None:
            if tokens != 1:
                raise ValueError("incremental decoding requires a single new token per step")
            past_len = past_key_values[0][0].shape[2]
        else:
            past_len = 0
        if past_len + tokens > self.config.max_target_positions:
            raise ValueError(
                f"decoder length {past_len + tokens} exceeds "
                f"max_target_positions {self.config.max_target_positions}"
            )
        positions = torch.arange(past_len, past_len + tokens, device=input_ids.device)
        hidden_states = self.embed_tokens(input_ids) + self.embed_positions(positions).unsqueeze(0)
        is_causal = past_key_values is None and tokens > 1
        present: list[tuple[torch.Tensor, torch.Tensor]] = []
        for index, layer in enumerate(self.layers):
            past_kv = past_key_values[index] if past_key_values is not None else None
            hidden_states, layer_kv = layer(
                hidden_states, cross_kv[index], past_kv=past_kv, is_causal=is_causal
            )
            present.append(layer_kv)
        return self.layer_norm(hidden_states), present


class WhisperModel(BaseModel):
    """Whisper encoder-decoder model (inference only)."""

    def __init__(
        self,
        config: WhisperConfig,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.config = config
        self.dtype = dtype
        self.quantization = normalize_quantization(quantization)
        self.encoder = WhisperEncoder(config, dtype, device, self.quantization)
        self.decoder = WhisperDecoder(config, dtype, device, self.quantization)
        self.proj_out = LinearBase(
            config.d_model,
            config.vocab_size,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=self.quantization,
        )

    # ------------------------------------------------------------------ weights
    @torch.no_grad()
    def quantize_weights(self) -> int:
        """Convert every linear weight to int8 (``w8a8`` mode); call after loading."""
        if self.quantization is None:
            return 0
        count = 0
        for module in self.modules():
            if isinstance(module, LinearBase):
                module.quantize_weights()
                count += 1
        return count

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for raw_name, tensor in weights:
            name = raw_name.removeprefix("model.")
            if name not in params:
                raise KeyError(f"unexpected whisper weight: {raw_name}")
            default_weight_loader(params[name], tensor)
            loaded.add(name)
        # Tied input/output embeddings: some checkpoints store only one side.
        embed_name = "decoder.embed_tokens.weight"
        out_name = "proj_out.weight"
        if embed_name in loaded and out_name not in loaded:
            params[out_name].copy_(params[embed_name])
            loaded.add(out_name)
        elif out_name in loaded and embed_name not in loaded:
            params[embed_name].copy_(params[out_name])
            loaded.add(embed_name)
        missing = set(params) - loaded
        if missing:
            raise RuntimeError(
                f"missing {len(missing)} whisper weights, e.g. {sorted(missing)[:8]}"
            )
        return loaded

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def encode(self, input_features: torch.Tensor) -> torch.Tensor:
        """Encode log-mel features ``(B, num_mel_bins, 2 * max_source_positions)``."""
        return self.encoder(input_features)

    @torch.no_grad()
    def prepare_cross_kv(
        self, encoder_hidden_states: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Project encoder states into per-layer cross-attention K/V caches."""
        return [layer.encoder_attn.project_kv(encoder_hidden_states) for layer in self.decoder.layers]

    @torch.no_grad()
    def decoder_forward(
        self,
        input_ids: torch.Tensor,
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]],
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run the decoder, returning ``(logits, present_self_kv)``."""
        hidden_states, present = self.decoder(input_ids, cross_kv, past_key_values)
        return self.proj_out(hidden_states), present

    @torch.no_grad()
    def forward(
        self, input_features: torch.Tensor, decoder_input_ids: torch.Tensor
    ) -> torch.Tensor:
        """Full teacher-forced forward: ``(B, num_mel_bins, 3000), (B, T) -> logits (B, T, V)``."""
        encoder_hidden_states = self.encode(input_features)
        cross_kv = self.prepare_cross_kv(encoder_hidden_states)
        logits, _ = self.decoder_forward(decoder_input_ids, cross_kv)
        return logits
