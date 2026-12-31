"""Qwen3-TTS 12Hz speech tokenizer decoder (codes -> 24kHz waveform).

The checkpoint under ``speech_tokenizer/model.safetensors`` contains a Mimi
encoder (used only to encode a voice-clone reference audio into 16 codebooks)
and this decoder (``decoder.*``), which turns ``(B, 16, T)`` codebooks at 12.5Hz
into 24kHz audio:

1. Split residual vector quantizer (1 semantic + 15 acoustic codebooks, 256-d
   codebook space projected from/to 512-d) -> ``(B, 512, T)``.
2. Causal conv (k=3) + 8-layer sliding-window (72) causal transformer with
   RoPE, RMSNorm and LayerScale -> ``(B, 1024, T)``.
3. 2x upsample stages (transposed conv + ConvNeXt block).
4. SnakeBeta + transposed-conv upsampling decoder (rates 8,5,4,3; total 480x)
   with dilated residual units, final SnakeBeta + conv -> mono waveform.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass, field

import tinyops
import torch
import torch.nn.functional as F
from torch import nn

from ..utils.weights import default_weight_loader, iter_safetensors


@dataclass
class Qwen3TTSTokenizerDecoderConfig:
    latent_dim: int = 1024
    codebook_dim: int = 512
    codebook_size: int = 2048
    decoder_dim: int = 1536
    hidden_size: int = 512
    intermediate_size: int = 1024
    head_dim: int = 64
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    num_hidden_layers: int = 8
    num_quantizers: int = 16
    num_semantic_quantizers: int = 1
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    sliding_window: int = 72
    upsample_rates: tuple[int, ...] = (8, 5, 4, 3)
    upsampling_ratios: tuple[int, ...] = (2, 2)
    layer_scale_initial_scale: float = 0.01

    @classmethod
    def from_dict(cls, raw: dict) -> Qwen3TTSTokenizerDecoderConfig:
        return cls(
            latent_dim=int(raw.get("latent_dim", 1024)),
            codebook_dim=int(raw.get("codebook_dim", 512)),
            codebook_size=int(raw.get("codebook_size", 2048)),
            decoder_dim=int(raw.get("decoder_dim", 1536)),
            hidden_size=int(raw.get("hidden_size", 512)),
            intermediate_size=int(raw.get("intermediate_size", 1024)),
            head_dim=int(raw.get("head_dim") or 64),
            num_attention_heads=int(raw.get("num_attention_heads", 16)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 16)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 8)),
            num_quantizers=int(raw.get("num_quantizers", 16)),
            num_semantic_quantizers=int(raw.get("num_semantic_quantizers", 1)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            sliding_window=int(raw.get("sliding_window", 72)),
            upsample_rates=tuple(int(v) for v in raw.get("upsample_rates", [8, 5, 4, 3])),
            upsampling_ratios=tuple(int(v) for v in raw.get("upsampling_ratios", [2, 2])),
            layer_scale_initial_scale=float(raw.get("layer_scale_initial_scale", 0.01)),
        )


@dataclass
class Qwen3TTSTokenizerConfig:
    decoder_config: Qwen3TTSTokenizerDecoderConfig
    encoder_valid_num_quantizers: int = 16
    input_sample_rate: int = 24000
    output_sample_rate: int = 24000
    decode_upsample_rate: int = 1920
    encode_downsample_rate: int = 1920
    encoder_config: dict = field(default_factory=dict)

    @classmethod
    def from_pretrained(cls, speech_tokenizer_dir: str) -> Qwen3TTSTokenizerConfig:
        with open(
            os.path.join(speech_tokenizer_dir, "config.json"), "r", encoding="utf-8"
        ) as f:
            raw = json.load(f)
        return cls(
            decoder_config=Qwen3TTSTokenizerDecoderConfig.from_dict(
                raw.get("decoder_config", {})
            ),
            encoder_valid_num_quantizers=int(raw.get("encoder_valid_num_quantizers", 16)),
            input_sample_rate=int(raw.get("input_sample_rate", 24000)),
            output_sample_rate=int(raw.get("output_sample_rate", 24000)),
            decode_upsample_rate=int(raw.get("decode_upsample_rate", 1920)),
            encode_downsample_rate=int(raw.get("encode_downsample_rate", 1920)),
            encoder_config=raw.get("encoder_config", {}),
        )


class RMSNorm(nn.Module):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tinyops.rmsnorm(x.contiguous(), self.weight, self.eps)


class CausalConvNet(nn.Module):
    """Causal Conv1d with left padding ``(k-1)*d + 1 - s`` (``conv`` attr name)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.padding = (kernel_size - 1) * dilation + 1 - stride
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            padding=0,
            bias=bias,
            dtype=dtype,
            device=device,
        )

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        length = hidden_state.shape[-1]
        n_frames = (length - self.kernel_size + self.padding) / self.stride + 1
        ideal_length = (math.ceil(n_frames) - 1) * self.stride + (
            self.kernel_size - self.padding
        )
        extra_padding = ideal_length - length
        hidden_state = F.pad(hidden_state, (self.padding, extra_padding))
        return self.conv(hidden_state).contiguous()


class CausalTransConvNet(nn.Module):
    """Causal transposed conv: trims ``kernel_size - stride`` samples on the right."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dtype=dtype,
            device=device,
        )
        self.right_pad = int(kernel_size - stride)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        hidden_state = self.conv(hidden_state)
        if self.right_pad > 0:
            hidden_state = hidden_state[..., : hidden_state.shape[-1] - self.right_pad]
        return hidden_state.contiguous()


class SnakeBeta(nn.Module):
    """``x + 1 / (exp(beta) + 1e-9) * sin(x * exp(alpha)) ** 2`` on ``(B, C, T)``."""

    def __init__(
        self,
        in_features: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(in_features, dtype=dtype, device=device))
        self.beta = nn.Parameter(torch.zeros(in_features, dtype=dtype, device=device))
        self.no_div_by_zero = 1e-9

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.alpha).unsqueeze(0).unsqueeze(-1)
        beta = torch.exp(self.beta).unsqueeze(0).unsqueeze(-1)
        return hidden_states + (1.0 / (beta + self.no_div_by_zero)) * torch.pow(
            torch.sin(hidden_states * alpha), 2
        )


class ConvNeXtBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.dwconv = CausalConvNet(
            dim, dim, kernel_size=7, groups=dim, dtype=dtype, device=device
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6, dtype=dtype, device=device)
        self.pwconv1 = nn.Linear(dim, 4 * dim, dtype=dtype, device=device)
        self.pwconv2 = nn.Linear(4 * dim, dim, dtype=dtype, device=device)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-6, dtype=dtype, device=device))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.dwconv(hidden_states)
        hidden_states = hidden_states.permute(0, 2, 1)
        hidden_states = self.norm(hidden_states)
        hidden_states = self.pwconv1(hidden_states)
        hidden_states = F.gelu(hidden_states)
        hidden_states = self.pwconv2(hidden_states)
        hidden_states = self.gamma * hidden_states
        hidden_states = hidden_states.permute(0, 2, 1)
        return residual + hidden_states


class DecoderResidualUnit(nn.Module):
    def __init__(
        self,
        dim: int,
        dilation: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.act1 = SnakeBeta(dim, dtype=dtype, device=device)
        self.conv1 = CausalConvNet(
            dim, dim, kernel_size=7, dilation=dilation, dtype=dtype, device=device
        )
        self.act2 = SnakeBeta(dim, dtype=dtype, device=device)
        self.conv2 = CausalConvNet(dim, dim, kernel_size=1, dtype=dtype, device=device)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        residual = hidden_state
        hidden_state = self.act1(hidden_state)
        hidden_state = self.conv1(hidden_state)
        hidden_state = self.act2(hidden_state)
        hidden_state = self.conv2(hidden_state)
        return hidden_state + residual


class DecoderBlock(nn.Module):
    def __init__(
        self,
        config: Qwen3TTSTokenizerDecoderConfig,
        layer_idx: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        in_dim = config.decoder_dim // 2**layer_idx
        out_dim = config.decoder_dim // 2 ** (layer_idx + 1)
        upsample_rate = config.upsample_rates[layer_idx]
        block: list[nn.Module] = [
            SnakeBeta(in_dim, dtype=dtype, device=device),
            CausalTransConvNet(
                in_dim,
                out_dim,
                2 * upsample_rate,
                upsample_rate,
                dtype=dtype,
                device=device,
            ),
        ]
        for dilation in (1, 3, 9):
            block.append(
                DecoderResidualUnit(out_dim, dilation, dtype=dtype, device=device)
            )
        self.block = nn.ModuleList(block)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        for block in self.block:
            hidden = block(hidden)
        return hidden


class EuclideanCodebook(nn.Module):
    def __init__(
        self,
        dim: int,
        codebook_size: int,
        epsilon: float = 1e-5,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.cluster_usage = nn.Parameter(
            torch.ones(codebook_size, dtype=dtype, device=device)
        )
        self.embedding_sum = nn.Parameter(
            torch.zeros(codebook_size, dim, dtype=dtype, device=device)
        )

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        embedding = self.embedding_sum / self.cluster_usage.clamp(min=self.epsilon)[:, None]
        return F.embedding(codes, embedding)


class VectorQuantization(nn.Module):
    def __init__(
        self,
        dim: int,
        codebook_size: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self._codebook = EuclideanCodebook(
            dim=dim, codebook_size=codebook_size, dtype=dtype, device=device
        )

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        quantized = self._codebook.decode(codes)
        return quantized.transpose(1, 2)


class ResidualVectorQuantization(nn.Module):
    def __init__(
        self,
        num_quantizers: int,
        dim: int,
        codebook_size: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                VectorQuantization(dim, codebook_size, dtype=dtype, device=device)
                for _ in range(num_quantizers)
            ]
        )

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        quantized: torch.Tensor | None = None
        for idx, layer_codes in enumerate(codes):
            out = self.layers[idx].decode(layer_codes)
            quantized = out if quantized is None else quantized + out
        assert quantized is not None
        return quantized


class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        dimension: int,
        input_dimension: int,
        output_dimension: int,
        n_q: int,
        bins: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.n_q = n_q
        self.input_proj = nn.Conv1d(
            input_dimension, dimension, 1, bias=False, dtype=dtype, device=device
        )
        self.output_proj = nn.Conv1d(
            dimension, output_dimension, 1, bias=False, dtype=dtype, device=device
        )
        self.vq = ResidualVectorQuantization(
            num_quantizers=n_q,
            dim=dimension,
            codebook_size=bins,
            dtype=dtype,
            device=device,
        )

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        codes = codes.transpose(0, 1)
        quantized = self.vq.decode(codes)
        return self.output_proj(quantized)


class SplitResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        config: Qwen3TTSTokenizerDecoderConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        n_q = config.num_quantizers
        n_q_semantic = config.num_semantic_quantizers
        self.n_q_semantic = n_q_semantic
        kwargs = dict(
            dimension=config.codebook_dim // 2,
            input_dimension=config.codebook_dim,
            output_dimension=config.codebook_dim,
            bins=config.codebook_size,
            dtype=dtype,
            device=device,
        )
        self.rvq_first = ResidualVectorQuantizer(n_q=n_q_semantic, **kwargs)
        self.rvq_rest = ResidualVectorQuantizer(n_q=n_q - n_q_semantic, **kwargs)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        quantized = self.rvq_first.decode(codes[:, : self.n_q_semantic])
        if codes.shape[1] > self.n_q_semantic:
            quantized = quantized + self.rvq_rest.decode(codes[:, self.n_q_semantic :])
        return quantized


class LayerScale(nn.Module):
    def __init__(
        self,
        channels: int,
        initial_scale: float,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.scale = nn.Parameter(
            torch.full((channels,), initial_scale, dtype=dtype, device=device)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x


class DecoderAttention(nn.Module):
    def __init__(
        self,
        config: Qwen3TTSTokenizerDecoderConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            dtype=dtype,
            device=device,
        )

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, length, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(batch, length, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(
            batch, length, self.num_kv_heads, self.head_dim
        )
        v = self.v_proj(hidden_states).view(
            batch, length, self.num_kv_heads, self.head_dim
        )
        cos = cos[None, :, None, :]
        sin = sin[None, :, None, :]
        q = q * cos + self._rotate_half(q) * sin
        k = k * cos + self._rotate_half(k) * sin
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.num_heads != self.num_kv_heads:
            repeat = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, scale=self.scale
        )
        out = out.transpose(1, 2).reshape(batch, length, self.num_heads * self.head_dim)
        return self.o_proj(out)


class DecoderMlp(nn.Module):
    def __init__(
        self,
        config: Qwen3TTSTokenizerDecoderConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.up_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.down_proj = nn.Linear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            dtype=dtype,
            device=device,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderTransformerLayer(nn.Module):
    def __init__(
        self,
        config: Qwen3TTSTokenizerDecoderConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.self_attn = DecoderAttention(config, dtype=dtype, device=device)
        self.mlp = DecoderMlp(config, dtype=dtype, device=device)
        self.input_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device
        )
        self.self_attn_layer_scale = LayerScale(
            config.hidden_size, config.layer_scale_initial_scale, dtype=dtype, device=device
        )
        self.mlp_layer_scale = LayerScale(
            config.hidden_size, config.layer_scale_initial_scale, dtype=dtype, device=device
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cos, sin, attn_mask)
        hidden_states = residual + self.self_attn_layer_scale(hidden_states)
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + self.mlp_layer_scale(hidden_states)


class DecoderTransformer(nn.Module):
    def __init__(
        self,
        config: Qwen3TTSTokenizerDecoderConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.input_proj = nn.Linear(
            config.latent_dim, config.hidden_size, dtype=dtype, device=device
        )
        self.layers = nn.ModuleList(
            [
                DecoderTransformerLayer(config, dtype=dtype, device=device)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device
        )
        self.output_proj = nn.Linear(
            config.hidden_size, config.latent_dim, dtype=dtype, device=device
        )
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope(self, length: int, dtype: torch.dtype, device: torch.device):
        freqs = torch.outer(
            torch.arange(length, device=device, dtype=torch.float32),
            self.inv_freq.to(device),
        )
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def _sliding_mask(self, length: int, device: torch.device) -> torch.Tensor:
        idx = torch.arange(length, device=device)
        causal = idx[None, :] <= idx[:, None]
        window = idx[None, :] > (idx[:, None] - self.config.sliding_window)
        return causal & window

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``(B, T, latent_dim)`` -> ``(B, T, latent_dim)``."""
        hidden_states = self.input_proj(hidden_states)
        length = hidden_states.shape[1]
        cos, sin = self._rope(length, hidden_states.dtype, hidden_states.device)
        attn_mask = self._sliding_mask(length, hidden_states.device)
        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin, attn_mask)
        hidden_states = self.norm(hidden_states)
        return self.output_proj(hidden_states)


class Qwen3TTSTokenizerDecoder(nn.Module):
    """Decodes 16-codebook 12.5Hz audio codes into 24kHz mono waveform."""

    def __init__(
        self,
        config: Qwen3TTSTokenizerDecoderConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.total_upsample = 1
        for rate in config.upsample_rates:
            self.total_upsample *= rate
        for rate in config.upsampling_ratios:
            self.total_upsample *= rate
        self.quantizer = SplitResidualVectorQuantizer(config, dtype=dtype, device=device)
        self.pre_conv = CausalConvNet(
            config.codebook_dim,
            config.latent_dim,
            kernel_size=3,
            dtype=dtype,
            device=device,
        )
        self.pre_transformer = DecoderTransformer(config, dtype=dtype, device=device)
        self.upsample = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        CausalTransConvNet(
                            config.latent_dim,
                            config.latent_dim,
                            factor,
                            factor,
                            dtype=dtype,
                            device=device,
                        ),
                        ConvNeXtBlock(config.latent_dim, dtype=dtype, device=device),
                    ]
                )
                for factor in config.upsampling_ratios
            ]
        )
        decoder: list[nn.Module] = [
            CausalConvNet(
                config.latent_dim,
                config.decoder_dim,
                kernel_size=7,
                dtype=dtype,
                device=device,
            )
        ]
        for i in range(len(config.upsample_rates)):
            decoder.append(DecoderBlock(config, i, dtype=dtype, device=device))
        output_dim = config.decoder_dim // 2 ** len(config.upsample_rates)
        decoder += [
            SnakeBeta(output_dim, dtype=dtype, device=device),
            CausalConvNet(output_dim, 1, kernel_size=7, dtype=dtype, device=device),
        ]
        self.decoder = nn.ModuleList(decoder)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """``codes`` ``(B, 16, T)`` -> waveform ``(B, 1, T * total_upsample)``."""
        if codes.shape[1] != self.config.num_quantizers:
            raise ValueError(
                f"expected {self.config.num_quantizers} codebooks, got {codes.shape[1]}"
            )
        hidden = self.quantizer.decode(codes)
        hidden = self.pre_conv(hidden).transpose(1, 2)
        hidden = self.pre_transformer(hidden)
        hidden = hidden.permute(0, 2, 1)
        for blocks in self.upsample:
            for block in blocks:
                hidden = block(hidden)
        wav = hidden
        for block in self.decoder:
            wav = block(wav)
        return wav.clamp(min=-1, max=1)

    def chunked_decode(
        self, codes: torch.Tensor, chunk_size: int = 300, left_context_size: int = 25
    ) -> torch.Tensor:
        """Chunked decoding with left context; ``codes`` ``(B, 16, T)``."""
        wavs: list[torch.Tensor] = []
        total = codes.shape[-1]
        start = 0
        while start < total:
            end = min(start + chunk_size, total)
            context = left_context_size if start - left_context_size > 0 else start
            wav_chunk = self(codes[..., start - context : end])
            wavs.append(wav_chunk[..., context * self.total_upsample :])
            start = end
        return torch.cat(wavs, dim=-1)

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load weights whose names are relative to the decoder (``quantizer.*``...)."""
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name not in params:
                raise KeyError(f"unexpected qwen3-tts tokenizer weight: {name}")
            default_weight_loader(params[name], tensor)
            loaded.add(name)
        missing = set(params) - loaded
        if missing:
            raise RuntimeError(f"missing {len(missing)} weights, e.g. {sorted(missing)[:8]}")
        return loaded


@torch.no_grad()
def load_qwen3_tts_tokenizer_decoder(
    speech_tokenizer_dir: str,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> tuple[Qwen3TTSTokenizerDecoder, Qwen3TTSTokenizerConfig]:
    """Build and load the 12Hz decoder from ``speech_tokenizer/model.safetensors``."""
    config = Qwen3TTSTokenizerConfig.from_pretrained(speech_tokenizer_dir)
    decoder = Qwen3TTSTokenizerDecoder(
        config.decoder_config, dtype=dtype, device=torch.device(device)
    )

    def _decoder_weights() -> Iterable[tuple[str, torch.Tensor]]:
        for name, tensor in iter_safetensors(speech_tokenizer_dir):
            if name.startswith("decoder."):
                yield name[len("decoder.") :], tensor

    decoder.load_weights(_decoder_weights())
    return decoder.eval(), config


@torch.no_grad()
def load_mimi_encoder(
    speech_tokenizer_dir: str,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
):
    """Load the Mimi encoder half of the speech tokenizer via transformers."""
    from safetensors import safe_open
    from transformers import MimiConfig, MimiModel

    config = Qwen3TTSTokenizerConfig.from_pretrained(speech_tokenizer_dir)
    mimi = MimiModel(MimiConfig(**config.encoder_config))
    path = os.path.join(speech_tokenizer_dir, "model.safetensors")
    with safe_open(path, framework="pt", device="cpu") as f:
        encoder_state = {
            name[len("encoder.") :]: f.get_tensor(name)
            for name in f.keys()
            if name.startswith("encoder.")
        }
    mimi.load_state_dict(encoder_state, strict=False)
    # The decoder half is implemented in tinyinfer; drop Mimi's random decoder.
    mimi.upsample = None
    mimi.decoder_transformer = None
    mimi.decoder = None
    return mimi.to(dtype=dtype, device=device).eval()


@torch.no_grad()
def encode_audio_codes(
    mimi,
    waveform: torch.Tensor,
    *,
    num_quantizers: int = 16,
) -> torch.Tensor:
    """Encode mono 24kHz waveform ``(T,)`` -> codes ``(frames, 16)`` int64."""
    input_values = waveform.to(device=mimi.device, dtype=mimi.dtype).view(1, 1, -1)
    out = mimi.encode(input_values=input_values, padding_mask=None, return_dict=True)
    codes = out.audio_codes[0, :num_quantizers]
    return codes.transpose(0, 1).contiguous()
