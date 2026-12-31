"""Qwen3-ASR-1.7B model (audio encoder + Qwen3 text decoder).

Checkpoint layout (``Qwen/Qwen3-ASR-1.7B``)::

    thinker.audio_tower.conv2d{1,2,3}.{weight,bias}
    thinker.audio_tower.conv_out.weight
    thinker.audio_tower.layers.{0..23}.{self_attn,final_layer_norm,fc1,fc2,...}
    thinker.audio_tower.ln_post.{weight,bias}
    thinker.audio_tower.proj1.{weight,bias}      # projector
    thinker.audio_tower.proj2.{weight,bias}
    thinker.model.embed_tokens.weight
    thinker.model.layers.{0..27}.*               # Qwen3 dense text decoder
    thinker.model.norm.weight
    thinker.lm_head.weight

The audio encoder follows the official ``qwen_asr`` implementation: 128-bin
log-mel features are split into 100-frame chunks, downsampled 8x in time by
three stride-2 convolutions, projected to ``d_model`` with a learned positional
embedding per chunk, attended over non-causal windows of 104 post-CNN frames
and projected to the text hidden size by ``proj1/act/proj2``.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import tinyops
import torch
import torch.nn.functional as F
from torch import nn

from ..layers.linear import Embedding, LinearBase
from ..utils.weights import default_weight_loader
from .base import BaseModel
from .qwen3 import KVCache, Qwen3Config, Qwen3Model


def normalize_quantization(value: str | None) -> str | None:
    if value in (None, "", "none"):
        return None
    if value == "w8a8":
        return value
    raise ValueError(f"unsupported quantization: {value!r} (supported: 'w8a8')")


@dataclass
class Qwen3ASRAudioConfig:
    d_model: int = 1024
    encoder_layers: int = 24
    encoder_attention_heads: int = 16
    encoder_ffn_dim: int = 4096
    downsample_hidden_size: int = 480
    num_mel_bins: int = 128
    n_window: int = 50
    n_window_infer: int = 800
    output_dim: int = 2048
    max_source_positions: int = 1500
    conv_chunksize: int = 500

    @classmethod
    def from_dict(cls, raw: dict) -> Qwen3ASRAudioConfig:
        return cls(
            d_model=int(raw.get("d_model", 1024)),
            encoder_layers=int(raw.get("encoder_layers", 24)),
            encoder_attention_heads=int(raw.get("encoder_attention_heads", 16)),
            encoder_ffn_dim=int(raw.get("encoder_ffn_dim", 4096)),
            downsample_hidden_size=int(raw.get("downsample_hidden_size", 480)),
            num_mel_bins=int(raw.get("num_mel_bins", 128)),
            n_window=int(raw.get("n_window", 50)),
            n_window_infer=int(raw.get("n_window_infer", 800)),
            output_dim=int(raw.get("output_dim", 2048)),
            max_source_positions=int(raw.get("max_source_positions", 1500)),
            conv_chunksize=int(raw.get("conv_chunksize", 500)),
        )


@dataclass
class Qwen3ASRConfig:
    audio_config: Qwen3ASRAudioConfig
    text_config: Qwen3Config
    audio_start_token_id: int = 151669
    audio_end_token_id: int = 151670
    audio_token_id: int = 151676
    eos_token_ids: tuple[int, ...] = (151643, 151645)
    pad_token_id: int = 151643
    dtype: str = "bfloat16"

    @classmethod
    def from_pretrained(cls, model_path: str) -> Qwen3ASRConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f)
        thinker = raw.get("thinker_config", raw)
        return cls.from_dict(thinker)

    @classmethod
    def from_dict(cls, raw: dict) -> Qwen3ASRConfig:
        text_raw = raw.get("text_config", {})
        eos = raw.get("eos_token_id", [151643, 151645])
        if isinstance(eos, int):
            eos = [eos]
        return cls(
            audio_config=Qwen3ASRAudioConfig.from_dict(raw.get("audio_config", {})),
            text_config=Qwen3Config.from_dict(text_raw),
            audio_start_token_id=int(raw.get("audio_start_token_id", 151669)),
            audio_end_token_id=int(raw.get("audio_end_token_id", 151670)),
            audio_token_id=int(raw.get("audio_token_id", 151676)),
            eos_token_ids=tuple(int(t) for t in eos),
            pad_token_id=int(text_raw.get("pad_token_id") or 151643),
            dtype=str(raw.get("dtype", raw.get("torch_dtype", "bfloat16"))),
        )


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


class SinusoidsPositionEmbedding(nn.Module):
    """Fixed sinusoid table ``(max_source_positions, channels)`` in float32."""

    def __init__(self, length: int, channels: int, max_timescale: float = 10000.0) -> None:
        super().__init__()
        log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2).float())
        scaled_time = torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
        self.register_buffer(
            "positional_embedding",
            torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1),
            persistent=False,
        )


class Qwen3ASRAudioAttention(nn.Module):
    def __init__(
        self,
        config: Qwen3ASRAudioConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.embed_dim = config.d_model
        self.num_heads = config.encoder_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim**-0.5
        self.k_proj = LinearBase(
            self.embed_dim,
            self.embed_dim,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.v_proj = LinearBase(
            self.embed_dim,
            self.embed_dim,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.q_proj = LinearBase(
            self.embed_dim,
            self.embed_dim,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.out_proj = LinearBase(
            self.embed_dim,
            self.embed_dim,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        tokens = hidden_states.shape[0]
        q = self.q_proj(hidden_states).reshape(tokens, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).reshape(tokens, self.num_heads, self.head_dim)
        v = self.v_proj(hidden_states).reshape(tokens, self.num_heads, self.head_dim)
        out = tinyops.attention_prefill(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            is_causal=False,
            sm_scale=self.scale,
            cu_seqlens_q=cu_seqlens,
        )
        return self.out_proj(out.reshape(tokens, self.embed_dim).contiguous())


class Qwen3ASRAudioEncoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen3ASRAudioConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.self_attn = Qwen3ASRAudioAttention(
            config, dtype=dtype, device=device, quantization=quantization
        )
        self.self_attn_layer_norm = LayerNorm(
            config.d_model, dtype=dtype, device=device
        )
        self.final_layer_norm = LayerNorm(config.d_model, dtype=dtype, device=device)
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

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cu_seqlens)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.fc1(hidden_states)
        hidden_states = tinyops.gelu(hidden_states.contiguous())
        hidden_states = self.fc2(hidden_states)
        return residual + hidden_states


def _post_cnn_len(length: int) -> int:
    """Number of valid time steps after three stride-2 ``k=3, p=1`` convs."""
    for _ in range(3):
        length = (length - 1) // 2 + 1 if length > 0 else 0
    return length


class Qwen3ASRAudioEncoder(nn.Module):
    def __init__(
        self,
        config: Qwen3ASRAudioConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.num_mel_bins = config.num_mel_bins
        self.n_window = config.n_window
        self.n_window_infer = config.n_window_infer
        self.positional_embedding = SinusoidsPositionEmbedding(
            config.max_source_positions, config.d_model
        )
        if device is not None:
            self.positional_embedding.to(device=device)
        self.conv2d1 = nn.Conv2d(
            1, config.downsample_hidden_size, 3, 2, padding=1, dtype=dtype, device=device
        )
        self.conv2d2 = nn.Conv2d(
            config.downsample_hidden_size,
            config.downsample_hidden_size,
            3,
            2,
            padding=1,
            dtype=dtype,
            device=device,
        )
        self.conv2d3 = nn.Conv2d(
            config.downsample_hidden_size,
            config.downsample_hidden_size,
            3,
            2,
            padding=1,
            dtype=dtype,
            device=device,
        )
        freq_out = config.num_mel_bins
        for _ in range(3):
            freq_out = (freq_out + 1) // 2
        self.conv_out = LinearBase(
            config.downsample_hidden_size * freq_out,
            config.d_model,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.layers = nn.ModuleList(
            [
                Qwen3ASRAudioEncoderLayer(
                    config, dtype=dtype, device=device, quantization=quantization
                )
                for _ in range(config.encoder_layers)
            ]
        )
        self.ln_post = LayerNorm(config.d_model, dtype=dtype, device=device)
        self.proj1 = LinearBase(
            config.d_model,
            config.d_model,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.proj2 = LinearBase(
            config.d_model,
            config.output_dim,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        """``input_features`` ``(num_mel_bins, T)`` -> audio embeddings ``(N, output_dim)``."""
        if input_features.dim() == 3:
            input_features = input_features[0]
        device = input_features.device
        mel_len = input_features.shape[-1]
        chunk_len = self.n_window * 2
        num_chunks = (mel_len + chunk_len - 1) // chunk_len
        chunk_lengths = [chunk_len] * num_chunks
        rem = mel_len % chunk_len
        if rem:
            chunk_lengths[-1] = rem
        max_chunk = max(chunk_lengths)
        total = num_chunks * max_chunk
        mel = input_features
        if total > mel_len:
            mel = F.pad(mel, (0, total - mel_len))
        # (num_chunks, 1, num_mel_bins, max_chunk)
        chunks = mel.reshape(self.num_mel_bins, num_chunks, max_chunk).permute(1, 0, 2).unsqueeze(1)
        embeds = []
        for chunk in chunks.split(self.config.conv_chunksize, dim=0):
            x = F.gelu(self.conv2d1(chunk))
            x = F.gelu(self.conv2d2(x))
            x = F.gelu(self.conv2d3(x))
            embeds.append(x)
        x = torch.cat(embeds, dim=0)
        batch, channels, freqs, steps = x.shape
        x = self.conv_out(x.permute(0, 3, 1, 2).contiguous().view(batch, steps, channels * freqs))
        pos = self.positional_embedding.positional_embedding[:steps].unsqueeze(0).to(x.dtype)
        x = x + pos

        post_lengths = [_post_cnn_len(length) for length in chunk_lengths]
        hidden_states = torch.cat(
            [x[i, :length] for i, length in enumerate(post_lengths)], dim=0
        )
        total_valid = hidden_states.shape[0]
        max_len_after_cnn = max(post_lengths)
        window_aftercnn = max_len_after_cnn * (self.n_window_infer // (self.n_window * 2))
        window_lens = [window_aftercnn] * (total_valid // window_aftercnn)
        remainder = total_valid % window_aftercnn
        if remainder:
            window_lens.append(remainder)
        offsets = [0]
        for length in window_lens:
            offsets.append(offsets[-1] + length)
        cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=device)

        for layer in self.layers:
            hidden_states = layer(hidden_states, cu_seqlens)
        hidden_states = self.ln_post(hidden_states)
        hidden_states = self.proj1(hidden_states)
        hidden_states = tinyops.gelu(hidden_states.contiguous())
        return self.proj2(hidden_states)


class Qwen3ASRModel(BaseModel):
    """Audio encoder + Qwen3 text decoder + LM head."""

    def __init__(
        self,
        config: Qwen3ASRConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.quantization = normalize_quantization(quantization)
        text = config.text_config
        self.audio_tower = Qwen3ASRAudioEncoder(
            config.audio_config,
            dtype=dtype,
            device=device,
            quantization=self.quantization,
        )
        self.embed_tokens = Embedding(text.vocab_size, text.hidden_size, dtype=dtype, device=device)
        self.text_model = Qwen3Model(
            text, dtype=dtype, device=device, quantization=self.quantization
        )
        self.lm_head = LinearBase(
            text.hidden_size,
            text.vocab_size,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=self.quantization,
        )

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
        audio_prefix = "thinker.audio_tower."
        text_prefix = "thinker.model."
        for name, tensor in weights:
            if name.startswith(audio_prefix):
                target = "audio_tower." + name[len(audio_prefix) :]
            elif name == "thinker.lm_head.weight":
                target = "lm_head.weight"
            elif name.startswith(text_prefix):
                rest = name[len(text_prefix) :]
                target = "embed_tokens.weight" if rest == "embed_tokens.weight" else "text_model." + rest
            else:
                raise KeyError(f"unexpected qwen3-asr weight: {name}")
            if target not in params:
                raise KeyError(f"unexpected qwen3-asr weight: {name} -> {target}")
            default_weight_loader(params[target], tensor)
            loaded.add(target)
        missing = set(params) - loaded
        if missing:
            raise RuntimeError(f"missing {len(missing)} weights, e.g. {sorted(missing)[:8]}")
        if self.quantization is None:
            # tie_word_embeddings=true: lm_head and embed_tokens hold the same tensor.
            self.lm_head.weight = self.embed_tokens.weight
        return loaded

    def encode_audio(self, input_features: torch.Tensor) -> torch.Tensor:
        """``(num_mel_bins, T)`` -> audio embeddings ``(N, hidden_size)``."""
        return self.audio_tower(input_features)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """``(T,)`` token ids -> ``(T, hidden_size)`` embeddings."""
        return self.embed_tokens(input_ids)

    def forward_hidden(
        self, hidden_states: torch.Tensor, cache: KVCache | None = None
    ) -> torch.Tensor:
        """``(T, hidden_size)`` -> post-norm text hidden states ``(T, hidden_size)``."""
        return self.text_model(hidden_states, cache)

    def logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``(..., hidden_size)`` -> vocabulary logits ``(..., vocab_size)``."""
        return self.lm_head(hidden_states)
