"""Qwen2 dense decoder (Qwen2.5-0.5B backbone used as CosyVoice2's speech LM).

Implements the HF ``Qwen2ForCausalLM`` decoder stack with tinyops RMSNorm /
linear layers (``LinearBase``, so ``quantization="w8a8"`` is supported), GQA
attention (14 query heads / 2 KV heads, head_dim 64), LLaMA-style RoPE
(``rope_theta=1e6``) and an incremental per-request KV cache.

``CosyVoice2LM`` adds the CosyVoice2 speech-token head: ``sos`` / ``task_id``
embeddings, speech-token embedding table, ``llm_decoder`` projection to
``speech_token_size + 3`` logits and the official RAS (repetition-aware)
nucleus sampling.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass

import tinyops
import torch
import torch.nn.functional as F
from torch import nn

from ..layers.linear import LinearBase
from ..utils.weights import default_weight_loader
from .base import BaseModel


@dataclass
class Qwen2Config:
    """HF ``Qwen2Config`` fields used at inference time."""

    vocab_size: int = 151936
    hidden_size: int = 896
    intermediate_size: int = 4864
    num_hidden_layers: int = 24
    num_attention_heads: int = 14
    num_key_value_heads: int = 2
    head_dim: int = 64
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768
    dtype: str = "bfloat16"

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_json_file(cls, path: str) -> Qwen2Config:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw.get("llm"), dict):
            raw = raw["llm"]
        return cls.from_dict(raw)

    @classmethod
    def from_pretrained(cls, model_path: str) -> Qwen2Config:
        return cls.from_json_file(os.path.join(model_path, "config.json"))

    @classmethod
    def from_dict(cls, raw: dict) -> Qwen2Config:
        hidden = int(raw.get("hidden_size", 896))
        heads = int(raw.get("num_attention_heads", 14))
        kv_heads = int(raw.get("num_key_value_heads", heads))
        return cls(
            vocab_size=int(raw.get("vocab_size", 151936)),
            hidden_size=hidden,
            intermediate_size=int(raw.get("intermediate_size", 4864)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 24)),
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            head_dim=int(raw.get("head_dim", hidden // heads)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1000000.0)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 32768)),
            dtype=raw.get("torch_dtype", raw.get("dtype", "bfloat16")),
        )

    def to_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "max_position_embeddings": self.max_position_embeddings,
        }


class RMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tinyops.rmsnorm(x.contiguous(), self.weight, self.eps)


class Qwen2RotaryEmbedding(nn.Module):
    """LLaMA-style RoPE: ``inv_freq`` in fp32, cos/sin duplicated over halves."""

    def __init__(self, head_dim: int, theta: float = 1000000.0, device: torch.device | None = None):
        super().__init__()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn, *args, **kwargs):
        def convert(buffer: torch.Tensor) -> torch.Tensor:
            converted = fn(buffer)
            if converted.dtype in (torch.float16, torch.bfloat16):
                return buffer.to(device=converted.device, dtype=torch.float32)
            return converted

        return super()._apply(convert, *args, **kwargs)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """``positions``: ``(T,)`` absolute positions -> cos/sin ``(T, head_dim)``."""
        freqs = torch.outer(positions.float(), self.inv_freq)  # (T, head_dim / 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """``x``: ``(B, T, H, D)``; ``cos``/``sin``: ``(T, D)``."""
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    return x * cos + _rotate_half(x) * sin


class KVCache:
    """Per-request incremental KV cache (one ``(k, v)`` pair per layer)."""

    def __init__(self) -> None:
        self.keys: list[torch.Tensor | None] = []
        self.values: list[torch.Tensor | None] = []

    def __len__(self) -> int:
        return len(self.keys)

    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> None:
        while len(self.keys) <= layer_idx:
            self.keys.append(None)
            self.values.append(None)
        self.keys[layer_idx] = key
        self.values[layer_idx] = value

    def get(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if layer_idx >= len(self.keys) or self.keys[layer_idx] is None:
            return None
        return self.keys[layer_idx], self.values[layer_idx]

    @property
    def length(self) -> int:
        for key in self.keys:
            if key is not None:
                return key.shape[2]
        return 0


class Qwen2Attention(nn.Module):
    def __init__(
        self,
        config: Qwen2Config,
        layer_idx: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.q_proj = LinearBase(
            config.hidden_size, self.num_heads * self.head_dim, bias=True,
            dtype=dtype, device=device, quantization=quantization,
        )
        self.k_proj = LinearBase(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=True,
            dtype=dtype, device=device, quantization=quantization,
        )
        self.v_proj = LinearBase(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=True,
            dtype=dtype, device=device, quantization=quantization,
        )
        self.o_proj = LinearBase(
            self.num_heads * self.head_dim, config.hidden_size, bias=False,
            dtype=dtype, device=device, quantization=quantization,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        batch, q_len, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(batch, q_len, self.num_heads, self.head_dim)
        key = self.k_proj(hidden_states).view(batch, q_len, self.num_kv_heads, self.head_dim)
        value = self.v_proj(hidden_states).view(batch, q_len, self.num_kv_heads, self.head_dim)
        query = apply_rotary_pos_emb(query, cos, sin)
        key = apply_rotary_pos_emb(key, cos, sin)
        past_len = 0
        if cache is not None:
            past = cache.get(self.layer_idx)
            if past is not None:
                past_key, past_value = past
                past_len = past_key.shape[1]
                key = torch.cat((past_key, key), dim=1)
                value = torch.cat((past_value, value), dim=1)
            cache.update(self.layer_idx, key, value)
        query = query.transpose(1, 2)  # (B, H, T, D)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        if self.num_kv_heads != self.num_heads:
            groups = self.num_heads // self.num_kv_heads
            key = (
                key[:, :, None]
                .expand(batch, self.num_kv_heads, groups, key.shape[2], self.head_dim)
                .reshape(batch, self.num_heads, key.shape[2], self.head_dim)
            )
            value = (
                value[:, :, None]
                .expand(batch, self.num_kv_heads, groups, value.shape[2], self.head_dim)
                .reshape(batch, self.num_heads, value.shape[2], self.head_dim)
            )
        is_causal = q_len > 1 and past_len == 0
        attn = F.scaled_dot_product_attention(
            query, key, value, dropout_p=0.0, is_causal=is_causal
        )
        attn = attn.transpose(1, 2).reshape(batch, q_len, self.num_heads * self.head_dim)
        return self.o_proj(attn)


class Qwen2MLP(nn.Module):
    def __init__(
        self,
        config: Qwen2Config,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.gate_proj = LinearBase(
            config.hidden_size, config.intermediate_size, bias=False,
            dtype=dtype, device=device, quantization=quantization,
        )
        self.up_proj = LinearBase(
            config.hidden_size, config.intermediate_size, bias=False,
            dtype=dtype, device=device, quantization=quantization,
        )
        self.down_proj = LinearBase(
            config.intermediate_size, config.hidden_size, bias=False,
            dtype=dtype, device=device, quantization=quantization,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen2Config,
        layer_idx: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device
        )
        self.self_attn = Qwen2Attention(
            config, layer_idx, dtype=dtype, device=device, quantization=quantization
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device
        )
        self.mlp = Qwen2MLP(config, dtype=dtype, device=device, quantization=quantization)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cos, sin, cache)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class Qwen2Model(nn.Module):
    """Decoder stack: token embeddings + layers + final RMSNorm (no lm_head)."""

    def __init__(
        self,
        config: Qwen2Config,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, dtype=dtype, device=device)
        self.layers = nn.ModuleList(
            [
                Qwen2DecoderLayer(
                    config, layer_idx, dtype=dtype, device=device, quantization=quantization
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
        self.rotary_emb = Qwen2RotaryEmbedding(config.head_dim, config.rope_theta, device=device)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        start_pos: int = 0,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Run ``inputs_embeds`` ``(B, T, H)`` placed at positions ``[start_pos, start_pos+T)``."""
        q_len = inputs_embeds.shape[1]
        positions = torch.arange(start_pos, start_pos + q_len, device=inputs_embeds.device)
        cos, sin = self.rotary_emb(positions, inputs_embeds.dtype)
        hidden_states = inputs_embeds
        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin, cache)
        return self.norm(hidden_states)


def nucleus_sampling(weighted_scores: torch.Tensor, top_p: float = 0.8, top_k: int = 25) -> int:
    """Top-p / top-k nucleus sampling (port of ``cosyvoice.utils.common.nucleus_sampling``)."""
    sorted_values, sorted_indices = weighted_scores.softmax(dim=0).sort(descending=True, stable=True)
    probs: list[torch.Tensor] = []
    indices: list[torch.Tensor] = []
    cum_prob = 0.0
    for value, index in zip(sorted_values.tolist(), sorted_indices.tolist()):
        if cum_prob < top_p and len(probs) < top_k:
            cum_prob += value
            probs.append(value)
            indices.append(index)
        else:
            break
    prob_tensor = torch.tensor(probs, dtype=weighted_scores.dtype, device=weighted_scores.device)
    index_tensor = torch.tensor(indices, dtype=torch.long, device=weighted_scores.device)
    return int(index_tensor[prob_tensor.multinomial(1, replacement=True)].item())


def random_sampling(weighted_scores: torch.Tensor) -> int:
    return int(weighted_scores.softmax(dim=0).multinomial(1, replacement=True).item())


def ras_sampling(
    weighted_scores: torch.Tensor,
    decoded_tokens: list[int],
    sampling: int,
    top_p: float = 0.8,
    top_k: int = 25,
    win_size: int = 10,
    tau_r: float = 0.1,
) -> int:
    """Repetition-aware sampling: fall back to full-vocab sampling when repeating."""
    top_ids = nucleus_sampling(weighted_scores, top_p=top_p, top_k=top_k)
    rep_num = sum(1 for token in decoded_tokens[-win_size:] if token == top_ids)
    if rep_num >= win_size * tau_r:
        scores = weighted_scores.clone()
        scores[top_ids] = -float("inf")
        top_ids = random_sampling(scores)
    return top_ids


class CosyVoice2LM(BaseModel):
    """CosyVoice2 speech LM: Qwen2.5-0.5B + speech token embeddings / head."""

    def __init__(
        self,
        config: Qwen2Config,
        speech_token_size: int = 6561,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.config = config
        self.speech_token_size = speech_token_size
        self.dtype = dtype
        self.device = device
        self.llm_embedding = nn.Embedding(2, config.hidden_size, dtype=dtype, device=device)
        self.speech_embedding = nn.Embedding(
            speech_token_size + 3, config.hidden_size, dtype=dtype, device=device
        )
        self.llm_decoder = LinearBase(
            config.hidden_size, speech_token_size + 3, bias=True,
            dtype=dtype, device=device, quantization=quantization,
        )
        self.model = Qwen2Model(config, dtype=dtype, device=device, quantization=quantization)

    @torch.no_grad()
    def quantize_weights(self) -> int:
        count = 0
        for module in self.modules():
            if isinstance(module, LinearBase):
                module.quantize_weights()
                count += 1
        return count

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        buffers = dict(self.named_buffers())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name in params:
                default_weight_loader(params[name], tensor)
            elif name in buffers:
                buffer = buffers[name]
                if tuple(buffer.shape) != tuple(tensor.shape):
                    raise ValueError(
                        f"buffer shape mismatch for {name}: {tuple(buffer.shape)} vs {tuple(tensor.shape)}"
                    )
                buffer.copy_(tensor)
            else:
                raise KeyError(f"unexpected cosyvoice2 llm weight: {name}")
            loaded.add(name)
        missing = set(self.state_dict()) - loaded
        if missing:
            raise RuntimeError(f"missing {len(missing)} llm weights, e.g. {sorted(missing)[:8]}")
        return loaded

    @torch.no_grad()
    def forward_one_step(
        self, inputs_embeds: torch.Tensor, start_pos: int, cache: KVCache | None = None
    ) -> torch.Tensor:
        return self.model(inputs_embeds, start_pos=start_pos, cache=cache)

    @torch.no_grad()
    def generate(
        self,
        text_ids: torch.Tensor,
        prompt_text_len: int,
        prompt_speech_token: torch.Tensor,
        *,
        sampling: int = 25,
        max_token_text_ratio: float = 20.0,
        min_token_text_ratio: float = 2.0,
        seed: int | None = None,
    ) -> list[int]:
        """Autoregressively decode speech tokens given prompt text + prompt speech tokens.

        ``text_ids`` is ``(1, L)`` int64 with ``[prompt_text_ids, gen_text_ids]``
        concatenated (as in the official ``Qwen2LM.inference``);
        ``prompt_text_len`` is the number of prompt text tokens.
        ``prompt_speech_token`` is ``(1, Lp)`` int64.
        Returns the list of generated speech tokens (``stop_token_ids`` excluded).
        """
        if seed is not None:
            torch.manual_seed(seed)
        device = self.device
        text = text_ids
        text_len = int(text.shape[1])
        text_embeds = self.model.embed_tokens(text.to(device))
        sos_emb = self.llm_embedding.weight[0].reshape(1, 1, -1)
        task_id_emb = self.llm_embedding.weight[1].reshape(1, 1, -1)
        if prompt_speech_token.shape[1] != 0:
            prompt_speech_embeds = self.speech_embedding(prompt_speech_token.to(device))
        else:
            prompt_speech_embeds = torch.zeros(
                1, 0, self.config.hidden_size, dtype=self.dtype, device=device
            )
        lm_input = torch.cat((sos_emb, text_embeds, task_id_emb, prompt_speech_embeds), dim=1)

        gen_text_len = text_len - prompt_text_len
        min_len = int(gen_text_len * min_token_text_ratio)
        max_len = int(gen_text_len * max_token_text_ratio)
        eos_token = self.speech_token_size
        stop_token_ids = [eos_token, eos_token + 1, eos_token + 2]

        cache = KVCache()
        out_tokens: list[int] = []
        offset = 0
        step_input = lm_input
        for i in range(max_len):
            hidden = self.forward_one_step(step_input, start_pos=offset, cache=cache)
            logp = self.llm_decoder(hidden[:, -1]).float().log_softmax(dim=-1)[0]
            if i < min_len:
                logp[eos_token] = -float("inf")
            top_ids = ras_sampling(logp, out_tokens, sampling)
            if top_ids in stop_token_ids:
                break
            out_tokens.append(top_ids)
            offset += step_input.shape[1]
            step_input = self.speech_embedding.weight[top_ids].reshape(1, 1, -1)
        return out_tokens
