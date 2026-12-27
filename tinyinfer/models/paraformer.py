"""FunASR Paraformer (paraformer-large) non-autoregressive ASR model.

Mirrors the official FunASR ``Paraformer`` (``encoder: SANMEncoder``,
``predictor: CifPredictorV2``, ``decoder: ParaformerSANMDecoder``):

* Encoder: input ``Linear(input_size -> hidden)`` is implicit (``encoders0``
  first layer's ``linear_q_k_v`` takes ``input_size`` = 560); input is scaled by
  ``sqrt(512)``, sinusoidal position encoding is added (FunASR's formula:
  positions start at 1, ``log(10000) / (depth/2 - 1)``), then 1 + 49 SANM
  layers: pre-LayerNorm, multi-head self-attention (4 heads x 128, non-causal)
  + FSMN memory on the value stream (depthwise conv1d kernel 11, residual),
  residual (skipped for the first layer where 560 != 512), pre-LayerNorm FFN
  (512 -> 2048 ReLU -> 512), then ``after_norm``.
* Predictor (CIF v2): ``relu(conv1d(hidden, hidden, k=3, pad=1))`` -> linear ->
  sigmoid -> alphas; tail threshold 0.45 added to the first frame and a
  trailing frame; cumulative-sum firing produces ``floor(sum(alphas))``
  acoustic embeddings (weighted frame sums) and peak positions.
* Decoder: 16 non-autoregressive layers taking the acoustic embeddings as
  queries and encoder memory as keys/values: LayerNorm -> FFN
  (512 -> 2048 ReLU -> LayerNorm -> 512, no residual), FSMN memory block on
  the residual stream, cross-attention to the encoder (4 heads x 128), plus one
  FFN-only layer (``decoders3``), then ``after_norm`` and ``output_layer``
  (8404 vocab). No KV cache and no autoregressive loop.

Tensor names match the FunASR checkpoint exactly, so ``load_weights`` is a
strict name-to-parameter load. Linear layers are :class:`LinearBase`
(``quantization="w8a8"`` supported for the linear layers; FSMN / CIF
convolutions stay floating point).
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass, field

import tinyops
import torch
from torch import nn

from ..layers.linear import LinearBase
from ..utils.weights import default_weight_loader
from .base import BaseModel

_SQRT2 = math.sqrt(2.0)


def normalize_quantization(value: str | None) -> str | None:
    if value in (None, "", "none"):
        return None
    if value == "w8a8":
        return value
    raise ValueError(f"unsupported quantization: {value!r} (supported: 'w8a8')")


@dataclass
class ParaformerConfig:
    """Paraformer architecture + frontend configuration (tinyinfer ``config.json``)."""

    model_type: str = "paraformer"
    vocab_size: int = 8404
    hidden_size: int = 512
    intermediate_size: int = 2048
    num_attention_heads: int = 4
    head_dim: int = 128
    num_encoder_layers: int = 50
    num_decoder_layers: int = 16
    num_decoder_ffn_layers: int = 1
    fsmn_kernel_size: int = 11
    decoder_fsmn_kernel_size: int = 11
    predictor_kernel_size: int = 3
    predictor_threshold: float = 1.0
    predictor_tail_threshold: float = 0.45
    blank_id: int = 0
    sos_id: int = 1
    eos_id: int = 2
    frontend: dict = field(default_factory=dict)
    tokens_file: str = "tokens.json"
    dtype: str = "float32"

    @property
    def input_size(self) -> int:
        n_mels = int(self.frontend.get("n_mels", 80))
        lfr_m = int(self.frontend.get("lfr_m", 1))
        return n_mels * lfr_m

    @classmethod
    def from_pretrained(cls, model_path: str) -> ParaformerConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, raw: dict) -> ParaformerConfig:
        hidden = int(raw.get("hidden_size", 512))
        heads = int(raw.get("num_attention_heads", 4))
        head_dim = int(raw.get("head_dim", hidden // heads))
        if heads * head_dim != hidden:
            raise ValueError(
                f"num_attention_heads * head_dim ({heads * head_dim}) != hidden_size ({hidden})"
            )
        return cls(
            model_type=raw.get("model_type", "paraformer"),
            vocab_size=int(raw.get("vocab_size", 8404)),
            hidden_size=hidden,
            intermediate_size=int(raw.get("intermediate_size", 2048)),
            num_attention_heads=heads,
            head_dim=head_dim,
            num_encoder_layers=int(raw.get("num_encoder_layers", 50)),
            num_decoder_layers=int(raw.get("num_decoder_layers", 16)),
            num_decoder_ffn_layers=int(raw.get("num_decoder_ffn_layers", 1)),
            fsmn_kernel_size=int(raw.get("fsmn_kernel_size", 11)),
            decoder_fsmn_kernel_size=int(raw.get("decoder_fsmn_kernel_size", 11)),
            predictor_kernel_size=int(raw.get("predictor_kernel_size", 3)),
            predictor_threshold=float(raw.get("predictor_threshold", 1.0)),
            predictor_tail_threshold=float(raw.get("predictor_tail_threshold", 0.45)),
            blank_id=int(raw.get("blank_id", 0)),
            sos_id=int(raw.get("sos_id", 1)),
            eos_id=int(raw.get("eos_id", 2)),
            frontend=dict(raw.get("frontend") or {}),
            tokens_file=str(raw.get("tokens_file", "tokens.json")),
            dtype=raw.get("torch_dtype", raw.get("dtype", "float32")),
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


class Conv1dOverTime(nn.Module):
    """``nn.Conv1d`` over the time axis of ``(T, C)`` sequences via unfold + ``tinyops.linear``.

    Keeps the PyTorch weight layout ``(out_channels, in_channels, kernel_size)``
    so checkpoint names load directly.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        pad_left: int,
        pad_right: int,
        bias: bool = True,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, dtype=dtype, device=device)
        )
        self.bias = (
            nn.Parameter(torch.zeros(out_channels, dtype=dtype, device=device)) if bias else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, C) contiguous -> padded (T + pad_left + pad_right, C)
        tokens = x.shape[0]
        if self.pad_left > 0:
            x = torch.cat((x.new_zeros(self.pad_left, self.in_channels), x), dim=0)
        if self.pad_right > 0:
            x = torch.cat((x, x.new_zeros(self.pad_right, self.in_channels)), dim=0)
        windows = x.unfold(0, self.kernel_size, 1).reshape(tokens, self.in_channels * self.kernel_size)
        weight = self.weight.reshape(self.out_channels, self.in_channels * self.kernel_size)
        return tinyops.linear(windows.contiguous(), weight.contiguous(), self.bias)


class FSMNBlock(nn.Module):
    """FunASR FSMN memory block: depthwise conv1d over time (kernel 11) + residual."""

    def __init__(
        self,
        hidden_size: int,
        kernel_size: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.left_padding = (kernel_size - 1) // 2
        self.right_padding = kernel_size - 1 - self.left_padding
        self.weight = nn.Parameter(
            torch.empty(hidden_size, 1, kernel_size, dtype=dtype, device=device)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.shape[0]
        if self.left_padding > 0:
            x = torch.cat((x.new_zeros(self.left_padding, self.hidden_size), x), dim=0)
        if self.right_padding > 0:
            x = torch.cat((x, x.new_zeros(self.right_padding, self.hidden_size)), dim=0)
        windows = x.unfold(0, self.kernel_size, 1)  # (T, D, K)
        conv = (windows * self.weight[:, 0, :]).sum(dim=-1)
        residual = x[self.left_padding : self.left_padding + tokens]
        return conv + residual


def sinusoidal_position_encoding(
    tokens: int, depth: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """FunASR ``SinusoidalPositionEncoder``: positions start at 1, denominator ``depth/2 - 1``."""
    positions = torch.arange(1, tokens + 1, dtype=torch.float32, device=device)
    log_timescale_increment = math.log(10000.0) / (depth / 2 - 1)
    inv_timescales = torch.exp(
        torch.arange(depth // 2, dtype=torch.float32, device=device) * (-log_timescale_increment)
    )
    scaled_time = positions[:, None] * inv_timescales[None, :]
    encoding = torch.cat((torch.sin(scaled_time), torch.cos(scaled_time)), dim=1)
    return encoding.to(dtype)


class SANMAttention(nn.Module):
    """Encoder self-attention + FSMN memory on the value stream."""

    def __init__(
        self,
        config: ParaformerConfig,
        in_size: int,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.hidden_size = hidden
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.linear_q_k_v = LinearBase(
            in_size, hidden * 3, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.linear_out = LinearBase(
            hidden, hidden, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.fsmn_block = FSMNBlock(hidden, config.fsmn_kernel_size, dtype, device)

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        tokens = x.shape[0]
        qkv = self.linear_q_k_v(x)
        q, k, v = qkv.split(self.hidden_size, dim=-1)
        fsmn_memory = self.fsmn_block(v.contiguous())
        q = q.reshape(tokens, self.num_heads, self.head_dim).contiguous()
        k = k.reshape(tokens, self.num_heads, self.head_dim).contiguous()
        v = v.reshape(tokens, self.num_heads, self.head_dim).contiguous()
        out = tinyops.attention_prefill(
            q, k, v, is_causal=False, sm_scale=self.scale, cu_seqlens_q=cu_seqlens
        )
        out = out.reshape(tokens, self.hidden_size).contiguous()
        return self.linear_out(out) + fsmn_memory


class PositionwiseFeedForward(nn.Module):
    """Encoder FFN: ``w_2(relu(w_1(x)))`` (both with bias)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.w_1 = LinearBase(
            hidden_size,
            intermediate_size,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.w_2 = LinearBase(
            intermediate_size,
            hidden_size,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(torch.relu(self.w_1(x)).contiguous())


class SANMEncoderLayer(nn.Module):
    """FunASR ``EncoderLayerSANM`` with ``normalize_before=True``."""

    def __init__(
        self,
        config: ParaformerConfig,
        in_size: int,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.in_size = in_size
        self.hidden_size = hidden
        self.norm1 = LayerNorm(in_size, dtype=dtype, device=device)
        self.self_attn = SANMAttention(config, in_size, dtype, device, quantization)
        self.norm2 = LayerNorm(hidden, dtype=dtype, device=device)
        self.feed_forward = PositionwiseFeedForward(
            hidden, config.intermediate_size, dtype, device, quantization
        )

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        residual = x
        hidden = self.norm1(x)
        hidden = self.self_attn(hidden, cu_seqlens)
        x = residual + hidden if self.in_size == self.hidden_size else hidden
        residual = x
        hidden = self.norm2(x)
        return residual + self.feed_forward(hidden)


class SANMEncoder(nn.Module):
    """FunASR ``SANMEncoder``: sinusoidal positions + ``encoders0`` + 49 ``encoders`` + norm."""

    def __init__(
        self,
        config: ParaformerConfig,
        input_size: int,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = config.hidden_size
        if config.num_encoder_layers < 1:
            raise ValueError("num_encoder_layers must be >= 1")
        self.encoders0 = nn.ModuleList(
            [SANMEncoderLayer(config, input_size, dtype, device, quantization)]
        )
        self.encoders = nn.ModuleList(
            [
                SANMEncoderLayer(config, config.hidden_size, dtype, device, quantization)
                for _ in range(config.num_encoder_layers - 1)
            ]
        )
        self.after_norm = LayerNorm(config.hidden_size, dtype=dtype, device=device)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """``feats``: ``(T, input_size)`` -> encoder memory ``(T, hidden)``."""
        if feats.dim() != 2:
            raise ValueError(f"expected (T, input_size) features, got {tuple(feats.shape)}")
        if feats.shape[1] != self.input_size:
            raise ValueError(
                f"feature dim {feats.shape[1]} does not match frontend input_size {self.input_size}"
            )
        tokens = feats.shape[0]
        x = feats * math.sqrt(self.hidden_size)
        x = x + sinusoidal_position_encoding(tokens, self.input_size, x.dtype, x.device)
        cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32, device=x.device)
        for layer in self.encoders0:
            x = layer(x, cu_seqlens)
        for layer in self.encoders:
            x = layer(x, cu_seqlens)
        return self.after_norm(x)


def _cif_v1(
    hidden: torch.Tensor, alphas: torch.Tensor, threshold: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorised CIF firing (FunASR ``cif_v1`` / ``cif_wo_hidden_v1``) for one utterance."""
    tokens = hidden.shape[0]
    device = hidden.device
    # cumulative sum in float64 then rounded to float32, like FunASR.
    prefix_sum = (
        torch.cumsum(alphas.unsqueeze(0), dim=1, dtype=torch.float64)
        .to(torch.float32)
        .squeeze(0)
    )
    prefix_sum_floor = torch.floor(prefix_sum)
    dislocation_floor = torch.roll(prefix_sum_floor, 1)
    dislocation_floor[0] = 0
    fire_idxs = (prefix_sum_floor - dislocation_floor) > 0
    fires = torch.zeros(tokens, dtype=alphas.dtype, device=device)
    fires[fire_idxs] = 1
    fires = fires + prefix_sum - prefix_sum_floor
    max_label_len = int(torch.round(alphas.sum()).item())
    if int(fire_idxs.sum().item()) == 0:
        return hidden.new_zeros(max_label_len, hidden.shape[-1]), fires
    prefix_sum_hidden = torch.cumsum(alphas.unsqueeze(-1) * hidden, dim=0)
    frames = prefix_sum_hidden[fire_idxs]
    shift_frames = torch.roll(frames, 1, dims=0)
    shift_frames[0] = 0
    remains = fires - torch.floor(fires)
    remain_frames = remains[fire_idxs].unsqueeze(-1) * hidden[fire_idxs]
    shift_remain_frames = torch.roll(remain_frames, 1, dims=0)
    shift_remain_frames[0] = 0
    frames = frames - shift_frames + shift_remain_frames - remain_frames
    frame_fires = hidden.new_zeros(max_label_len, hidden.shape[-1])
    count = min(frames.shape[0], max_label_len)
    frame_fires[:count] = frames[:count]
    return frame_fires, fires


class CifPredictor(nn.Module):
    """FunASR ``CifPredictorV2`` (inference path, single unpadded utterance)."""

    def __init__(
        self,
        config: ParaformerConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        kernel = config.predictor_kernel_size
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError(f"predictor_kernel_size must be a positive odd integer, got {kernel}")
        self.threshold = config.predictor_threshold
        self.tail_threshold = config.predictor_tail_threshold
        self.cif_conv1d = Conv1dOverTime(
            hidden,
            hidden,
            kernel_size=kernel,
            pad_left=(kernel - 1) // 2,
            pad_right=kernel - 1 - (kernel - 1) // 2,
            bias=True,
            dtype=dtype,
            device=device,
        )
        self.cif_output = LinearBase(hidden, 1, bias=True, dtype=dtype, device=device)

    def forward(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
        """``hidden``: encoder memory ``(T, hidden)``.

        Returns ``(acoustic_embeds (N, hidden), token_num, fires (T+1,), alphas (T+1,))``
        with ``N = floor(sum(alphas))`` after tail processing.
        """
        x = torch.relu(self.cif_conv1d(hidden)).contiguous()
        x = self.cif_output(x)  # (T, 1)
        alphas = torch.relu(torch.sigmoid(x).squeeze(-1))
        # tail_process_fn with an all-valid mask: one appended frame of tail_threshold.
        alphas = torch.cat((alphas, alphas.new_full((1,), self.tail_threshold)))
        hidden = torch.cat((hidden, hidden.new_zeros(1, hidden.shape[-1])), dim=0)
        token_num = int(torch.floor(alphas.sum()).item())
        frames, fires = _cif_v1(hidden, alphas, self.threshold)
        count = max(token_num, 0)
        if frames.shape[0] < count:
            frames = torch.cat((frames, frames.new_zeros(count - frames.shape[0], frames.shape[1])))
        return frames[:count], count, fires, alphas


class DecoderFFN(nn.Module):
    """FunASR ``PositionwiseFeedForwardDecoderSANM``: ``w_2(norm(relu(w_1(x))))``."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.w_1 = LinearBase(
            hidden_size,
            intermediate_size,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.norm = LayerNorm(intermediate_size, dtype=dtype, device=device)
        self.w_2 = LinearBase(
            intermediate_size,
            hidden_size,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.w_1(x)
        hidden = self.norm(torch.relu(hidden).contiguous())
        return self.w_2(hidden)


class FSMNDecoderSelfAttention(nn.Module):
    """Decoder "self attention" is a pure FSMN memory block (no QKV attention)."""

    def __init__(
        self,
        hidden_size: int,
        kernel_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.fsmn_block = FSMNBlock(hidden_size, kernel_size, dtype, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fsmn_block(x)


class DecoderCrossAttention(nn.Module):
    """FunASR ``MultiHeadedAttentionCrossAtt``: queries from decoder, keys/values from encoder."""

    def __init__(
        self,
        config: ParaformerConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.hidden_size = hidden
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.linear_q = LinearBase(
            hidden, hidden, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.linear_k_v = LinearBase(
            hidden, hidden * 2, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.linear_out = LinearBase(
            hidden, hidden, bias=True, dtype=dtype, device=device, quantization=quantization
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
    ) -> torch.Tensor:
        queries = x.shape[0]
        keys = memory.shape[0]
        q = self.linear_q(x).reshape(queries, self.num_heads, self.head_dim).contiguous()
        kv = self.linear_k_v(memory)
        k, v = kv.split(self.hidden_size, dim=-1)
        k = k.reshape(keys, self.num_heads, self.head_dim).contiguous()
        v = v.reshape(keys, self.num_heads, self.head_dim).contiguous()
        out = tinyops.attention_prefill(
            q,
            k,
            v,
            is_causal=False,
            sm_scale=self.scale,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
        )
        return self.linear_out(out.reshape(queries, self.hidden_size).contiguous())


class DecoderLayer(nn.Module):
    """FunASR ``DecoderLayerSANM`` (normalize_before, self_attn = FSMN, src_attn = cross)."""

    def __init__(
        self,
        config: ParaformerConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
        with_attention: bool = True,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.with_attention = with_attention
        self.norm1 = LayerNorm(hidden, dtype=dtype, device=device)
        self.feed_forward = DecoderFFN(
            hidden, config.intermediate_size, dtype, device, quantization
        )
        if with_attention:
            self.norm2 = LayerNorm(hidden, dtype=dtype, device=device)
            self.norm3 = LayerNorm(hidden, dtype=dtype, device=device)
            self.self_attn = FSMNDecoderSelfAttention(
                hidden, config.decoder_fsmn_kernel_size, dtype, device
            )
            self.src_attn = DecoderCrossAttention(config, dtype, device, quantization)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor | None = None,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = x
        x = self.feed_forward(self.norm1(x))
        if not self.with_attention:
            return x
        x = residual + self.self_attn(self.norm2(x))
        residual = x
        x = self.src_attn(self.norm3(x), memory, cu_seqlens_q, cu_seqlens_k)
        return residual + x


class ParaformerDecoder(nn.Module):
    """FunASR ``ParaformerSANMDecoder`` (non-autoregressive)."""

    def __init__(
        self,
        config: ParaformerConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.decoders = nn.ModuleList(
            [
                DecoderLayer(config, dtype, device, quantization, with_attention=True)
                for _ in range(config.num_decoder_layers)
            ]
        )
        self.decoders3 = nn.ModuleList(
            [
                DecoderLayer(config, dtype, device, quantization, with_attention=False)
                for _ in range(config.num_decoder_ffn_layers)
            ]
        )
        self.after_norm = LayerNorm(hidden, dtype=dtype, device=device)
        self.output_layer = LinearBase(
            hidden, config.vocab_size, bias=True, dtype=dtype, device=device, quantization=quantization
        )

    def forward(self, acoustic_embeds: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """``acoustic_embeds``: ``(N, hidden)``; ``memory``: encoder output ``(T, hidden)``.

        Returns logits ``(N, vocab_size)``.
        """
        x = acoustic_embeds
        cu_seqlens_q = torch.tensor([0, x.shape[0]], dtype=torch.int32, device=x.device)
        cu_seqlens_k = torch.tensor([0, memory.shape[0]], dtype=torch.int32, device=x.device)
        for layer in self.decoders:
            x = layer(x, memory, cu_seqlens_q, cu_seqlens_k)
        for layer in self.decoders3:
            x = layer(x)
        return self.output_layer(self.after_norm(x))


class ParaformerModel(BaseModel):
    """Paraformer-large ASR: frontend features -> encoder -> CIF -> NAR decoder tokens."""

    def __init__(
        self,
        config: ParaformerConfig,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.config = config
        self.dtype = dtype
        self.device = device
        self.quantization = normalize_quantization(quantization)
        self.encoder = SANMEncoder(
            config, config.input_size, dtype, device, self.quantization
        )
        self.predictor = CifPredictor(config, dtype, device)
        self.decoder = ParaformerDecoder(config, dtype, device, self.quantization)

    # ------------------------------------------------------------------ weights
    @torch.no_grad()
    def quantize_weights(self) -> int:
        """Convert every ``LinearBase`` weight to int8 (``w8a8``); call after loading."""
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
        """Strict load using the FunASR checkpoint names (``frontend.cmvn`` is skipped)."""
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name == "frontend.cmvn":
                continue
            if name not in params:
                raise KeyError(f"unexpected paraformer weight: {name}")
            default_weight_loader(params[name], tensor)
            loaded.add(name)
        missing = set(params) - loaded
        if missing:
            raise RuntimeError(
                f"missing {len(missing)} paraformer weights, e.g. {sorted(missing)[:8]}"
            )
        return loaded

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(
        self,
        feats: torch.Tensor,
        *,
        return_logits: bool = False,
    ) -> dict:
        """Transcribe one utterance from frontend features ``(T_lfr, input_size)``.

        Returns ``{"tokens", "token_num", "logits", "acoustic_embeds", "peak_fires"}``;
        ``logits`` is ``None`` unless ``return_logits`` is set.
        """
        x = feats.to(device=self.device, dtype=self.dtype)
        if x.dim() != 2:
            raise ValueError(f"expected (T, input_size) features, got {tuple(x.shape)}")
        encoder_out = self.encoder(x)
        acoustic_embeds, token_num, fires, alphas = self.predictor(encoder_out)
        if token_num < 1:
            return {
                "tokens": [],
                "token_num": 0,
                "logits": None,
                "acoustic_embeds": acoustic_embeds,
                "peak_fires": fires,
                "alphas": alphas,
            }
        logits = self.decoder(acoustic_embeds, encoder_out)
        ids = logits.argmax(dim=-1).tolist()
        blocked = {self.config.blank_id, self.config.sos_id, self.config.eos_id}
        tokens = [int(t) for t in ids if int(t) not in blocked]
        return {
            "tokens": tokens,
            "token_num": token_num,
            "logits": logits if return_logits else None,
            "acoustic_embeds": acoustic_embeds,
            "peak_fires": fires,
            "alphas": alphas,
        }
