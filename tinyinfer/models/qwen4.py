"""Qwen4-35B-A3B (``qwen4_exp``) text model.

Architecture (``config.json`` ``text_config``):

- 40 decoder layers: 30 GatedDeltaNet (linear attention) + 10 full attention
  (3:1 pattern). GatedDeltaNet uses depthwise causal conv + gated delta rule
  with GVA (16 k-heads / 32 v-heads) and a sigmoid-gated output RMSNorm.
- mHC (multi-stream hyper-connections): 4 residual streams of width
  ``hidden_size``; every sublayer is wrapped by a low-rank input mix
  (``hc_mix``) and a gated residual write-back (``hc_combine``). The final
  ``hyper_connection_mixer`` collapses the streams back to ``hidden_size``.
- MoE: 256 routed experts (int4 weights, per-channel symmetric scale) with
  top-8 routing + one W8A8 shared expert with a sigmoid output gate.
- PLE (per-layer embedding): hashed n-gram embedding (16 heads, 3-gram) with
  a gated value + dilated depthwise short conv, injected into the 4 streams
  at layer 2 (one-indexed). The 23.0 GB int8 table is gathered from host
  memory-mapped shard files.
- QSA indexer: block top-k sparse selection on full-attention layers. For
  sequences up to ``max_dense_tokens`` (2051) every visible token is selected
  and dense causal attention is exact; the sparse path is not implemented and
  longer sequences are rejected.

Weight loading supports two formats:

- ``load_float_state_dict``: an unquantized HF ``Qwen4ExpForCausalLM`` state
  dict (used by the tiny fp32 parity tests against transformers).
- ``load_qwen4_checkpoint``: a quantized W4A8 checkpoint (``model.language_model.*``
  + ``lm_head.*``, safetensors shards, e.g. the msModelSlim W4A8 export).
  Routed experts are per-expert int4 weights packed two nibbles per byte along
  the output dimension (int8 ``(N // 2, K)``, low nibble = even channel, signed
  two's complement) with fp32 per-channel scales; they are repacked on load
  into tinyops' AWQ int4 layout (``q' = q + 8``, ``zp = 8``, per-channel
  ``scale``) so the expert GEMMs run through ``tinyops.grouped_gemm_w4a8``. Full-attention q/k/v projections are int8
  W8A8 (``q * scale``); ``o_proj``, shared expert, GDN, mHC, router, norms,
  token embedding and ``lm_head`` stay bf16. The PLE n-gram table is int8 with
  group-32 scales and is memory-mapped from host.

The model can be split across devices layer-wise (pipeline split); hidden
states are transferred at device boundaries.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
from dataclasses import dataclass, field, replace

import numpy as np
import tinyops
import torch
from torch import nn

from ..layers.rotary import RotaryEmbedding
from .qwen4_dflash2 import (
    DFlash2Config,
    DFlash2Model,
    load_dflash2_checkpoint,
)

__all__ = [
    "DFlash2Config",
    "DFlash2Model",
    "NgramHostTable",
    "Qwen4Config",
    "Qwen4ForCausalLM",
    "Qwen4State",
    "build_layer_multipliers",
    "build_ngram_head_vocab",
    "load_dflash2_checkpoint",
    "load_qwen4_checkpoint",
    "repack_expert_int4_to_awq",
]


# Per-device auxiliary stream and events used to overlap the shared expert and
# the MoE cache "down" plane fill with the main-stream router/routed-expert
# work. Created lazily before any CUDA graph capture and reused across layers
# and captured graphs (layers are strictly serialized by join events).
_AUX_RESOURCES: dict[int, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event,
                                torch.cuda.Event, torch.cuda.Event]] = {}


def _aux_resources(device: torch.device):
    key = device.index if device.index is not None else torch.cuda.current_device()
    resources = _AUX_RESOURCES.get(key)
    if resources is None:
        stream = torch.cuda.Stream(device=device)
        fork_ev = torch.cuda.Event()
        join_ev = torch.cuda.Event()
        up_ev = torch.cuda.Event()
        down_ev = torch.cuda.Event()
        resources = (stream, fork_ev, join_ev, up_ev, down_ev)
        _AUX_RESOURCES[key] = resources
    return resources


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Qwen4Config:
    """Qwen4 text model configuration (parsed from ``config.json``)."""

    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    hidden_act: str = "silu"
    output_gate_type: str = "sigmoid"
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    layer_types: list[str] = field(default_factory=list)
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    # GatedDeltaNet
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    # MoE
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    num_experts: int = 256
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = True
    # mHC
    hc_count: int = 4
    hc_lowrank: int = 256
    # PLE
    ple_layer_ids: list[int] = field(default_factory=list)
    ple_embed_dim: int | None = None
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    seed: int = 1234
    eos_token_id: int = 248044
    # QSA indexer (dense attention limit only; sparse path not implemented)
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    # MTP (multi-token prediction) draft head
    mtp_num_hidden_layers: int = 0
    mtp_layer_types: list[str] = field(default_factory=list)
    mtp_rope_theta: float = 10000000.0

    def __post_init__(self) -> None:
        if self.ple_embed_dim is None:
            self.ple_embed_dim = self.hidden_size
        if not self.layer_types:
            self.layer_types = [
                "linear_attention" if (i + 1) % 4 else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        self.layer_types = [
            "full_attention" if t in ("full_attention", "qwen_sparse_attention") else "linear_attention"
            for t in self.layer_types
        ]
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types length does not match num_hidden_layers")
        self.ple_layer_ids = sorted({int(i) for i in self.ple_layer_ids})

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def hc_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def gdn_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def gdn_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def gdn_conv_dim(self) -> int:
        return 2 * self.gdn_key_dim + self.gdn_value_dim

    @property
    def ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_head_dim(self) -> int:
        return self.ple_embed_dim // self.ngram_heads

    @property
    def ple_layer_map(self) -> dict[int, int]:
        """Zero-based decoder layer id -> PLE layer index."""
        return {layer_id - 1: idx for idx, layer_id in enumerate(self.ple_layer_ids)}

    @property
    def max_dense_tokens(self) -> int:
        """Longest sequence for which dense attention equals QSA selection."""
        block_topk = self.indexer_budget // self.indexer_compress_ratio
        return block_topk * self.indexer_compress_ratio + self.indexer_compress_ratio - 1

    @classmethod
    def from_pretrained(cls, model_path: str) -> Qwen4Config:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, raw: dict) -> Qwen4Config:
        text = raw.get("text_config", raw)
        rope = text.get("rope_parameters") or {}
        eos = text.get("eos_token_id")
        if isinstance(eos, (list, tuple)):
            eos = eos[0] if eos else 0
        num_layers = int(text.get("num_hidden_layers", 40))
        layer_types = text.get("layer_types")
        if layer_types is None:
            interval = int(text.get("full_attention_interval", 4))
            layer_types = [
                "linear_attention" if (i + 1) % interval else "full_attention"
                for i in range(num_layers)
            ]
        num_heads = int(text["num_attention_heads"])
        mtp = text.get("mtp") or {}
        mtp_layers = int(mtp.get("num_hidden_layers", 0))
        mtp_types = mtp.get("layer_types")
        if mtp_layers and not mtp_types:
            mtp_types = ["full_attention"] * mtp_layers
        mtp_rope = mtp.get("rope_parameters") or {}
        return cls(
            vocab_size=int(text["vocab_size"]),
            hidden_size=int(text["hidden_size"]),
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=int(text["num_key_value_heads"]),
            head_dim=int(text.get("head_dim") or int(text["hidden_size"]) // num_heads),
            hidden_act=text.get("hidden_act", "silu"),
            output_gate_type=text.get("output_gate_type") or text.get("hidden_act", "silu"),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
            max_position_embeddings=int(text.get("max_position_embeddings", 32768)),
            tie_word_embeddings=bool(
                raw.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
            ),
            layer_types=list(layer_types),
            rope_theta=float(rope.get("rope_theta", text.get("rope_theta", 10000000.0))),
            partial_rotary_factor=float(
                rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0))
            ),
            linear_conv_kernel_dim=int(text.get("linear_conv_kernel_dim", 4)),
            linear_key_head_dim=int(text.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(text.get("linear_value_head_dim", 128)),
            linear_num_key_heads=int(text.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(text.get("linear_num_value_heads", 32)),
            moe_intermediate_size=int(text.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(text.get("shared_expert_intermediate_size", 512)),
            num_experts=int(text.get("num_experts", 256)),
            num_experts_per_tok=int(text.get("num_experts_per_tok", 8)),
            norm_topk_prob=bool(text.get("norm_topk_prob", True)),
            hc_count=int(text.get("hc_count", 4)),
            hc_lowrank=int(text.get("hc_lowrank", 256)),
            ple_layer_ids=[int(i) for i in (text.get("ple_layer_ids") or [])],
            ple_embed_dim=int(text.get("ple_embed_dim") or text["hidden_size"]),
            ple_conv_kernel_size=int(text.get("ple_conv_kernel_size", 4)),
            ngram_size=int(text.get("ngram_size", 3)),
            heads_per_ngram=int(text.get("heads_per_ngram", 8)),
            ngram_vocab_size_base=int(text.get("ngram_vocab_size_base", 10_000_000)),
            make_ngram_vocab_size_divisible_by=int(
                text.get("make_ngram_vocab_size_divisible_by", 512)
            ),
            split_ngram_parts=int(text.get("split_ngram_parts", 128)),
            seed=int(text.get("seed", 1234)),
            eos_token_id=int(eos) if eos is not None else 0,
            indexer_budget=int(text.get("indexer_budget", 2048)),
            indexer_compress_ratio=int(text.get("indexer_compress_ratio", 4)),
            mtp_num_hidden_layers=mtp_layers,
            mtp_layer_types=[str(t) for t in (mtp_types or [])],
            mtp_rope_theta=float(
                mtp_rope.get("rope_theta", mtp.get("rope_theta", rope.get("rope_theta", text.get("rope_theta", 10000000.0))))
            ),
        )


# ---------------------------------------------------------------------------
# PLE hash parameters
# ---------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007
# Eight AWQ zero-point nibbles of 8 packed into one int32 (0x88888888 as signed int32).
_AWQ_ZEROPOINT_PACKED = -0x77777778


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> list[int]:
    """Per-position odd multipliers of the PLE n-gram hash (int64 wrap)."""
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return multipliers


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def build_ngram_head_vocab(
    ngram_vocab_size_base: int, ngram_heads: int, ple_layer_index: int
) -> tuple[list[int], list[int], int]:
    """Return ``(head_vocab_sizes, head_offsets, total_vocab)`` for one PLE layer."""
    sizes: list[int] = []
    offsets: list[int] = []
    total = 0
    for head_idx in range(ngram_heads):
        global_head_idx = ple_layer_index * ngram_heads + head_idx
        size = _find_nth_prime_after(ngram_vocab_size_base - 1, global_head_idx + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    return sizes, offsets, total


class NgramHostTable:
    """Lazy row gather over int8 PLE n-gram embedding shards.

    Each shard stores a contiguous int8 ``(rows, head_dim)`` table and a
    contiguous fp32 scale array that is either ``(rows,)`` (per-row) or
    ``(rows, groups)`` (per-group, ``head_dim / groups`` values per group);
    both are memory-mapped so the ~23 GiB table never has to be loaded into
    RAM or GPU memory.
    """

    def __init__(self, shards: list[dict], rows_per_shard: int, head_dim: int) -> None:
        if not shards:
            raise ValueError("no PLE shard descriptors provided")
        self.rows_per_shard = int(rows_per_shard)
        self.head_dim = int(head_dim)
        self.num_shards = len(shards)
        self._weights = []
        self._scales = []
        self._groups = []
        for shard in shards:
            rows = int(shard["rows"])
            groups = int(shard.get("scale_groups", 1))
            if groups < 1 or self.head_dim % groups != 0:
                raise ValueError(f"PLE shard scale groups {groups} do not divide head_dim {self.head_dim}")
            self._groups.append(groups)
            self._weights.append(
                np.memmap(
                    shard["path"],
                    dtype=np.int8,
                    mode="r",
                    offset=int(shard["weight_offset"]),
                    shape=(rows, self.head_dim),
                )
            )
            self._scales.append(
                np.memmap(
                    shard["path"],
                    dtype=np.float32,
                    mode="r",
                    offset=int(shard["scale_offset"]),
                    shape=(rows, groups) if groups > 1 else (rows,),
                )
            )

    def gather(self, ids: np.ndarray) -> np.ndarray:
        """Gather ``(T, heads)`` global ids -> float32 ``(T, heads * head_dim)``."""
        ids = np.asarray(ids, dtype=np.int64)
        tokens, heads = ids.shape
        flat = ids.reshape(-1)
        shard_idx = flat // self.rows_per_shard
        row_idx = flat % self.rows_per_shard
        if flat.size and int(shard_idx.max()) >= self.num_shards:
            raise IndexError(
                f"PLE n-gram id {int(flat.max())} exceeds the {self.num_shards} shard table"
            )
        if flat.size == 0:
            return np.empty((tokens, heads * self.head_dim), dtype=np.float32)
        groups = self._groups[0]
        uniform_groups = all(g == groups for g in self._groups)
        if uniform_groups:
            # Group ids by shard so each mmap shard is touched in contiguous slices,
            # gather raw int8 rows + scales first, then dequantize once vectorized.
            order = np.argsort(shard_idx, kind="stable")
            s_shard = shard_idx[order]
            s_row = row_idx[order]
            n = flat.size
            raw_w = np.empty((n, self.head_dim), dtype=np.int8)
            raw_s = np.empty((n, groups), dtype=np.float32)
            i = 0
            while i < n:
                sh = int(s_shard[i])
                j = i + 1
                while j < n and s_shard[j] == sh:
                    j += 1
                rows = s_row[i:j]
                raw_w[i:j] = self._weights[sh][rows]
                sc = np.asarray(self._scales[sh][rows])
                raw_s[i:j] = sc.reshape(-1, 1) if groups == 1 else sc
                i = j
            w_sorted = np.empty_like(raw_w)
            s_sorted = np.empty_like(raw_s)
            w_sorted[order] = raw_w
            s_sorted[order] = raw_s
            if groups > 1:
                out = w_sorted.astype(np.float32).reshape(n, groups, self.head_dim // groups)
                out *= s_sorted[:, :, None]
                return out.reshape(tokens, heads * self.head_dim)
            out = w_sorted.astype(np.float32) * s_sorted
            return out.reshape(tokens, heads * self.head_dim)
        out = np.empty((flat.size, self.head_dim), dtype=np.float32)
        for shard in np.unique(shard_idx):
            mask = shard_idx == shard
            rows = row_idx[mask]
            weights = np.asarray(self._weights[int(shard)][rows], dtype=np.float32)
            scales = np.asarray(self._scales[int(shard)][rows])
            groups = self._groups[int(shard)]
            if groups > 1:
                n = weights.shape[0]
                weights = weights.reshape(n, groups, self.head_dim // groups) * scales[:, :, None]
                weights = weights.reshape(n, self.head_dim)
            else:
                weights = weights * scales[:, None]
            out[mask] = weights
        return out.reshape(tokens, heads * self.head_dim)


# ---------------------------------------------------------------------------
# Quantized weight conversion
# ---------------------------------------------------------------------------


def repack_expert_int4_to_awq(
    packed: torch.Tensor, scales: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack per-expert int4 weights into tinyops AWQ int4 format.

    ``packed`` is int8 ``(E, N // 2, K)``: byte ``[e, r, k]`` packs the signed
    two's-complement int4 values of output channels ``2 * r`` (low nibble) and
    ``2 * r + 1`` (high nibble). ``scales`` is fp32 ``(E, N)`` per-channel
    scales. Returns ``(qweight, awq_scales)``: int32 ``(E, K, N // 8)`` with
    ``q' = q + 8`` (zero point 8) and fp32 ``(E, N)`` holding the per-channel
    scales unchanged (AWQ symmetric dequant is ``(q' - 8) * scale``).
    """
    if packed.dim() != 3 or packed.dtype != torch.int8:
        raise ValueError(
            f"expected int8 (E, N // 2, K) expert weights, got {tuple(packed.shape)} {packed.dtype}"
        )
    num_experts, half_n, k = packed.shape
    n = half_n * 2
    if n % 8 != 0:
        raise ValueError(f"expert output dim {n} must be divisible by 8")
    if tuple(scales.shape) != (num_experts, n):
        raise ValueError(f"expert scales shape {tuple(scales.shape)} != {(num_experts, n)}")
    raw = packed.to(device=device).view(torch.uint8)
    # Signed int4 q in [-8, 7] shifted to AWQ's [0, 15]: q + 8 == nibble ^ 8.
    lo = ((raw & 0x0F) ^ 8).to(torch.int8)
    hi = (((raw >> 4) & 0x0F) ^ 8).to(torch.int8)
    values = torch.stack([lo, hi], dim=2).reshape(num_experts, n, k).transpose(1, 2).contiguous()
    qweight = tinyops.pack_int4(values)
    awq_scales = scales.to(device=device, dtype=torch.float32)
    return qweight, awq_scales


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class Qwen4Linear(nn.Module):
    """Linear layer holding either floating-point or pre-quantized W8A8 weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        if quantized:
            self.weight = None
            self.register_buffer(
                "weight_q",
                torch.empty(out_features, in_features, dtype=torch.int8, device=device),
                persistent=False,
            )
            self.register_buffer(
                "weight_scale",
                torch.empty(out_features, dtype=torch.float32, device=device),
                persistent=False,
            )
        else:
            self.weight = nn.Parameter(
                torch.empty(out_features, in_features, dtype=dtype, device=device),
                requires_grad=False,
            )
            self.register_buffer("weight_q", None, persistent=False)
            self.register_buffer("weight_scale", None, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight_q is not None:
            x_q, x_scale = tinyops.quantize_per_token(x.contiguous())
            return tinyops.linear_w8a8(
                x_q, x_scale, self.weight_q, self.weight_scale, None, out_dtype=x.dtype
            )
        return tinyops.linear(x.contiguous(), self.weight)

    def forward_quant(self, x_q: torch.Tensor, x_scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        return tinyops.linear_w8a8(
            x_q, x_scale, self.weight_q, self.weight_scale, None, out_dtype=out_dtype
        )

    def load_weight(self, weight: torch.Tensor) -> None:
        if weight.dtype == torch.int8:
            if self.weight_q is None:
                raise RuntimeError("cannot load an int8 weight into a floating-point Qwen4Linear")
            if tuple(weight.shape) != tuple(self.weight_q.shape):
                raise ValueError(f"weight shape mismatch: {tuple(weight.shape)} vs {tuple(self.weight_q.shape)}")
            self.weight_q.copy_(weight.to(device=self.weight_q.device, dtype=torch.int8))
            return
        if self.weight_q is not None:
            # Quantize a floating-point checkpoint tensor to symmetric per-channel int8.
            w = weight.to(torch.float32)
            max_abs = w.abs().amax(dim=1)
            scale = max_abs / 127.0
            inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
            q = torch.round(w * inv[:, None]).clamp(-127, 127).to(torch.int8)
            self.weight_q.copy_(q.to(self.weight_q.device))
            self.weight_scale.copy_(scale.to(torch.float32).to(self.weight_scale.device))
            return
        if self.weight is None:
            raise RuntimeError("cannot load a floating-point weight into a quantized Qwen4Linear")
        if tuple(weight.shape) != tuple(self.weight.shape):
            raise ValueError(f"weight shape mismatch: {tuple(weight.shape)} vs {tuple(self.weight.shape)}")
        self.weight.data.copy_(weight.to(device=self.weight.device, dtype=self.weight.dtype))

    def load_weight_rows(self, weight: torch.Tensor, row_start: int) -> None:
        """Load/quantize a contiguous block of output rows into this linear."""
        rows = int(weight.shape[0])
        if row_start < 0 or row_start + rows > self.out_features:
            raise ValueError(
                f"row range [{row_start}, {row_start + rows}) exceeds {self.out_features} rows"
            )
        if self.weight_q is not None:
            if weight.dtype == torch.int8:
                self.weight_q[row_start : row_start + rows].copy_(
                    weight.to(device=self.weight_q.device, dtype=torch.int8)
                )
                return
            w = weight.to(torch.float32)
            max_abs = w.abs().amax(dim=1)
            scale = max_abs / 127.0
            inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
            q = torch.round(w * inv[:, None]).clamp(-127, 127).to(torch.int8)
            self.weight_q[row_start : row_start + rows].copy_(q.to(self.weight_q.device))
            self.weight_scale[row_start : row_start + rows].copy_(
                scale.to(torch.float32).to(self.weight_scale.device)
            )
            return
        if self.weight is None:
            raise RuntimeError("cannot load a floating-point weight into a quantized Qwen4Linear")
        self.weight.data[row_start : row_start + rows].copy_(
            weight.to(device=self.weight.device, dtype=self.weight.dtype)
        )

    def load_weight_scatter(self, weight: torch.Tensor, dest_rows: torch.Tensor) -> None:
        """Load/quantize rows of a checkpoint weight into scattered output rows."""
        rows = int(weight.shape[0])
        if rows == 0:
            return
        if dest_rows.numel() != rows:
            raise ValueError(
                f"dest_rows length {dest_rows.numel()} does not match weight rows {rows}"
            )
        if self.weight_q is not None:
            if weight.dtype == torch.int8:
                q = weight.to(device=self.weight_q.device, dtype=torch.int8)
                idx = dest_rows.to(device=self.weight_q.device)
                self.weight_q[idx] = q
                return
            w = weight.to(torch.float32)
            max_abs = w.abs().amax(dim=1)
            scale = max_abs / 127.0
            inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
            q = torch.round(w * inv[:, None]).clamp(-127, 127).to(torch.int8)
            idx = dest_rows.to(device=self.weight_q.device)
            self.weight_q[idx] = q.to(self.weight_q.device)
            self.weight_scale[idx] = scale.to(torch.float32).to(self.weight_scale.device)
            return
        if self.weight is None:
            raise RuntimeError("cannot load a floating-point weight into a quantized Qwen4Linear")
        idx = dest_rows.to(device=self.weight.device)
        self.weight.data[idx] = weight.to(device=self.weight.device, dtype=self.weight.dtype)

    def load_scale(self, scale: torch.Tensor) -> None:
        flat = scale.reshape(-1).float()
        if flat.numel() != self.out_features:
            raise ValueError(f"scale shape mismatch: {tuple(scale.shape)} vs ({self.out_features},)")
        self.weight_scale.copy_(flat.to(self.weight_scale.device))

    def convert_to_w8a8(self) -> None:
        """Replace a bf16 weight with a per-channel symmetric int8 W8A8 weight."""
        if self.weight is None or self.weight_q is not None:
            return
        w = self.weight.data.to(torch.float32)
        max_abs = w.abs().amax(dim=1)
        scale = max_abs / 127.0
        inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
        q = torch.round(w * inv[:, None]).clamp(-127, 127).to(torch.int8)
        self.weight = None
        self.register_buffer("weight_q", q.contiguous(), persistent=False)
        self.register_buffer("weight_scale", scale.to(torch.float32).contiguous(), persistent=False)


class Qwen4GDN(nn.Module):
    """GatedDeltaNet linear-attention layer (causal conv + gated delta rule)."""

    def __init__(
        self,
        config: Qwen4Config,
        dtype: torch.dtype,
        device: torch.device,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = config.gdn_key_dim
        self.value_dim = config.gdn_value_dim
        self.conv_dim = config.gdn_conv_dim
        self.kernel_size = config.linear_conv_kernel_dim
        self.eps = config.rms_norm_eps
        self.output_gate_type = config.output_gate_type or config.hidden_act
        hidden = config.hidden_size
        # Large GDN projections can optionally be stored as W8A8 int8; the tiny
        # gate projections stay in bf16. q/k/v/z are stored in the interleaved
        # per-qk-head layout expected by ``fused_qkvzba_split_reshape_cat`` so a
        # single linear + one split kernel serves all four projections.
        self.layer_id = -1
        self.in_proj_qkvz = Qwen4Linear(
            hidden, self.conv_dim + self.value_dim, dtype, device, quantized
        )
        self.in_proj_ba = Qwen4Linear(hidden, 2 * self.num_v_heads, dtype, device)
        self.out_proj = Qwen4Linear(self.value_dim, hidden, dtype, device, quantized)
        self.conv1d_weight = nn.Parameter(
            torch.empty(self.conv_dim, 1, self.kernel_size, dtype=dtype, device=device), requires_grad=False
        )
        self.dt_bias = nn.Parameter(
            torch.empty(self.num_v_heads, dtype=dtype, device=device), requires_grad=False
        )
        self.A_log = nn.Parameter(
            torch.empty(self.num_v_heads, dtype=torch.float32, device=device), requires_grad=False
        )
        self.norm_weight = nn.Parameter(
            torch.empty(self.head_v_dim, dtype=dtype, device=device), requires_grad=False
        )

    def _qkvz_row_map(self, kind: str) -> torch.Tensor:
        """Checkpoint row -> row in the interleaved qkvz weight (see QkvzbaKernel)."""
        hqk = self.num_k_heads
        hv = self.num_v_heads
        dqk = self.head_k_dim
        dv = self.head_v_dim
        vpg = hv // hqk
        qkvz_dim = 2 * dqk + 2 * vpg * dv
        if kind in ("q", "k"):
            idx = torch.arange(hqk * dqk, dtype=torch.int64)
            head = idx // dqk
            d = idx % dqk
            offset = 0 if kind == "q" else dqk
            return head * qkvz_dim + offset + d
        idx = torch.arange(hv * dv, dtype=torch.int64)
        head = idx // dv
        d = idx % dv
        group = head // vpg
        slot = head % vpg
        z_offset = 2 * dqk + (0 if kind == "v" else vpg * dv)
        return group * qkvz_dim + z_offset + slot * dv + d

    def _ba_row_map(self, is_a: bool) -> torch.Tensor:
        vpg = self.num_v_heads // self.num_k_heads
        idx = torch.arange(self.num_v_heads, dtype=torch.int64)
        group = idx // vpg
        slot = idx % vpg
        return group * (2 * vpg) + (vpg if is_a else 0) + slot

    def load_proj_qkv(self, weight: torch.Tensor) -> None:
        key_dim = self.key_dim
        self.in_proj_qkvz.load_weight_scatter(weight[:key_dim], self._qkvz_row_map("q"))
        self.in_proj_qkvz.load_weight_scatter(
            weight[key_dim : 2 * key_dim], self._qkvz_row_map("k")
        )
        self.in_proj_qkvz.load_weight_scatter(weight[2 * key_dim :], self._qkvz_row_map("v"))

    def load_proj_z(self, weight: torch.Tensor) -> None:
        self.in_proj_qkvz.load_weight_scatter(weight, self._qkvz_row_map("z"))

    def load_proj_b(self, weight: torch.Tensor) -> None:
        self.in_proj_ba.load_weight_scatter(weight, self._ba_row_map(False))

    def load_proj_a(self, weight: torch.Tensor) -> None:
        self.in_proj_ba.load_weight_scatter(weight, self._ba_row_map(True))

    def forward(self, x: torch.Tensor, state: _GDNState, record: object | None = None) -> torch.Tensor:
        num_tokens = x.shape[0]
        qkvz = self.in_proj_qkvz(x)
        ba = self.in_proj_ba(x)
        mixed, z, b, a = tinyops.fused_qkvzba_split_reshape_cat(
            qkvz, ba, self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim
        )
        split = [self.key_dim, self.key_dim, self.value_dim]
        if num_tokens == 1:
            q_out, k_out, v_out = tinyops.causal_conv_decode(
                mixed, state.conv_state, self.conv1d_weight, split, "silu"
            )
            q = q_out.view(1, 1, self.num_k_heads, self.head_k_dim)
            k = k_out.view(1, 1, self.num_k_heads, self.head_k_dim)
            v = v_out.view(1, 1, self.num_v_heads, self.head_v_dim)
        else:
            keep = self.kernel_size - 1
            if keep > 0:
                history = state.conv_state[0].transpose(0, 1)  # (keep, conv_dim)
                conv_in = torch.cat([history, mixed], dim=0).unsqueeze(0)
            else:
                conv_in = mixed.view(1, num_tokens, self.conv_dim)
            q_all, k_all, v_all = tinyops.causal_conv(conv_in, self.conv1d_weight, split, "silu")
            q_out = q_all[:, keep:] if keep > 0 else q_all
            k_out = k_all[:, keep:] if keep > 0 else k_all
            v_out = v_all[:, keep:] if keep > 0 else v_all
            q = q_out.contiguous().view(1, num_tokens, self.num_k_heads, self.head_k_dim)
            k = k_out.contiguous().view(1, num_tokens, self.num_k_heads, self.head_k_dim)
            v = v_out.contiguous().view(1, num_tokens, self.num_v_heads, self.head_v_dim)
            if keep > 0:
                state.conv_state[0].copy_(conv_in[0, -keep:].transpose(0, 1))
        a_view = a.view(1, num_tokens, self.num_v_heads)
        b_view = b.view(1, num_tokens, self.num_v_heads)
        if record is not None:
            record.record_gdn(self.layer_id, mixed, q, k, v, a_view, b_view)
        out, _ = tinyops.attention_gdn(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            a_view,
            b_view,
            self.A_log,
            self.dt_bias,
            use_qk_l2norm=True,
            initial_state=state.recurrent,
        )
        out = out.reshape(num_tokens * self.num_v_heads, self.head_v_dim)
        z_flat = z.reshape(num_tokens * self.num_v_heads, self.head_v_dim)
        if self.output_gate_type == "sigmoid":
            normed = tinyops.rmsnorm(out.contiguous(), self.norm_weight, self.eps)
            gated = tinyops.sigmoid_gate_mul(normed, z_flat.contiguous())
        else:
            gated = tinyops.rmsnorm_silu_mul(
                out.contiguous(), z_flat.contiguous(), self.norm_weight, self.eps
            )
        return self.out_proj(gated.reshape(num_tokens, self.value_dim))


class Qwen4Attention(nn.Module):
    """Full-attention layer: GQA + output gate + q/k GemmaRMSNorm + partial RoPE."""

    def __init__(
        self,
        config: Qwen4Config,
        dtype: torch.dtype,
        device: torch.device,
        quantized: bool = False,
        dense_quantized: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.eps = config.rms_norm_eps
        hidden = config.hidden_size
        self.q_proj = Qwen4Linear(hidden, self.num_heads * self.head_dim * 2, dtype, device, quantized)
        self.k_proj = Qwen4Linear(hidden, self.num_kv_heads * self.head_dim, dtype, device, quantized)
        self.v_proj = Qwen4Linear(hidden, self.num_kv_heads * self.head_dim, dtype, device, quantized)
        # q/k/v are int8 W8A8 in the checkpoint; o_proj can be converted on load.
        self.o_proj = Qwen4Linear(
            self.num_heads * self.head_dim, hidden, dtype, device, dense_quantized
        )
        self.q_norm_weight = nn.Parameter(
            torch.empty(self.head_dim, dtype=dtype, device=device), requires_grad=False
        )
        self.k_norm_weight = nn.Parameter(
            torch.empty(self.head_dim, dtype=dtype, device=device), requires_grad=False
        )

    def forward(
        self,
        x: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        state: _FullAttnState,
        seq_len: int | None,
        multi_seq_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = x.shape[0]
        if (
            self.q_proj.weight_q is not None
            and self.k_proj.weight_q is not None
            and self.v_proj.weight_q is not None
        ):
            # q/k/v share the same input: quantize once instead of three times.
            x_q, x_scale = tinyops.quantize_per_token(x.contiguous())
            q_gate = self.q_proj.forward_quant(x_q, x_scale, x.dtype)
            k_in = self.k_proj.forward_quant(x_q, x_scale, x.dtype)
            v = self.v_proj.forward_quant(x_q, x_scale, x.dtype).view(
                num_tokens, self.num_kv_heads, self.head_dim
            )
        else:
            q_gate = self.q_proj(x)
            k_in = self.k_proj(x)
            v = self.v_proj(x).view(num_tokens, self.num_kv_heads, self.head_dim)
        # Fused per-head GemmaRMSNorm + partial NeoX RoPE + gate split.
        q, k, gate = tinyops.fused_qk_gemma_rmsnorm_rope_gate(
            q_gate,
            k_in,
            self.q_norm_weight,
            self.k_norm_weight,
            cos_sin_cache,
            positions,
            self.eps,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.config.rotary_dim,
            has_gate=True,
        )
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        k = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        state.write(k, v, positions, seq_len)
        if num_tokens == 1:
            attn = tinyops.attention_decode(
                q.view(1, self.num_heads, self.head_dim),
                state.k_cache,
                state.v_cache,
                state.block_table,
                state.seq_lens,
                sm_scale=self.scale,
            ).view(num_tokens, self.num_heads * self.head_dim)
        elif multi_seq_lens is not None:
            # Incremental multi-token forward (speculative verification): every
            # query token attends to the full cache prefix plus the batch tokens
            # up to and including itself. The single-sequence block table is the
            # identity, so one batched decode call reuses its rows.
            table = state.ensure_batch_table(num_tokens)
            attn = tinyops.attention_decode(
                q,
                state.k_cache,
                state.v_cache,
                table,
                multi_seq_lens,
                sm_scale=self.scale,
            ).view(num_tokens, self.num_heads * self.head_dim)
        else:
            cu_seqlens = torch.tensor([0, num_tokens], dtype=torch.int32, device=q.device)
            attn = tinyops.attention_prefill(
                q, k, v, is_causal=True, sm_scale=self.scale, cu_seqlens_q=cu_seqlens
            ).reshape(num_tokens, self.num_heads * self.head_dim)
        gate_flat = gate.reshape(num_tokens, self.num_heads * self.head_dim)
        attn = tinyops.sigmoid_gate_mul(attn, gate_flat)
        return self.o_proj(attn)


class Qwen4Experts(nn.Module):
    """Routed MoE experts: float weights or repacked AWQ int4 W4A8 weights."""

    def __init__(
        self,
        config: Qwen4Config,
        dtype: torch.dtype,
        device: torch.device,
        awq: bool = False,
        gpu_slots: int | None = None,
        expert_cache: bool = False,
        hot_experts: list[int] | None = None,
        expert_spill: bool = False,
    ) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.intermediate = config.moe_intermediate_size
        self.hidden = config.hidden_size
        self.awq = awq
        self.top_k = config.num_experts_per_tok
        # Two host-offload modes for W4A8 experts:
        #   hybrid (expert_cache=False): ``gpu_slots`` hot experts stay on the
        #     GPU, the rest are evaluated on the CPU. One extra dummy slot (zero
        #     scales) absorbs cold assignments so tensor shapes stay static.
        #   cache (expert_cache=True): all experts live in pinned host memory;
        #     ``gpu_slots`` form a GPU LRU slot pool whose misses are streamed in
        #     by tinyops.moe_cache_fill inside the CUDA graph.
        self.hybrid = bool(
            awq
            and not expert_cache
            and gpu_slots is not None
            and 0 <= gpu_slots < self.num_experts
        )
        self.cache = bool(
            awq and expert_cache and gpu_slots is not None and 0 <= gpu_slots < self.num_experts
        )
        if self.cache:
            assert gpu_slots is not None
            if int(gpu_slots) < self.top_k:
                raise ValueError(
                    f"expert_cache requires gpu_experts >= top_k ({self.top_k}), got {gpu_slots}"
                )
            self.gpu_slots = int(gpu_slots)
            self.num_slots = self.gpu_slots
        elif self.hybrid:
            assert gpu_slots is not None
            self.gpu_slots = int(gpu_slots)
            self.num_slots = self.gpu_slots + 1
        else:
            self.gpu_slots = self.num_experts
            self.num_slots = self.num_experts
        self._decode_sorted_ids: dict[tuple[int, int], torch.Tensor] = {}
        self._assign_sorted_ids_cache: dict[tuple[int, int], torch.Tensor] = {}
        self.spill_enabled = False
        self.spill_requested = bool(expert_spill)
        self.spill_token: int | None = None
        if awq:
            # AWQ int4: qweight (S, K, N // 8), scales (S, 1, N), qzeros (S, 1, N // 8)
            self.gate_up_proj = None
            self.down_proj = None
            self.register_buffer(
                "gate_up_qweight",
                torch.empty(
                    self.num_slots,
                    self.hidden,
                    2 * self.intermediate // 8,
                    dtype=torch.int32,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "gate_up_scales",
                torch.empty(self.num_slots, 1, 2 * self.intermediate, dtype=torch.float32, device=device),
                persistent=False,
            )
            self.register_buffer(
                "gate_up_qzeros",
                torch.full(
                    (self.num_slots, 1, 2 * self.intermediate // 8),
                    _AWQ_ZEROPOINT_PACKED,
                    dtype=torch.int32,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "down_qweight",
                torch.empty(
                    self.num_slots,
                    self.intermediate,
                    self.hidden // 8,
                    dtype=torch.int32,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "down_scales",
                torch.empty(self.num_slots, 1, self.hidden, dtype=torch.float32, device=device),
                persistent=False,
            )
            self.register_buffer(
                "down_qzeros",
                torch.full(
                    (self.num_slots, 1, self.hidden // 8),
                    _AWQ_ZEROPOINT_PACKED,
                    dtype=torch.int32,
                    device=device,
                ),
                persistent=False,
            )
            if self.hybrid:
                with torch.no_grad():
                    self.gate_up_scales[self.gpu_slots].zero_()
                    self.down_scales[self.gpu_slots].zero_()
                # Host copies of every expert in transposed AWQ layout
                # (N // 8, K) so the CPU GEMV reads contiguous words over K.
                self.host_gate_up_qweight = torch.empty(
                    self.num_experts,
                    2 * self.intermediate // 8,
                    self.hidden,
                    dtype=torch.int32,
                )
                self.host_gate_up_scales = torch.empty(
                    self.num_experts, 2 * self.intermediate, dtype=torch.float32
                )
                self.host_down_qweight = torch.empty(
                    self.num_experts, self.hidden // 8, self.intermediate, dtype=torch.int32
                )
                self.host_down_scales = torch.empty(
                    self.num_experts, self.hidden, dtype=torch.float32
                )
                slot_cpu = torch.full((self.num_experts,), -1, dtype=torch.int32)
                slot_cpu[: self.gpu_slots] = torch.arange(self.gpu_slots, dtype=torch.int32)
                self.slot_of_id_cpu = slot_cpu
                slot_gpu = torch.full(
                    (self.num_experts,), self.gpu_slots, dtype=torch.int32, device=device
                )
                slot_gpu[: self.gpu_slots] = torch.arange(
                    self.gpu_slots, dtype=torch.int32, device=device
                )
                self.register_buffer("slot_of_id", slot_gpu, persistent=False)
                self.hot_ids: list[int] = list(range(self.gpu_slots))
                self.hit_counts = torch.zeros(self.num_experts, dtype=torch.int64)
            elif self.cache:
                # Pinned host copies in GPU AWQ layout: per-expert
                # (K, N // 8) int32 + (N,) float32 scales.
                self.host_gate_up_qweight = torch.empty(
                    self.num_experts,
                    self.hidden,
                    2 * self.intermediate // 8,
                    dtype=torch.int32,
                    pin_memory=True,
                )
                self.host_gate_up_scales = torch.empty(
                    self.num_experts, 2 * self.intermediate, dtype=torch.float32, pin_memory=True
                )
                self.host_down_qweight = torch.empty(
                    self.num_experts,
                    self.intermediate,
                    self.hidden // 8,
                    dtype=torch.int32,
                    pin_memory=True,
                )
                self.host_down_scales = torch.empty(
                    self.num_experts, self.hidden, dtype=torch.float32, pin_memory=True
                )
                if hot_experts is None:
                    hot_ids = list(range(self.gpu_slots))
                else:
                    hot_ids = [int(e) for e in hot_experts[: self.gpu_slots]]
                    if (
                        len(hot_ids) != self.gpu_slots
                        or len(set(hot_ids)) != len(hot_ids)
                        or any(e < 0 or e >= self.num_experts for e in hot_ids)
                    ):
                        raise ValueError("hot_experts must list distinct valid expert ids")
                hot_slot = torch.tensor(hot_ids, dtype=torch.int32, device=device)
                expert_slot = torch.full((self.num_experts,), -1, dtype=torch.int32, device=device)
                expert_slot[hot_slot.long()] = torch.arange(
                    self.gpu_slots, dtype=torch.int32, device=device
                )
                self.hot_slot_of = {expert: slot for slot, expert in enumerate(hot_ids)}
                self.register_buffer("cache_expert_slot", expert_slot, persistent=False)
                self.register_buffer(
                    "cache_slot_expert",
                    hot_slot,
                    persistent=False,
                )
                self.register_buffer(
                    "cache_slot_stamp",
                    torch.zeros(self.gpu_slots, dtype=torch.int32, device=device),
                    persistent=False,
                )
                self.register_buffer(
                    "cache_ctl",
                    torch.tensor([0, self.gpu_slots, 0, 0], dtype=torch.int32, device=device),
                    persistent=False,
                )
                self.register_buffer(
                    "cache_job_expert",
                    torch.zeros(self.gpu_slots, dtype=torch.int32, device=device),
                    persistent=False,
                )
                self.register_buffer(
                    "cache_job_slot",
                    torch.zeros(self.gpu_slots, dtype=torch.int32, device=device),
                    persistent=False,
                )
                self.register_buffer(
                    "cache_stats", torch.zeros(2, dtype=torch.int64, device=device), persistent=False
                )
                self.slot_of_id_cpu = None
                self.register_buffer("slot_of_id", None, persistent=False)
                self.hot_ids = []
                self.hit_counts = None
                self._init_spill(dtype, device)
            else:
                self.host_gate_up_qweight = None
                self.host_gate_up_scales = None
                self.host_down_qweight = None
                self.host_down_scales = None
                self.slot_of_id_cpu = None
                self.register_buffer("slot_of_id", None, persistent=False)
                self.hot_ids = []
                self.hit_counts = None
        else:
            self.gate_up_proj = nn.Parameter(
                torch.empty(self.num_experts, 2 * self.intermediate, self.hidden, dtype=dtype, device=device),
                requires_grad=False,
            )
            self.down_proj = nn.Parameter(
                torch.empty(self.num_experts, self.hidden, self.intermediate, dtype=dtype, device=device),
                requires_grad=False,
            )

    def _init_spill(self, dtype: torch.dtype, device: torch.device) -> None:
        """Register this layer for async CPU evaluation of off-card experts."""
        self.spill_enabled = bool(
            self.spill_requested and self.cache and device.type == "cuda" and dtype == torch.bfloat16
        )
        if not self.spill_enabled:
            return
        max_rows = 8
        self._spill_max_rows = max_rows
        self._spill_mapped = torch.zeros(
            max_rows * self.top_k, dtype=torch.int32, device=device
        )
        self._spill_weights = torch.zeros(
            max_rows * self.top_k, dtype=torch.float32, device=device
        )
        self._spill_ids_host = torch.zeros(
            max_rows * self.top_k, dtype=torch.int32, pin_memory=True
        )
        self._spill_x_host = torch.zeros(
            max_rows * self.hidden, dtype=torch.float32, pin_memory=True
        )
        self._spill_w_host = torch.zeros(
            max_rows * self.top_k, dtype=torch.float32, pin_memory=True
        )
        self._spill_assign_host = torch.zeros(
            max_rows * self.top_k * self.hidden, dtype=torch.float32, pin_memory=True
        )
        self.spill_token = tinyops.spill_moe_register(
            self.host_gate_up_qweight,
            self.host_gate_up_scales,
            self.host_down_qweight,
            self.host_down_scales,
            self._spill_ids_host,
            self._spill_x_host,
            self._spill_w_host,
            self._spill_assign_host,
            self.hidden,
            self.intermediate,
            self.top_k,
            max_rows,
        )

    def _disable_spill(self) -> None:
        self.spill_enabled = False

    def _decode_block_layout(self, device: torch.device, block_m: int) -> torch.Tensor:
        """Static ``sorted_token_ids`` for a single decode token.

        Each top-k slot gets its own ``block_m`` block whose first row maps to
        the token and whose remaining rows are padding sentinels, so
        ``moe_align_block_size`` (a serial scan over all 256 experts) is not
        needed on the decode path.
        """
        key = (device.index if device.type == "cuda" else -1, block_m)
        cached = self._decode_sorted_ids.get(key)
        if cached is not None:
            return cached
        sorted_ids = torch.full(
            (self.top_k * block_m,), self.top_k, dtype=torch.int32, device=device
        )
        sorted_ids[::block_m] = torch.arange(self.top_k, dtype=torch.int32, device=device)
        self._decode_sorted_ids[key] = sorted_ids
        return sorted_ids

    def _assign_sorted_ids(self, device: torch.device, num_assign: int) -> torch.Tensor:
        key = (device.index if device.type == "cuda" else -1, num_assign)
        cached = self._assign_sorted_ids_cache.get(key)
        if cached is None:
            cached = torch.arange(num_assign, dtype=torch.int32, device=device)
            self._assign_sorted_ids_cache[key] = cached
        return cached

    def _awq_gpu_down(
        self,
        x: torch.Tensor,
        expert_ids_in: torch.Tensor,
        block_m: int | None = None,
        down_ready: torch.cuda.Event | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
        """Run the AWQ W4A8 grouped GEMM pipeline and return padded down outputs."""
        num_tokens = x.shape[0]
        top_k = expert_ids_in.shape[1]
        if block_m is None:
            block_m = 16 if num_tokens <= 16 else 64
        if num_tokens == 1 and top_k == self.top_k and block_m == 16:
            # Single-token decode: one assignment row per top-k slot with the
            # specialized block_m == 1 AWQ GEMV kernel (no padding rows).
            block_m = 1
            sorted_ids = self._decode_block_layout(x.device, 1)
            expert_ids = expert_ids_in.reshape(-1)
            num_rows = None
        elif num_tokens == 1 and top_k == self.top_k:
            # Single-token decode: the static block layout maps slot ``k`` to
            # assignment ``k``; duplicated dummy slots are still one block each.
            sorted_ids = self._decode_block_layout(x.device, block_m)
            expert_ids = expert_ids_in.reshape(-1)
            num_rows = None
        elif block_m == 16 and num_tokens <= 8 and top_k == self.top_k:
            # Small speculative-verify batches: one block per assignment with
            # the block_m == 1 GEMV kernel avoids block_size=16 padding rows
            # in permute/activation/reduce kernels and moe_align_block_size.
            block_m = 1
            sorted_ids = self._assign_sorted_ids(x.device, num_tokens * top_k)
            expert_ids = expert_ids_in.reshape(-1).contiguous()
            num_rows = None
        else:
            sorted_ids, expert_ids, num_rows = tinyops.moe_align_block_size(
                expert_ids_in, self.num_slots, block_m
            )
        x_q, x_scale = tinyops.moe_permute_quant(x.contiguous(), sorted_ids, top_k, group_size=0)
        gate_up = tinyops.grouped_gemm_w4a8(
            x_q,
            x_scale,
            self.gate_up_qweight,
            self.gate_up_scales,
            self.gate_up_qzeros,
            expert_ids,
            block_m,
            num_rows=num_rows,
            out_dtype=x.dtype,
        )
        act_q, act_scale = tinyops.silu_and_mul_quant_split(gate_up, self.intermediate)
        if down_ready is not None:
            torch.cuda.current_stream(x.device).wait_event(down_ready)
        down = tinyops.grouped_gemm_w4a8(
            act_q,
            act_scale,
            self.down_qweight,
            self.down_scales,
            self.down_qzeros,
            expert_ids,
            block_m,
            num_rows=num_rows,
            out_dtype=x.dtype,
        )
        return down, sorted_ids, top_k, num_tokens, block_m

    def _forward_awq_gpu(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        expert_ids_in: torch.Tensor,
        block_m: int | None = None,
    ) -> torch.Tensor:
        """Run the AWQ W4A8 grouped GEMM pipeline on the GPU-resident slots."""
        down, sorted_ids, top_k, num_tokens, _ = self._awq_gpu_down(
            x, expert_ids_in, block_m=block_m
        )
        return tinyops.moe_sum_reduce(
            down.contiguous(), topk_weights.contiguous(), sorted_ids, top_k, num_tokens
        )

    def _forward_awq_gpu_assign(self, x: torch.Tensor, expert_ids_in: torch.Tensor) -> torch.Tensor:
        """GPU hot-expert outputs per assignment as (T, top_k, hidden)."""
        down, sorted_ids, top_k, num_tokens, block_m = self._awq_gpu_down(x, expert_ids_in)
        hidden = self.hidden
        if num_tokens == 1 and top_k == self.top_k:
            per = down.view(top_k, block_m, hidden)[:, 0, :].contiguous()
            return per.unsqueeze(0)
        num_assignments = num_tokens * top_k
        valid = (sorted_ids >= 0) & (sorted_ids < num_assignments)
        rows = torch.nonzero(valid, as_tuple=True)[0]
        assign_ids = sorted_ids[valid].long()
        per = torch.empty(
            num_assignments, hidden, dtype=down.dtype, device=down.device
        )
        per.index_copy_(0, assign_ids, down.index_select(0, rows))
        return per.view(num_tokens, top_k, hidden)

    def _hybrid_routed_cpu(
        self,
        ids_cpu: torch.Tensor,
        weights_cpu: torch.Tensor,
        x_cpu: torch.Tensor,
        hot_assign_cpu: torch.Tensor,
    ) -> torch.Tensor:
        """Combine GPU hot assignments and CPU cold assignments on the host.

        ``hot_assign_cpu`` is ``(T, top_k, hidden)`` float32 holding the rounded
        per-assignment GPU outputs. A single fused CPU kernel evaluates cold
        assignments from the host AWQ copies, sums all ``top_k`` weighted terms
        in slot order and returns a tensor in ``x_cpu``'s dtype.
        """
        return tinyops.awq_moe_hybrid_cpu(
            hot_assign_cpu.to(torch.float32).contiguous(),
            x_cpu,
            self.host_gate_up_qweight,
            self.host_gate_up_scales,
            self.host_down_qweight,
            self.host_down_scales,
            ids_cpu,
            weights_cpu,
            self.slot_of_id_cpu,
            self.hit_counts,
        )

    def _cache_map(
        self,
        expert_ids: torch.Tensor,
        *,
        split_aux: torch.cuda.Stream | None = None,
        up_event: torch.cuda.Event | None = None,
        down_event: torch.cuda.Event | None = None,
    ) -> torch.Tensor:
        """Remap expert ids to GPU LRU slots and stream missing experts in.

        When ``split_aux`` is given the gate_up plane is copied on the current
        stream and the down plane on the auxiliary stream after ``up_event``
        (recorded once the gate_up plane is in place), overlapping the down
        copy with the main stream's gate_up GEMM.
        """
        ids = expert_ids.reshape(-1).contiguous()
        mapped = tinyops.moe_cache_remap(
            ids,
            self.cache_expert_slot,
            self.cache_slot_expert,
            self.cache_slot_stamp,
            self.cache_ctl,
            self.cache_job_expert,
            self.cache_job_slot,
            self.cache_stats,
        )
        fill_args = (
            self.host_gate_up_qweight,
            self.host_gate_up_scales,
            self.host_down_qweight,
            self.host_down_scales,
            self.gate_up_qweight,
            self.gate_up_scales,
            self.down_qweight,
            self.down_scales,
            self.cache_job_expert,
            self.cache_job_slot,
            self.cache_ctl,
        )
        if split_aux is not None and up_event is not None and down_event is not None:
            device = ids.device
            tinyops.moe_cache_fill(*fill_args, plane_mask=1)
            up_event.record(torch.cuda.current_stream(device))
            with torch.cuda.device(device), torch.cuda.stream(split_aux):
                split_aux.wait_event(up_event)
                tinyops.moe_cache_fill(*fill_args, plane_mask=2)
                down_event.record(split_aux)
        else:
            tinyops.moe_cache_fill(*fill_args, plane_mask=3)
        return mapped.view_as(expert_ids)

    def _promote_experts(self, experts: list[int], slots: list[int]) -> None:
        """Batch-copy host experts into GPU slots (transposed -> AWQ layout)."""
        device = self.gate_up_qweight.device
        host_index = torch.tensor(experts, dtype=torch.int64)
        device_slots = torch.tensor(slots, dtype=torch.int64, device=device)
        # Transpose on the GPU: host AWQ tables are stored (E, N/8, K) for the
        # CPU kernels while GPU slots expect (E, K, N/8).
        gate_up = self.host_gate_up_qweight[host_index].to(device).transpose(1, 2).contiguous()
        self.gate_up_qweight.index_copy_(0, device_slots, gate_up)
        self.gate_up_scales.index_copy_(
            0, device_slots, self.host_gate_up_scales[host_index].to(device).unsqueeze(1)
        )
        down = self.host_down_qweight[host_index].to(device).transpose(1, 2).contiguous()
        self.down_qweight.index_copy_(0, device_slots, down)
        self.down_scales.index_copy_(
            0, device_slots, self.host_down_scales[host_index].to(device).unsqueeze(1)
        )

    def rebalance(self) -> bool:
        """Promote the most-routed cold experts to GPU slots and demote idle ones."""
        if not self.hybrid:
            return False
        order = torch.argsort(self.hit_counts, descending=True, stable=True)
        selected = [int(i) for i in order[: self.gpu_slots].tolist()]
        selected_set = set(selected)
        # ``hot_ids`` is indexed by slot, so retained experts keep their slot and
        # only demoted slots are refilled with promoted experts.
        old_slot = {expert: slot for slot, expert in enumerate(self.hot_ids)}
        slot_of = [-1] * self.num_experts
        new_ids_by_slot: list[int | None] = [None] * self.gpu_slots
        for expert, slot in old_slot.items():
            if expert in selected_set:
                slot_of[expert] = slot
                new_ids_by_slot[slot] = expert
        if new_ids_by_slot == self.hot_ids:
            return False
        promoted = [expert for expert in selected if expert not in old_slot]
        free_slots = [slot for slot, expert in enumerate(new_ids_by_slot) if expert is None]
        if promoted:
            self._promote_experts(promoted, free_slots)
        for expert, slot in zip(promoted, free_slots):
            slot_of[expert] = slot
            new_ids_by_slot[slot] = expert
        self.hot_ids = [int(expert) for expert in new_ids_by_slot]
        self.slot_of_id_cpu = torch.tensor(slot_of, dtype=torch.int32)
        slot_gpu = torch.tensor(
            [slot if slot >= 0 else self.gpu_slots for slot in slot_of],
            dtype=torch.int32,
            device=self.slot_of_id.device,
        )
        self.slot_of_id.copy_(slot_gpu)
        return True

    def forward_with_shared(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared: torch.Tensor,
        gate_w: torch.Tensor,
        *,
        aux: torch.cuda.Stream | None = None,
        up_event: torch.cuda.Event | None = None,
        down_event: torch.cuda.Event | None = None,
        shared_ready: torch.cuda.Event | None = None,
    ) -> torch.Tensor | None:
        """Fused MoE epilogue when the assignment layout is trivial; None otherwise."""
        if not self.awq or self.hybrid:
            return None
        num_tokens = x.shape[0]
        if num_tokens < 1 or num_tokens > 8 or topk_ids.shape[1] != self.top_k:
            return None
        if self.spill_enabled and self.cache:
            rows = num_tokens
            mapped = self._spill_mapped[: rows * self.top_k].view(rows, self.top_k)
            w_gpu = self._spill_weights[: rows * self.top_k].view(rows, self.top_k)
            tinyops.spill_moe_ring(
                self.spill_token,
                topk_ids.contiguous(),
                x,
                topk_weights.contiguous(),
                self.cache_expert_slot,
                mapped,
                w_gpu,
                self.cache_stats,
            )
            down, _, top_k, tokens, block_m = self._awq_gpu_down(x, mapped, block_m=16)
            if block_m != 1:
                return None
            if shared_ready is not None:
                torch.cuda.current_stream(x.device).wait_event(shared_ready)
            return tinyops.spill_moe_finalize(
                down,
                w_gpu,
                topk_weights.contiguous(),
                shared.contiguous(),
                x.contiguous(),
                gate_w.contiguous(),
                self.spill_token,
                top_k,
                tokens,
            )
        if self.cache and num_tokens * self.top_k > self.num_slots:
            return None
        split = self.cache and aux is not None and up_event is not None and down_event is not None
        if self.cache:
            mapped = self._cache_map(
                topk_ids.contiguous(),
                split_aux=aux if split else None,
                up_event=up_event if split else None,
                down_event=down_event if split else None,
            )
        else:
            mapped = topk_ids.contiguous()
        down, _, top_k, tokens, block_m = self._awq_gpu_down(
            x, mapped, block_m=16, down_ready=down_event if split else None
        )
        if block_m != 1:
            if split:
                torch.cuda.current_stream(x.device).wait_event(down_event)
            return None
        if shared_ready is not None:
            torch.cuda.current_stream(x.device).wait_event(shared_ready)
        return tinyops.moe_finalize_shared(
            down,
            topk_weights.contiguous(),
            shared.contiguous(),
            x.contiguous(),
            gate_w.contiguous(),
            top_k,
            tokens,
        )

    def forward(
        self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> torch.Tensor:
        if not self.awq:
            num_tokens = x.shape[0]
            block_m = 16 if num_tokens <= 16 else 64
            return tinyops.fused_experts(
                x.contiguous(), self.gate_up_proj, self.down_proj, topk_weights, topk_ids, block_m=block_m
            )
        if self.cache:
            if x.shape[0] == 1:
                mapped = self._cache_map(topk_ids)
                return self._forward_awq_gpu(x, topk_weights, mapped)
            # Prefill: process chunks of tokens whose total assignment count
            # (chunk * top_k) fits in the slot pool, so every distinct expert
            # in a chunk is either a hit or accepted into a slot.
            chunk = max(1, self.num_slots // self.top_k)
            outs = []
            start = 0
            while start < x.shape[0]:
                end = min(x.shape[0], start + chunk)
                mapped = self._cache_map(topk_ids[start:end].contiguous())
                outs.append(
                    self._forward_awq_gpu(
                        x[start:end].contiguous(),
                        topk_weights[start:end].contiguous(),
                        mapped,
                        block_m=16,
                    )
                )
                start = end
            return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
        if not self.hybrid:
            return self._forward_awq_gpu(x, topk_weights, topk_ids)
        # Evaluate the hot experts on the GPU, copy their per-assignment outputs
        # to the host, evaluate the cold experts on the CPU and reduce every
        # top-k slot in order so mixed CPU+GPU matches an all-CPU run exactly.
        ids_cpu = topk_ids.to("cpu")
        weights_cpu = topk_weights.to("cpu", dtype=torch.float32)
        x_cpu = x.to("cpu")
        mapped_ids = self.slot_of_id[topk_ids.long()]
        hot_assign = self._forward_awq_gpu_assign(x, mapped_ids)
        hot_cpu = hot_assign.to("cpu", dtype=torch.float32)
        routed_cpu = self._hybrid_routed_cpu(ids_cpu, weights_cpu, x_cpu, hot_cpu)
        return routed_cpu.to(x.device)


class Qwen4MoE(nn.Module):
    """Top-k routed MoE block + gated shared expert."""

    def __init__(
        self,
        config: Qwen4Config,
        dtype: torch.dtype,
        device: torch.device,
        quantized: bool = False,
        gpu_slots: int | None = None,
        expert_cache: bool = False,
        dense_quantized: bool = False,
        hot_experts: list[int] | None = None,
        expert_spill: bool = False,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.shared_inter = config.shared_expert_intermediate_size
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.experts = Qwen4Experts(
            config,
            dtype,
            device,
            awq=quantized,
            gpu_slots=gpu_slots,
            expert_cache=expert_cache,
            hot_experts=hot_experts,
            expert_spill=expert_spill,
        )
        # The shared expert is bf16 in the W4A8 checkpoint; expert-cache mode
        # optionally quantizes it to W8A8 on load to save bandwidth and memory.
        self.shared_gate_up = Qwen4Linear(
            hidden, 2 * self.shared_inter, dtype, device, dense_quantized
        )
        self.shared_down = Qwen4Linear(self.shared_inter, hidden, dtype, device, dense_quantized)
        self.router_weight = nn.Parameter(
            torch.empty(config.num_experts, hidden, dtype=dtype, device=device), requires_grad=False
        )
        self.shared_expert_gate_weight = nn.Parameter(
            torch.empty(hidden, dtype=dtype, device=device), requires_grad=False
        )
        if dense_quantized and device.type == "cuda":
            self.register_buffer(
                "_swiglu_sw",
                torch.zeros(8, self.shared_inter, dtype=torch.float32, device=device),
                persistent=False,
            )
            self.register_buffer(
                "_swiglu_max",
                torch.zeros(8, dtype=torch.int32, device=device),
                persistent=False,
            )
            self.register_buffer(
                "_swiglu_ctr",
                torch.zeros(8, dtype=torch.int32, device=device),
                persistent=False,
            )
        else:
            self._swiglu_sw = None
            self._swiglu_max = None
            self._swiglu_ctr = None

    def _shared_forward(self, x: torch.Tensor) -> torch.Tensor:
        inter = self.shared_inter
        if self.shared_down.weight_q is not None:
            if (
                self._swiglu_sw is not None
                and self.shared_gate_up.weight_q is not None
                and x.device.type == "cuda"
                and 1 <= x.shape[0] <= 8
            ):
                shared_q, shared_scale = tinyops.linear_w8a8_swiglu_quant(
                    x,
                    self.shared_gate_up.weight_q,
                    self.shared_gate_up.weight_scale,
                    self._swiglu_sw,
                    self._swiglu_max,
                    self._swiglu_ctr,
                    inter,
                )
                return self.shared_down.forward_quant(shared_q, shared_scale, x.dtype)
            gate_up = self.shared_gate_up(x)
            shared_q, shared_scale = tinyops.silu_and_mul_quant_split(gate_up, inter)
            return self.shared_down.forward_quant(shared_q, shared_scale, x.dtype)
        gate_up = self.shared_gate_up(x)
        gate = gate_up[:, :inter].contiguous()
        up = gate_up[:, inter:].contiguous()
        return self.shared_down(tinyops.silu_and_mul(gate, up))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        device = x.device
        aux = up_event = down_event = join_event = None
        if device.type == "cuda" and 1 <= x.shape[0] <= 8:
            aux, fork_event, join_event, up_event, down_event = _aux_resources(device)
            main = torch.cuda.current_stream(device)
            fork_event.record(main)
            aux.wait_event(fork_event)
            with torch.cuda.device(device), torch.cuda.stream(aux):
                shared = self._shared_forward(x)
            join_event.record(aux)
        else:
            shared = self._shared_forward(x)
        logits = tinyops.router_gemv(x, self.router_weight)
        weights, ids = tinyops.topk_softmax(logits, self.top_k, normalize=self.norm_topk_prob)
        fused = self.experts.forward_with_shared(
            x,
            weights,
            ids,
            shared,
            self.shared_expert_gate_weight,
            aux=aux,
            up_event=up_event,
            down_event=down_event,
            shared_ready=join_event,
        )
        if fused is not None:
            return fused
        routed = self.experts(x, weights, ids)
        if join_event is not None:
            torch.cuda.current_stream(device).wait_event(join_event)
        shared = tinyops.shared_expert_gate(x, self.shared_expert_gate_weight, shared.contiguous())
        return routed + shared


class Qwen4HyperConnection(nn.Module):
    """mHC low-rank input mix + gated residual write-back over ``hc_count`` streams."""

    def __init__(
        self,
        config: Qwen4Config,
        dtype: torch.dtype,
        device: torch.device,
        use_combine: bool = True,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        self.hc = config.hc_count
        self.hidden = config.hidden_size
        self.eps = config.rms_norm_eps
        hc_hidden = config.hc_hidden_size
        self.hc_norm_weight = nn.Parameter(
            torch.empty(hc_hidden, dtype=dtype, device=device), requires_grad=False
        )
        self.input_mix_weight_down = nn.Parameter(
            torch.empty(config.hc_lowrank, hc_hidden, dtype=dtype, device=device), requires_grad=False
        )
        self.input_mix_weight_up = nn.Parameter(
            torch.empty(hc_hidden, config.hc_lowrank, dtype=dtype, device=device), requires_grad=False
        )
        self._int8 = bool(quantized)
        self._int8_ready = False
        if self._int8:
            self.register_buffer(
                "input_mix_weight_down_q",
                torch.empty(config.hc_lowrank, hc_hidden, dtype=torch.int8, device=device),
                persistent=False,
            )
            self.register_buffer(
                "input_mix_weight_down_scale",
                torch.empty(config.hc_lowrank, dtype=torch.float32, device=device),
                persistent=False,
            )
            self.register_buffer(
                "input_mix_weight_up_q",
                torch.empty(hc_hidden, config.hc_lowrank, dtype=torch.int8, device=device),
                persistent=False,
            )
            self.register_buffer(
                "input_mix_weight_up_scale",
                torch.empty(hc_hidden, dtype=torch.float32, device=device),
                persistent=False,
            )
        else:
            self.input_mix_weight_down_q = None
            self.input_mix_weight_down_scale = None
            self.input_mix_weight_up_q = None
            self.input_mix_weight_up_scale = None
        if use_combine:
            self.block_inject_weight = nn.Parameter(
                torch.empty(self.hc, hc_hidden, dtype=dtype, device=device), requires_grad=False
            )
        else:
            self.block_inject_weight = None

    def _ensure_int8(self) -> None:
        """Quantize the mHC mix weights to per-row symmetric int8 once and free the fp copies."""
        if not self._int8 or self._int8_ready:
            return
        with torch.no_grad():
            for w, q, s in (
                (
                    self.input_mix_weight_down,
                    self.input_mix_weight_down_q,
                    self.input_mix_weight_down_scale,
                ),
                (
                    self.input_mix_weight_up,
                    self.input_mix_weight_up_q,
                    self.input_mix_weight_up_scale,
                ),
            ):
                wf = w.detach().float()
                max_abs = wf.abs().amax(dim=1)
                scale = max_abs / 127.0
                inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
                q.copy_(torch.round(wf * inv[:, None]).clamp_(-127, 127).to(torch.int8))
                s.copy_(scale)
                w.data = torch.empty(0, dtype=w.dtype, device=w.device)
        self._int8_ready = True

    def mix(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(normed_streams, mixed_sublayer_input)``."""
        if not x.is_contiguous():
            x = x.contiguous()
        if self._int8:
            self._ensure_int8()
            return tinyops.fused_hc_mix_int8(
                x,
                self.hc_norm_weight,
                self.input_mix_weight_down_q,
                self.input_mix_weight_down_scale,
                self.input_mix_weight_up_q,
                self.input_mix_weight_up_scale,
                self.hc,
                self.eps,
            )
        return tinyops.fused_hc_mix(
            x,
            self.hc_norm_weight,
            self.input_mix_weight_down,
            self.input_mix_weight_up,
            self.hc,
            self.eps,
        )

    def mix_normed(self, normed: torch.Tensor) -> torch.Tensor:
        """Apply the mHC mix to an already-normalized stream tensor."""
        if not normed.is_contiguous():
            normed = normed.contiguous()
        if self._int8:
            self._ensure_int8()
            return tinyops.hc_mix_int8(
                normed,
                self.input_mix_weight_down_q,
                self.input_mix_weight_down_scale,
                self.input_mix_weight_up_q,
                self.input_mix_weight_up_scale,
                self.hc,
            )
        return tinyops.hc_mix(
            normed,
            self.input_mix_weight_down,
            self.input_mix_weight_up,
            self.hc,
        )

    def combine(
        self, block_output: torch.Tensor, residual: torch.Tensor, normed: torch.Tensor
    ) -> torch.Tensor:
        return tinyops.hc_combine(
            block_output.contiguous(),
            residual.contiguous(),
            normed.contiguous(),
            self.block_inject_weight,
            self.hc,
        )


class Qwen4PLE(nn.Module):
    """Per-layer hashed n-gram embedding injected into the mHC streams."""

    def __init__(
        self,
        config: Qwen4Config,
        ple_layer_index: int,
        dtype: torch.dtype,
        device: torch.device,
        table: torch.Tensor | None = None,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden = config.hidden_size
        self.hc = config.hc_count
        self.hc_hidden = config.hc_hidden_size
        self.eps = config.rms_norm_eps
        self.ngram_heads = config.ngram_heads
        self.head_dim = config.ple_head_dim
        self.ple_embed_dim = config.ple_embed_dim
        self.ngram_size = config.ngram_size
        self.eos_token_id = config.eos_token_id
        self.dtype = dtype
        self.device = device
        multipliers = build_layer_multipliers(config.vocab_size, config.ngram_size, ple_layer_index, config.seed)
        sizes, offsets, total = build_ngram_head_vocab(
            config.ngram_vocab_size_base, self.ngram_heads, ple_layer_index
        )
        divisor = config.make_ngram_vocab_size_divisible_by
        self.padded_vocab = math.ceil(total / divisor) * divisor
        self.register_buffer(
            "multipliers", torch.tensor(multipliers, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "vocab_sizes", torch.tensor(sizes, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "offsets", torch.tensor(offsets, dtype=torch.int64, device=device), persistent=False
        )
        self.key_proj = Qwen4Linear(self.ple_embed_dim, self.hc_hidden, dtype, device, quantized)
        self.value_proj = Qwen4Linear(self.ple_embed_dim, self.hidden, dtype, device, quantized)
        self.norm_key_weight = nn.Parameter(
            torch.empty(self.hc_hidden, dtype=dtype, device=device), requires_grad=False
        )
        self.norm_query_weight = nn.Parameter(
            torch.empty(self.hc_hidden, dtype=dtype, device=device), requires_grad=False
        )
        self.norm_conv_weight = nn.Parameter(
            torch.empty(self.hc_hidden, dtype=dtype, device=device), requires_grad=False
        )
        self.conv1d_weight = nn.Parameter(
            torch.empty(self.hc_hidden, 1, config.ple_conv_kernel_size, dtype=dtype, device=device),
            requires_grad=False,
        )
        self.ngram_table = None
        if table is not None:
            self.ngram_table = nn.Parameter(table, requires_grad=False)
        self.host_table: NgramHostTable | None = None
        # Host-side copies for the CPU n-gram hash path (host mmap table).
        self._cpu_multipliers = torch.tensor(multipliers, dtype=torch.int64)
        self._cpu_vocab_sizes = torch.tensor(sizes, dtype=torch.int64)
        self._cpu_offsets = torch.tensor(offsets, dtype=torch.int64)
        self._pin_buffer: torch.Tensor | None = None
        # Precomputed embedding buffer used by the CUDA-graph decode path.
        self._graph_emb: torch.Tensor | None = None

    def set_host_table(self, host_table: NgramHostTable) -> None:
        self.host_table = host_table

    def _to_device_embedding(self, gathered: np.ndarray) -> torch.Tensor:
        num_tokens = gathered.shape[0]
        if self.device.type == "cuda":
            if self._pin_buffer is None or self._pin_buffer.shape[0] < num_tokens:
                capacity = max(num_tokens, self.config.max_dense_tokens)
                self._pin_buffer = torch.empty(
                    capacity, self.ple_embed_dim, dtype=torch.float32, pin_memory=True
                )
            staged = self._pin_buffer[:num_tokens]
            staged.copy_(torch.from_numpy(gathered))
            emb = staged.to(device=self.device, non_blocking=True)
        else:
            emb = torch.from_numpy(gathered).to(device=self.device)
        return emb.to(dtype=self.dtype)

    def _host_gather(self, contexts: torch.Tensor) -> np.ndarray:
        """Hash CPU contexts and gather float32 PLE rows from the host table."""
        if self.host_table is None:
            raise RuntimeError("PLE n-gram table is not loaded")
        ids = tinyops.qwen4_ngram_hash(
            contexts,
            self._cpu_multipliers,
            self._cpu_vocab_sizes,
            self._cpu_offsets,
            self.eos_token_id,
        )
        return self.host_table.gather(ids.numpy())

    def _embedding(self, contexts: torch.Tensor) -> torch.Tensor:
        num_tokens = contexts.shape[0]
        if self.ngram_table is not None:
            if contexts.device != self.device:
                contexts = contexts.to(self.device)
            ids = tinyops.qwen4_ngram_hash(
                contexts, self.multipliers, self.vocab_sizes, self.offsets, self.eos_token_id
            )
            emb = tinyops.embedding(self.ngram_table, ids)
            return emb.reshape(num_tokens, self.ple_embed_dim)
        if self.host_table is None:
            raise RuntimeError("PLE n-gram table is not loaded")
        # Hash on the host from CPU token ids: avoids a device->host sync so the
        # mmap row gather overlaps with the GPU work of the preceding layers.
        gathered = self._host_gather(contexts)
        return self._to_device_embedding(gathered)

    def prefetch_embedding(self, input_ids: torch.Tensor, state: _PLEState) -> torch.Tensor:
        """Hash + gather embeddings for ``input_ids`` and advance the n-gram history."""
        num_tokens = input_ids.shape[0]
        ids_cpu = input_ids if input_ids.device.type == "cpu" else input_ids.cpu()
        full = torch.cat([state.history, ids_cpu])
        contexts = torch.stack(
            [full[0:num_tokens], full[1 : num_tokens + 1], full[2 : num_tokens + 2]], dim=-1
        ).contiguous()
        state.history = full[-2:].clone()
        return self._embedding(contexts)

    def forward(self, hidden: torch.Tensor, input_ids: torch.Tensor, state: _PLEState) -> torch.Tensor:
        num_tokens = hidden.shape[0]
        if self._graph_emb is not None:
            emb = self._graph_emb
        else:
            emb = self.prefetch_embedding(input_ids, state)
        if not hidden.is_contiguous():
            hidden = hidden.contiguous()
        key = tinyops.grouped_gemma_rmsnorm(
            self.key_proj(emb), self.norm_key_weight, self.hidden, self.eps
        ).view(num_tokens, self.hc, self.hidden)
        value = self.value_proj(emb)
        query = tinyops.grouped_gemma_rmsnorm(
            hidden, self.norm_query_weight, self.hidden, self.eps
        ).view(num_tokens, self.hc, self.hidden)
        gated = tinyops.qwen4_gate_reduce(key, query, value)
        flat = gated.reshape(num_tokens, self.hc_hidden)
        normed = tinyops.grouped_gemma_rmsnorm(
            flat, self.norm_conv_weight, self.hidden, self.eps
        )
        if num_tokens == 1:
            state_indices = state.state_indices
            query_start_loc = state.query_start_loc
            req_indices = state.req_indices
            token_offsets = state.token_offsets
        else:
            state_indices, query_start_loc, req_indices, token_offsets = state.get_multi(num_tokens)
        conv_out = tinyops.short_conv_varlen(
            normed,
            self.conv1d_weight,
            state.conv_state,
            state_indices,
            query_start_loc,
            req_indices,
            token_offsets,
            self.ngram_size,
            activation="silu",
        )
        return flat + conv_out


class Qwen4DecoderLayer(nn.Module):
    """One decoder layer: optional PLE, attention, MoE, each wrapped in mHC."""

    def __init__(
        self,
        config: Qwen4Config,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
        quantized: bool = False,
        ple_layer_index: int | None = None,
        gpu_slots: int | None = None,
        expert_cache: bool = False,
        dense_quantized: bool = False,
        hot_experts: list[int] | None = None,
        expert_spill: bool = False,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.layer_type = config.layer_types[layer_id]
        self.device = device
        self.hc = config.hc_count
        self.hidden = config.hidden_size
        self.eps = config.rms_norm_eps
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GDN(config, dtype, device, quantized=dense_quantized)
            self.linear_attn.layer_id = layer_id
            self.self_attn = None
        else:
            self.self_attn = Qwen4Attention(
                config, dtype, device, quantized=quantized, dense_quantized=dense_quantized
            )
            self.linear_attn = None
        self.mlp = Qwen4MoE(
            config,
            dtype,
            device,
            quantized=quantized,
            gpu_slots=gpu_slots,
            expert_cache=expert_cache,
            dense_quantized=dense_quantized,
            hot_experts=hot_experts,
            expert_spill=expert_spill,
        )
        self.attn_hc = Qwen4HyperConnection(
            config, dtype, device, use_combine=True, quantized=dense_quantized
        )
        self.mlp_hc = Qwen4HyperConnection(
            config, dtype, device, use_combine=True, quantized=dense_quantized
        )
        self.ple = (
            Qwen4PLE(config, ple_layer_index, dtype, device, quantized=dense_quantized)
            if ple_layer_index is not None
            else None
        )

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor | None,
        input_ids: torch.Tensor | None,
        state: _LayerState,
        seq_len: int | None,
        *,
        record: object | None = None,
        multi_seq_lens: torch.Tensor | None = None,
        tap_out: torch.Tensor | None = None,
        tap_slot: int = -1,
    ) -> torch.Tensor:
        if self.ple is not None:
            if record is not None:
                record.record_ple(self.layer_id, hidden)
            hidden = hidden + self.ple(hidden, input_ids, state.ple)
        normed, mixed = self.attn_hc.mix(hidden)
        if tap_out is not None and tap_slot >= 0:
            tap_out[:, tap_slot * self.hidden : (tap_slot + 1) * self.hidden].copy_(mixed)
        if self.linear_attn is not None:
            attn_out = self.linear_attn(mixed, state.gdn, record)
        else:
            assert cos_sin_cache is not None
            attn_out = self.self_attn(
                mixed, cos_sin_cache, positions, state.attn, seq_len, multi_seq_lens
            )
        combined, normed_mlp = tinyops.hc_combine_norm(
            attn_out.contiguous(),
            hidden.contiguous(),
            normed.contiguous(),
            self.attn_hc.block_inject_weight,
            self.mlp_hc.hc_norm_weight,
            self.hc,
            self.eps,
        )
        mixed_mlp = self.mlp_hc.mix_normed(normed_mlp)
        mlp_out = self.mlp(mixed_mlp)
        return tinyops.hc_combine(
            mlp_out.contiguous(),
            combined.contiguous(),
            normed_mlp.contiguous(),
            self.mlp_hc.block_inject_weight,
            self.hc,
        )


# ---------------------------------------------------------------------------
# Runtime state
# ---------------------------------------------------------------------------


class _GDNState:
    def __init__(self, config: Qwen4Config, dtype: torch.dtype, device: torch.device) -> None:
        self.conv_state = torch.zeros(
            1, config.gdn_conv_dim, config.linear_conv_kernel_dim - 1, dtype=dtype, device=device
        )
        self.recurrent = torch.zeros(
            1,
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
            dtype=torch.float32,
            device=device,
        )


class _FullAttnState:
    def __init__(
        self,
        config: Qwen4Config,
        dtype: torch.dtype,
        device: torch.device,
        max_seq_len: int,
        block_size: int,
    ) -> None:
        num_blocks = (max_seq_len + block_size - 1) // block_size
        self.block_size = block_size
        self.k_cache = torch.zeros(
            num_blocks, config.num_key_value_heads, block_size, config.head_dim, dtype=dtype, device=device
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).view(1, num_blocks)
        self.block_table_batch: torch.Tensor | None = None
        self.seq_lens = torch.zeros(1, dtype=torch.int32, device=device)
        self.kv_heads = torch.arange(config.num_key_value_heads, dtype=torch.int64, device=device)

    def ensure_batch_table(self, batch: int) -> torch.Tensor:
        """Return a ``(batch, num_blocks)`` block table with identical identity rows."""
        if self.block_table_batch is None or self.block_table_batch.shape[0] < batch:
            self.block_table_batch = self.block_table.expand(batch, -1).contiguous()
        return self.block_table_batch[:batch]

    def write(
        self, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor, seq_len: int | None = None
    ) -> None:
        # The single-sequence block table is the identity, so logical position
        # ``p`` maps to block ``p // block_size`` and slot ``p % block_size``.
        # The cache layout is ``(num_blocks, num_kv_heads, block_size, head_dim)``.
        if k.is_cuda and positions.device == k.device and self.seq_lens.dtype == torch.int32:
            tinyops.kv_cache_write_pos(
                k.contiguous(),
                v.contiguous(),
                self.k_cache,
                self.v_cache,
                positions.contiguous(),
                self.block_size,
                self.seq_lens if seq_len is not None else None,
                int(seq_len) if seq_len is not None else -1,
            )
            return
        num_tokens, num_kv_heads, head_dim = k.shape
        positions = positions.to(torch.int64)
        block = positions // self.block_size
        slot = positions % self.block_size
        rows = ((block[:, None] * num_kv_heads + self.kv_heads[None, :]) * self.block_size + slot[:, None])
        rows = rows.reshape(-1)
        self.k_cache.view(-1, head_dim).index_copy_(0, rows, k.reshape(num_tokens * num_kv_heads, head_dim))
        self.v_cache.view(-1, head_dim).index_copy_(0, rows, v.reshape(num_tokens * num_kv_heads, head_dim))
        if seq_len is not None:
            self.seq_lens.fill_(seq_len)


class _PLEState:
    def __init__(self, config: Qwen4Config, dtype: torch.dtype, device: torch.device) -> None:
        state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size
        # Slot 0 is reserved by tinyops.short_conv_* (never written); the single
        # request uses slot 1.
        self.conv_state = torch.zeros(2, config.hc_hidden_size, state_len, dtype=dtype, device=device)
        # Token history stays on the host for the CPU n-gram hash path.
        self.history = torch.full((config.ngram_size - 1,), config.eos_token_id, dtype=torch.int64)
        # Reused decode indices for short_conv_varlen (T = 1).
        self.state_indices = torch.tensor([1], dtype=torch.int32, device=device)
        self.query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=device)
        self.req_indices = torch.zeros(1, dtype=torch.int32, device=device)
        self.token_offsets = torch.zeros(1, dtype=torch.int32, device=device)
        self.multi_cache: dict[int, tuple[torch.Tensor, ...]] = {}

    def get_multi(self, num_tokens: int) -> tuple[torch.Tensor, ...]:
        cached = self.multi_cache.get(num_tokens)
        if cached is None:
            device = self.conv_state.device
            cached = (
                torch.ones(1, dtype=torch.int32, device=device),
                torch.tensor([0, num_tokens], dtype=torch.int32, device=device),
                torch.zeros(num_tokens, dtype=torch.int32, device=device),
                torch.arange(num_tokens, dtype=torch.int32, device=device),
            )
            self.multi_cache[num_tokens] = cached
        return cached


class _LayerState:
    def __init__(self) -> None:
        self.gdn: _GDNState | None = None
        self.attn: _FullAttnState | None = None
        self.ple: _PLEState | None = None


class Qwen4State:
    """Incremental single-sequence state (KV caches, GDN states, PLE states)."""

    def __init__(self, model: Qwen4ForCausalLM, max_seq_len: int | None = None, block_size: int = 64) -> None:
        config = model.config
        limit = config.max_dense_tokens
        if max_seq_len is None or max_seq_len > limit:
            max_seq_len = limit
        self.max_seq_len = int(max_seq_len)
        self.seq_len = 0
        ple_map = config.ple_layer_map
        self.layers: list[_LayerState] = []
        for layer_id, layer in enumerate(model.layers):
            entry = _LayerState()
            if layer.layer_type == "linear_attention":
                entry.gdn = _GDNState(config, model.dtype, layer.device)
            else:
                entry.attn = _FullAttnState(config, model.dtype, layer.device, self.max_seq_len, block_size)
            if layer_id in ple_map:
                entry.ple = _PLEState(config, model.dtype, layer.device)
            self.layers.append(entry)


class _VerifyRecorder:
    """Persistent buffers capturing per-token GDN/PLE inputs during verification.

    The buffers are written by CUDA-graph captured copies and consumed by the
    eager rollback path when only a prefix of the verified draft tokens is
    accepted. Copies are deferred and batched with ``tinyops.batch_copy`` (one
    graph node per device group instead of one per tensor) at each graph segment
    boundary via :meth:`flush`.
    """

    _GDN_FIELDS = ("mixed", "q", "k", "v", "a", "b")

    def __init__(self, model: Qwen4ForCausalLM, num_tokens: int) -> None:
        self.num_tokens = int(num_tokens)
        self.gdn: dict[int, dict[str, torch.Tensor]] = {}
        self.ple: dict[int, torch.Tensor] = {}
        for layer_id, layer in enumerate(model.layers):
            if layer.linear_attn is not None:
                gdn = layer.linear_attn
                dev = layer.device
                self.gdn[layer_id] = {
                    "mixed": torch.empty(num_tokens, gdn.conv_dim, dtype=model.dtype, device=dev),
                    "q": torch.empty(
                        1, num_tokens, gdn.num_k_heads, gdn.head_k_dim, dtype=model.dtype, device=dev
                    ),
                    "k": torch.empty(
                        1, num_tokens, gdn.num_k_heads, gdn.head_k_dim, dtype=model.dtype, device=dev
                    ),
                    "v": torch.empty(
                        1, num_tokens, gdn.num_v_heads, gdn.head_v_dim, dtype=model.dtype, device=dev
                    ),
                    "a": torch.empty(1, num_tokens, gdn.num_v_heads, dtype=model.dtype, device=dev),
                    "b": torch.empty(1, num_tokens, gdn.num_v_heads, dtype=model.dtype, device=dev),
                }
            if layer.ple is not None:
                self.ple[layer_id] = torch.empty(
                    num_tokens, model.config.hc_hidden_size, dtype=model.dtype, device=layer.device
                )
        self._gdn_pending: dict[str, list[torch.Tensor]] = {f: [] for f in self._GDN_FIELDS}
        self._gdn_pending_layers: list[int] = []
        self._ple_pending: list[torch.Tensor] = []
        self._ple_pending_layers: list[int] = []

    def begin(self) -> None:
        for name in self._GDN_FIELDS:
            self._gdn_pending[name].clear()
        self._gdn_pending_layers.clear()
        self._ple_pending.clear()
        self._ple_pending_layers.clear()

    def record_gdn(
        self,
        layer_id: int,
        mixed: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> None:
        self._gdn_pending_layers.append(layer_id)
        self._gdn_pending["mixed"].append(mixed)
        self._gdn_pending["q"].append(q)
        self._gdn_pending["k"].append(k)
        self._gdn_pending["v"].append(v)
        self._gdn_pending["a"].append(a)
        self._gdn_pending["b"].append(b)

    def record_ple(self, layer_id: int, hidden: torch.Tensor) -> None:
        self._ple_pending_layers.append(layer_id)
        self._ple_pending.append(hidden)

    def flush(self) -> None:
        # Batched copies must stay within one device (multi-GPU layer splits
        # record layers on several devices inside the same verify pass).
        if self._gdn_pending_layers:
            groups: dict[torch.device, list[int]] = {}
            for index, layer_id in enumerate(self._gdn_pending_layers):
                groups.setdefault(self.gdn[layer_id]["mixed"].device, []).append(index)
            for indices in groups.values():
                dst_list = []
                src_list = []
                for i in indices:
                    layer_id = self._gdn_pending_layers[i]
                    for name in self._GDN_FIELDS:
                        dst_list.append(self.gdn[layer_id][name])
                        src_list.append(self._gdn_pending[name][i])
                tinyops.batch_copy(dst_list, src_list)
            for name in self._GDN_FIELDS:
                self._gdn_pending[name].clear()
            self._gdn_pending_layers.clear()
        if self._ple_pending_layers:
            groups = {}
            for index, layer_id in enumerate(self._ple_pending_layers):
                groups.setdefault(self.ple[layer_id].device, []).append(index)
            for indices in groups.values():
                tinyops.batch_copy(
                    [self.ple[self._ple_pending_layers[i]] for i in indices],
                    [self._ple_pending[i] for i in indices],
                )
            self._ple_pending.clear()
            self._ple_pending_layers.clear()


class Qwen4MTP(nn.Module):
    """One-layer MTP draft head using the checkpoint ``mtp.*`` weights."""

    def __init__(self, config: Qwen4Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        if config.mtp_num_hidden_layers != 1:
            raise ValueError(
                f"MTP requires mtp.num_hidden_layers == 1, got {config.mtp_num_hidden_layers}"
            )
        self.config = config
        self.dtype = dtype
        self.device = device
        self.hc = config.hc_count
        self.hidden = config.hidden_size
        self.hc_hidden = config.hc_hidden_size
        self.eps = config.rms_norm_eps
        self.pre_norm_embedding = nn.Parameter(
            torch.empty(config.hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.pre_norm_hidden = nn.Parameter(
            torch.empty(config.hc_hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.fc_embedding = Qwen4Linear(
            config.hidden_size, config.hidden_size, dtype, device, quantized=True
        )
        self.fc_hidden = Qwen4Linear(
            config.hidden_size, config.hidden_size, dtype, device, quantized=True
        )
        self.mtp_config = replace(
            config,
            num_hidden_layers=1,
            layer_types=["full_attention"],
            ple_layer_ids=[],
            rope_theta=config.mtp_rope_theta,
            mtp_num_hidden_layers=0,
            mtp_layer_types=[],
        )
        self.layer = Qwen4DecoderLayer(
            self.mtp_config,
            0,
            dtype,
            device,
            quantized=True,
            dense_quantized=True,
        )
        self.head_hc = Qwen4HyperConnection(
            config, dtype, device, use_combine=False, quantized=True
        )
        rotary = RotaryEmbedding(
            config.rotary_dim, config.mtp_rope_theta, config.max_position_embeddings, device=device
        )
        rotary.ensure_capacity(config.max_dense_tokens)
        half = config.rotary_dim // 2
        self.cos_sin_cache = torch.cat(
            [rotary.cos_cache[:, :half], rotary.sin_cache[:, :half]], dim=-1
        ).contiguous()

    def new_layer_state(self, max_seq_len: int) -> _LayerState:
        layer_state = _LayerState()
        layer_state.attn = _FullAttnState(
            self.mtp_config, self.dtype, self.device, max_seq_len, 64
        )
        return layer_state

    def input_proj(
        self, embed_tokens: torch.Tensor, token_ids: torch.Tensor, hc_in: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = token_ids.shape[0]
        emb = tinyops.embedding(embed_tokens, token_ids)
        e_norm = tinyops.gemma_rmsnorm(emb.contiguous(), self.pre_norm_embedding, self.eps)
        e_proj = self.fc_embedding(e_norm).view(num_tokens, 1, self.hidden)
        h_norm = tinyops.grouped_gemma_rmsnorm(
            hc_in.contiguous(), self.pre_norm_hidden, self.hidden, self.eps
        ).view(num_tokens * self.hc, self.hidden)
        h_proj = self.fc_hidden(h_norm).view(num_tokens, self.hc, self.hidden)
        return (h_proj + e_proj).reshape(num_tokens, self.hc_hidden)

    def kv_only(
        self,
        embed_tokens: torch.Tensor,
        tokens: torch.Tensor,
        hc_in: torch.Tensor,
        positions: torch.Tensor,
        layer_state: _LayerState,
    ) -> None:
        """Write MTP attention K/V for ``tokens`` paired with ``hc_in``."""
        num_tokens = tokens.shape[0]
        if num_tokens == 0:
            return
        hc_state = self.input_proj(embed_tokens, tokens, hc_in)
        _, mixed = self.layer.attn_hc.mix(hc_state)
        attn = self.layer.self_attn
        assert attn is not None
        q_gate = attn.q_proj(mixed)
        k_in = attn.k_proj(mixed)
        v = attn.v_proj(mixed).view(num_tokens, attn.num_kv_heads, attn.head_dim)
        _q, k, _gate = tinyops.fused_qk_gemma_rmsnorm_rope_gate(
            q_gate,
            k_in,
            attn.q_norm_weight,
            attn.k_norm_weight,
            self.cos_sin_cache,
            positions,
            attn.eps,
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            self.mtp_config.rotary_dim,
            has_gate=True,
        )
        k = k.view(num_tokens, attn.num_kv_heads, attn.head_dim)
        layer_state.attn.write(k, v, positions, None)

    def draft_step(
        self,
        embed_tokens: torch.Tensor,
        lm_head: Qwen4Linear,
        token_ids: torch.Tensor,
        hc_in: torch.Tensor,
        positions: torch.Tensor,
        layer_state: _LayerState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one draft step (T=1) and return ``(next_token, post_layer_hc)``."""
        hc_state = self.input_proj(embed_tokens, token_ids, hc_in)
        hc_state = self.layer(
            hc_state, positions, self.cos_sin_cache, None, layer_state, None
        )
        _, final_h = self.head_hc.mix(hc_state)
        logits = lm_head(final_h)
        token = torch.argmax(logits, dim=-1).to(torch.int64)
        return token, hc_state


def _sample_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator | None,
) -> int:
    logits = logits.detach().float().cpu()
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())
    logits = logits / temperature
    if 0 < top_k < logits.numel():
        threshold = torch.topk(logits, top_k).values[-1]
        logits = torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)
    probs = torch.softmax(logits, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        keep = cumulative - sorted_probs < top_p
        keep[0] = True
        probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_probs * keep)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=generator).item())


class _Qwen4DecodeGraph:
    """CUDA-graph captured single-token decode, one graph per device group.

    Prefill and the first sampled token run through the eager path; every
    subsequent greedy decode step replays the captured graphs (embedding +
    layer groups + mixer + lm_head + argmax). The host-side PLE n-gram gather
    and the small position / sequence-length updates stay outside the graphs.
    """

    def __init__(self, model: Qwen4ForCausalLM, state: Qwen4State) -> None:
        self.model = model
        self.state = state
        self.groups: list[tuple[torch.device, list[int]]] = []
        for layer_id, layer in enumerate(model.layers):
            if not self.groups or self.groups[-1][0] != layer.device:
                self.groups.append((layer.device, []))
            self.groups[-1][1].append(layer_id)
        self.devices = [device for device, _ in self.groups]
        hc_hidden = model.config.hc_hidden_size
        dtype = model.dtype
        self.pos_buf: dict[torch.device, torch.Tensor] = {}
        self.hidden_in: dict[torch.device, torch.Tensor] = {}
        self.streams: dict[torch.device, torch.cuda.Stream] = {}
        for index, device in enumerate(self.devices):
            self.pos_buf[device] = torch.zeros(1, dtype=torch.int64, device=device)
            self.streams[device] = torch.cuda.Stream(device=device)
            if index > 0:
                self.hidden_in[device] = torch.zeros(1, hc_hidden, dtype=dtype, device=device)
        self.ids_buf = torch.zeros(1, dtype=torch.int64, device=model.embed_device)
        self.emb_buf: torch.Tensor | None = None
        self.emb_pin: torch.Tensor | None = None
        if model.embed_on_host:
            self.emb_buf = torch.zeros(
                1, model.config.hidden_size, dtype=dtype, device=model.embed_device
            )
            self.emb_pin = torch.zeros(
                1, model.config.hidden_size, dtype=dtype, pin_memory=True
            )
        self.ple_buffers: dict[int, torch.Tensor] = {}
        self.ple_layer_ids: list[int] = []
        for layer_id, layer in enumerate(model.layers):
            if layer.ple is not None:
                self.ple_layer_ids.append(layer_id)
                self.ple_buffers[layer_id] = torch.zeros(
                    1, layer.ple.ple_embed_dim, dtype=dtype, device=layer.device
                )
        self.token_out = torch.zeros(1, dtype=torch.int64, device=self.devices[-1])
        self.graphs: list[torch.cuda.CUDAGraph] = []
        self.outputs: list[torch.Tensor] = []
        self._events = [torch.cuda.Event() for _ in self.devices]
        self._capture()

    def _run_group(self, group_index: int, layers_state: list[_LayerState]) -> torch.Tensor:
        model = self.model
        device, layer_ids = self.groups[group_index]
        if group_index == 0:
            if model.embed_on_host:
                assert self.emb_buf is not None
                hidden = self.emb_buf
            else:
                hidden = tinyops.embedding(model.embed_tokens, self.ids_buf)
            hidden = hidden.repeat(1, model.config.hc_count)
        else:
            hidden = self.hidden_in[device]
        positions = self.pos_buf[device]
        for layer_id in layer_ids:
            layer = model.layers[layer_id]
            cos_sin_cache = None
            if layer.layer_type != "linear_attention":
                cos_sin_cache = model._cos_sin_caches[device]
            hidden = layer(hidden, positions, cos_sin_cache, None, layers_state[layer_id], None)
        if group_index == len(self.groups) - 1:
            _, mixed = model.mixer.mix(hidden)
            logits = model.lm_head(mixed)
            self.token_out.copy_(torch.argmax(logits, dim=-1))
        return hidden

    def _capture(self) -> None:
        model, state = self.model, self.state
        for layer_id in self.ple_layer_ids:
            model.layers[layer_id].ple._graph_emb = self.ple_buffers[layer_id]
        scratch: Qwen4State | None = model.new_state(max_seq_len=state.max_seq_len)
        try:
            for entry in scratch.layers:
                if entry.attn is not None:
                    entry.attn.seq_lens.fill_(state.seq_len + 1)
            for device in self.devices:
                self.pos_buf[device].fill_(state.seq_len)
            for group_index, device in enumerate(self.devices):
                stream = self.streams[device]
                with torch.cuda.device(device):
                    stream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            self._run_group(group_index, scratch.layers)
                    torch.cuda.current_stream(device).wait_stream(stream)
                    torch.cuda.synchronize(device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        output = self._run_group(group_index, state.layers)
                self.graphs.append(graph)
                self.outputs.append(output)
            torch.cuda.synchronize()
        finally:
            for layer_id in self.ple_layer_ids:
                model.layers[layer_id].ple._graph_emb = None
            scratch = None

    def step(self, token: int) -> int:
        """Feed ``token`` through the graphs and return the next greedy token."""
        model, state = self.model, self.state
        seq_len = state.seq_len
        new_len = seq_len + 1
        token_cpu = torch.tensor([token], dtype=torch.int64)
        prev_event: torch.cuda.Event | None = None
        last_stream: torch.cuda.Stream | None = None
        for group_index, device in enumerate(self.devices):
            stream = self.streams[device]
            _, layer_ids = self.groups[group_index]
            with torch.cuda.device(device), torch.cuda.stream(stream):
                if prev_event is not None:
                    stream.wait_event(prev_event)
                    self.hidden_in[device].copy_(self.outputs[group_index - 1])
                if group_index == 0:
                    if model.embed_on_host:
                        assert self.emb_pin is not None and self.emb_buf is not None
                        self.emb_pin[0].copy_(model.embed_tokens[token])
                        self.emb_buf.copy_(self.emb_pin, non_blocking=True)
                    else:
                        self.ids_buf.fill_(token)
                for layer_id in layer_ids:
                    entry = state.layers[layer_id]
                    if entry.attn is not None:
                        entry.attn.seq_lens.fill_(new_len)
                    if entry.ple is not None:
                        emb = model.layers[layer_id].ple.prefetch_embedding(token_cpu, entry.ple)
                        self.ple_buffers[layer_id].copy_(emb)
                self.pos_buf[device].fill_(seq_len)
                self.graphs[group_index].replay()
            event = self._events[group_index]
            event.record(stream)
            prev_event = event
            last_stream = stream
        assert last_stream is not None
        last_stream.synchronize()
        state.seq_len = new_len
        return int(self.token_out.item())

    def close(self) -> None:
        self.graphs.clear()
        self.outputs.clear()


class _Qwen4HybridDecodeGraph:
    """Per-layer CUDA graphs for hybrid CPU+GPU MoE single-token decode.

    Each layer is split into a GPU graph up to the routed MoE partial output
    (hot experts + shared expert) and a small GPU graph for the post-MoE
    hyper-connection combine. Between the two replays the host reads the tiny
    routing tensors and the MoE input, evaluates the cold experts on the CPU
    and copies their contribution back. Every graph input/output is a
    persistent buffer updated in place, so expert rebalancing between steps
    keeps the captured graphs valid.
    """

    def __init__(self, model: Qwen4ForCausalLM, state: Qwen4State) -> None:
        self.model = model
        self.state = state
        device = model.devices[0]
        assert device.type == "cuda"
        self.device = device
        config = model.config
        dtype = model.dtype
        self.num_layers = config.num_hidden_layers
        hc_hidden = config.hc_hidden_size
        hidden = config.hidden_size
        top_k = config.num_experts_per_tok
        self.pos_buf = torch.zeros(1, dtype=torch.int64, device=device)
        self.token_in = torch.zeros(1, dtype=torch.int64, device=device)
        self.token_out = torch.zeros(1, dtype=torch.int64, device=device)
        self.hidden_buf = [
            torch.zeros(1, hc_hidden, dtype=dtype, device=device)
            for _ in range(self.num_layers + 1)
        ]
        dtype_size = torch.tensor([], dtype=dtype).element_size()
        mlp_words = (hidden * dtype_size + 3) // 4
        hot_words = top_k * hidden  # float32
        total_words = 2 * top_k + mlp_words + hot_words
        self.stage_gpu = []
        self.stage_cpu = []
        self.mlp_in_buf = []
        self.hot_assign_buf = []
        self.ids_buf = []
        self.weights_buf = []
        self.ids_cpu_buf = []
        self.weights_cpu_buf = []
        self.mlp_in_cpu_buf = []
        self.hot_assign_cpu_buf = []
        for _ in range(self.num_layers):
            gpu = torch.empty(total_words, dtype=torch.int32, device=device)
            cpu = torch.empty(total_words, dtype=torch.int32, pin_memory=True)
            self.stage_gpu.append(gpu)
            self.stage_cpu.append(cpu)
            # Pack the four per-layer D2H payloads into one contiguous buffer so a
            # single pinned async copy + one stream sync replaces four blocking copies.
            self.ids_buf.append(gpu[0:top_k].view(1, top_k))
            self.ids_cpu_buf.append(cpu[0:top_k].view(1, top_k))
            o = top_k
            self.weights_buf.append(gpu[o : o + top_k].view(torch.float32).view(1, top_k))
            self.weights_cpu_buf.append(cpu[o : o + top_k].view(torch.float32).view(1, top_k))
            o += top_k
            self.mlp_in_buf.append(gpu[o : o + mlp_words].view(dtype)[:hidden].view(1, hidden))
            self.mlp_in_cpu_buf.append(cpu[o : o + mlp_words].view(dtype)[:hidden].view(1, hidden))
            o += mlp_words
            self.hot_assign_buf.append(
                gpu[o : o + hot_words].view(torch.float32).view(1, top_k, hidden)
            )
            self.hot_assign_cpu_buf.append(
                cpu[o : o + hot_words].view(torch.float32).view(1, top_k, hidden)
            )
        self.routed_buf = [
            torch.zeros(1, hidden, dtype=dtype, device=device) for _ in range(self.num_layers)
        ]
        self.shared_buf = [
            torch.zeros(1, hidden, dtype=dtype, device=device) for _ in range(self.num_layers)
        ]
        self.combined_buf = [
            torch.zeros(1, hc_hidden, dtype=dtype, device=device) for _ in range(self.num_layers)
        ]
        self.normed_buf = [
            torch.zeros(1, hc_hidden, dtype=dtype, device=device) for _ in range(self.num_layers)
        ]
        self.ple_bufs: dict[int, torch.Tensor] = {}
        for layer_id, layer in enumerate(model.layers):
            if layer.ple is not None:
                self.ple_bufs[layer_id] = torch.zeros(
                    1, layer.ple.ple_embed_dim, dtype=dtype, device=device
                )
        self.pin_routed = torch.zeros(1, hidden, dtype=dtype, pin_memory=True)
        self.stream = torch.cuda.Stream(device=device)
        self._pool = torch.cuda.graph_pool_handle()
        self.graphs_pre: list[torch.cuda.CUDAGraph] = []
        self.graphs_post: list[torch.cuda.CUDAGraph] = []
        self.graph_final: torch.cuda.CUDAGraph | None = None
        self._steps = 0
        self._capture()

    def _layer_pre(self, layer_id: int, layers_state: list[_LayerState]) -> None:
        model = self.model
        layer = model.layers[layer_id]
        layer_state = layers_state[layer_id]
        hidden = self.hidden_buf[layer_id]
        if layer.ple is not None:
            hidden = hidden + layer.ple(hidden, None, layer_state.ple)
        normed, mixed = layer.attn_hc.mix(hidden)
        if layer.linear_attn is not None:
            attn_out = layer.linear_attn(mixed, layer_state.gdn)
        else:
            attn_out = layer.self_attn(
                mixed, model._cos_sin_caches[self.device], self.pos_buf, layer_state.attn, None
            )
        combined, normed_mlp = tinyops.hc_combine_norm(
            attn_out.contiguous(),
            hidden.contiguous(),
            normed.contiguous(),
            layer.attn_hc.block_inject_weight,
            layer.mlp_hc.hc_norm_weight,
            layer.hc,
            layer.eps,
        )
        mixed_mlp = layer.mlp_hc.mix_normed(normed_mlp).contiguous()
        moe = layer.mlp
        inter = moe.shared_inter
        gate_up = moe.shared_gate_up(mixed_mlp)
        gate = gate_up[:, :inter].contiguous()
        up = gate_up[:, inter:].contiguous()
        shared = moe.shared_down(tinyops.silu_and_mul(gate, up))
        shared = tinyops.shared_expert_gate(
            mixed_mlp, moe.shared_expert_gate_weight, shared.contiguous()
        )
        logits = tinyops.router_gemv(mixed_mlp, moe.router_weight)
        weights, ids = tinyops.topk_softmax(logits, moe.top_k, normalize=moe.norm_topk_prob)
        experts = moe.experts
        mapped = experts.slot_of_id[ids.long()]
        hot_assign = experts._forward_awq_gpu_assign(mixed_mlp, mapped)
        self.mlp_in_buf[layer_id].copy_(mixed_mlp)
        self.ids_buf[layer_id].copy_(ids)
        self.weights_buf[layer_id].copy_(weights)
        self.hot_assign_buf[layer_id].copy_(hot_assign)
        self.shared_buf[layer_id].copy_(shared)
        self.combined_buf[layer_id].copy_(combined)
        self.normed_buf[layer_id].copy_(normed_mlp)

    def _layer_post(self, layer_id: int) -> None:
        layer = self.model.layers[layer_id]
        mlp_out = self.routed_buf[layer_id] + self.shared_buf[layer_id]
        out = tinyops.hc_combine(
            mlp_out.contiguous(),
            self.combined_buf[layer_id].contiguous(),
            self.normed_buf[layer_id].contiguous(),
            layer.mlp_hc.block_inject_weight,
            layer.hc,
        )
        self.hidden_buf[layer_id + 1].copy_(out)

    def _final(self) -> None:
        model = self.model
        _, mixed = model.mixer.mix(self.hidden_buf[self.num_layers])
        logits = model.lm_head(mixed)
        self.token_out.copy_(torch.argmax(logits, dim=-1))

    def _capture(self) -> None:
        model, state = self.model, self.state
        for layer_id, buf in self.ple_bufs.items():
            model.layers[layer_id].ple._graph_emb = buf
        scratch = model.new_state(max_seq_len=state.max_seq_len)
        try:
            for entry in scratch.layers:
                if entry.attn is not None:
                    entry.attn.seq_lens.fill_(state.seq_len + 1)
            self.pos_buf.fill_(state.seq_len)
            stream = self.stream
            with torch.cuda.device(self.device):
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    for layer_id in range(self.num_layers):
                        self._layer_pre(layer_id, scratch.layers)
                        self._layer_post(layer_id)
                    self._final()
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)
                for layer_id in range(self.num_layers):
                    graph_pre = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph_pre, stream=stream, pool=self._pool):
                        self._layer_pre(layer_id, state.layers)
                    self.graphs_pre.append(graph_pre)
                    graph_post = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph_post, stream=stream, pool=self._pool):
                        self._layer_post(layer_id)
                    self.graphs_post.append(graph_post)
                graph_final = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph_final, stream=stream, pool=self._pool):
                    self._final()
                self.graph_final = graph_final
            torch.cuda.synchronize(self.device)
        finally:
            for layer_id in self.ple_bufs:
                model.layers[layer_id].ple._graph_emb = None
            scratch = None

    def step(self, token: int) -> int:
        """Feed ``token`` through the per-layer graphs and return the next token."""
        model, state = self.model, self.state
        seq_len = state.seq_len
        new_len = seq_len + 1
        token_cpu = torch.tensor([token], dtype=torch.int64)
        self.token_in.fill_(token)
        hidden = tinyops.embedding(model.embed_tokens, self.token_in)
        hidden = hidden.repeat(1, model.config.hc_count)
        self.hidden_buf[0].copy_(hidden)
        self.pos_buf.fill_(seq_len)
        for entry in state.layers:
            if entry.attn is not None:
                entry.attn.seq_lens.fill_(new_len)
        for layer_id, layer in enumerate(model.layers):
            entry = state.layers[layer_id]
            if layer.ple is not None:
                emb = layer.ple.prefetch_embedding(token_cpu, entry.ple)
                self.ple_bufs[layer_id].copy_(emb)
            self.graphs_pre[layer_id].replay()
            self.stage_cpu[layer_id].copy_(self.stage_gpu[layer_id], non_blocking=True)
            torch.cuda.current_stream(self.device).synchronize()
            routed_cpu = layer.mlp.experts._hybrid_routed_cpu(
                self.ids_cpu_buf[layer_id],
                self.weights_cpu_buf[layer_id],
                self.mlp_in_cpu_buf[layer_id],
                self.hot_assign_cpu_buf[layer_id],
            )
            self.pin_routed.copy_(routed_cpu)
            self.routed_buf[layer_id].copy_(self.pin_routed, non_blocking=True)
            self.graphs_post[layer_id].replay()
        assert self.graph_final is not None
        self.graph_final.replay()
        torch.cuda.synchronize(self.device)
        state.seq_len = new_len
        self._steps += 1
        if self._steps % 64 == 0:
            model.rebalance_experts()
        return int(self.token_out.item())

    def close(self) -> None:
        self.graphs_pre.clear()
        self.graphs_post.clear()
        self.graph_final = None


@dataclass
class _VerifyStage:
    """One captured verify graph segment on a single device."""

    device: torch.device
    start: int
    end: int
    group_start: bool
    first_overall: bool
    last: bool
    graph: torch.cuda.CUDAGraph | None = None


class _Qwen4SpecRunner:
    """Speculative decoding runner (greedy) for MTP or DFlash2 draft heads."""

    def __init__(
        self,
        model: Qwen4ForCausalLM,
        state: Qwen4State,
        drafts: int,
        dflash2: bool = False,
    ) -> None:
        self.dflash2 = bool(dflash2)
        if self.dflash2:
            assert model.dflash2 is not None
            self.draft = model.dflash2
            self.mtp = None
            max_drafts = int(self.draft.config.num_draft_tokens)
            if drafts < 1 or drafts > max_drafts:
                raise ValueError(
                    f"DFlash2 draft count must be in [1, {max_drafts}], got {drafts}"
                )
            self.drafts = int(drafts)
            self.m = self.drafts + 1
            self.tap_cols = self.draft.config.num_taps * model.config.hidden_size
            self.mtp_state = None
        else:
            assert model.mtp is not None
            self.draft = None
            self.mtp = model.mtp
            self.drafts = int(drafts)
            self.m = self.drafts + 1
            self.tap_cols = 0
            self.mtp_state = self.mtp.new_layer_state(state.max_seq_len)
        self.model = model
        self.state = state
        self.dtype = model.dtype
        self.hc_hidden = model.config.hc_hidden_size
        self.layer_groups: list[tuple[torch.device, list[int]]] = []
        for layer_id, layer in enumerate(model.layers):
            if not self.layer_groups or self.layer_groups[-1][0] != layer.device:
                self.layer_groups.append((layer.device, []))
            self.layer_groups[-1][1].append(layer_id)
        self.devices = [device for device, _ in self.layer_groups]
        self.head_device = self.devices[-1]
        self.embed_device = model.embed_device
        self.draft_device = self.head_device
        self.device = self.head_device
        self.streams = {
            device: torch.cuda.Stream(device=device) for device in self.devices
        }
        self.draft_state = (
            self.draft.new_state(state.max_seq_len) if self.dflash2 else None
        )
        if self.dflash2:
            self.draft.ensure_position_capacity(state.max_seq_len + self.m)
            self.taps_buf = torch.zeros(
                self.m, self.tap_cols, dtype=self.dtype, device=self.draft_device
            )
            self.draft_ids = torch.full(
                (self.m,),
                self.draft.config.mask_token_id,
                dtype=torch.int64,
                device=self.draft_device,
            )
            self.draft_prefix = torch.zeros(1, dtype=torch.int64, device=self.draft_device)
            self.draft_tokens = torch.empty(
                self.drafts, dtype=torch.int64, device=self.draft_device
            )
            self.commit_pos = torch.zeros(1, dtype=torch.int64, device=self.draft_device)
            self.commit_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        else:
            self.taps_buf = None
        self.recorder = _VerifyRecorder(model, self.m)
        self.snap_gdn: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.snap_ple: dict[int, torch.Tensor] = {}
        for layer_id, layer in enumerate(model.layers):
            entry = state.layers[layer_id]
            if entry.gdn is not None:
                self.snap_gdn[layer_id] = (
                    torch.empty_like(entry.gdn.conv_state),
                    torch.empty_like(entry.gdn.recurrent),
                )
            if entry.ple is not None:
                self.snap_ple[layer_id] = torch.empty_like(entry.ple.conv_state)
        self.snap_history: dict[int, torch.Tensor] = {}

        self.ids_buf = torch.zeros(self.m, dtype=torch.int64, device=self.embed_device)
        self.emb_buf: torch.Tensor | None = None
        self.emb_pin: torch.Tensor | None = None
        self.draft_emb_buf: torch.Tensor | None = None
        self.draft_emb_pin: torch.Tensor | None = None
        if model.embed_on_host:
            self.emb_buf = torch.zeros(
                self.m, model.config.hidden_size, dtype=self.dtype, device=self.embed_device
            )
            self.emb_pin = torch.zeros(
                self.m, model.config.hidden_size, dtype=self.dtype, pin_memory=True
            )
            if self.dflash2:
                self.draft_emb_buf = torch.zeros(
                    self.m, model.config.hidden_size, dtype=self.dtype, device=self.draft_device
                )
                self.draft_emb_pin = torch.zeros(
                    self.m, model.config.hidden_size, dtype=self.dtype, pin_memory=True
                )
                mask_row = model.embed_tokens[self.draft.config.mask_token_id]
                self.draft_emb_pin.copy_(mask_row.unsqueeze(0).expand(self.m, -1))
                self.draft_emb_buf.copy_(self.draft_emb_pin)
        elif self.dflash2 and model.embed_tokens.device != self.draft_device:
            # The draft runs on the last device while embed_tokens stays on the
            # first device; stage the block embeddings through a small buffer.
            self.draft_emb_buf = torch.zeros(
                self.m, model.config.hidden_size, dtype=self.dtype, device=self.draft_device
            )
            mask_row = model.embed_tokens[self.draft.config.mask_token_id].to(self.draft_device)
            self.draft_emb_buf.copy_(mask_row.unsqueeze(0).expand(self.m, -1))
        # Target tap layers that live on another device than the draft head
        # write into a local staging buffer that is copied into taps_buf after
        # verification (cross-device copies are not captured in CUDA graphs).
        self.remote_taps: dict[torch.device, torch.Tensor] = {}
        self.remote_tap_map: dict[torch.device, list[tuple[int, int]]] = {}
        self._remote_tap_local: dict[int, int] = {}
        if self.dflash2:
            hidden = model.config.hidden_size
            for layer_id in sorted(model._tap_slots):
                device = model.layers[layer_id].device
                if device == self.draft_device:
                    continue
                pairs = self.remote_tap_map.setdefault(device, [])
                self._remote_tap_local[layer_id] = len(pairs)
                pairs.append((model._tap_slots[layer_id], len(pairs)))
            for device, pairs in self.remote_tap_map.items():
                self.remote_taps[device] = torch.zeros(
                    self.m, len(pairs) * hidden, dtype=self.dtype, device=device
                )
        self._pos_bufs = {
            device: torch.zeros(self.m, dtype=torch.int64, device=device) for device in self.devices
        }
        self._multi_seq_lens = {
            device: torch.zeros(self.m, dtype=torch.int32, device=device)
            for device in self.devices
        }
        self._arange_by_device = {
            device: torch.arange(self.m, dtype=torch.int64, device=device)
            for device in self.devices
        }
        self._arange_i32_by_device = {
            device: value.to(torch.int32)
            for device, value in self._arange_by_device.items()
        }
        first_device = self.devices[0]
        # Single-device aliases kept for tests and simple callers.
        self.pos_buf = self._pos_bufs[first_device]
        self.multi_seq_lens = self._multi_seq_lens[first_device]
        self._arange_m = self._arange_by_device[first_device]
        self._arange_m_i32 = self._arange_i32_by_device[first_device]
        self.logits_buf = torch.empty(
            self.m, model.config.vocab_size, dtype=self.dtype, device=self.head_device
        )
        self.pred_buf = torch.zeros(self.m, dtype=torch.int64, device=self.head_device)
        self.hidden_buf = torch.empty(
            self.m, self.hc_hidden, dtype=self.dtype, device=self.head_device
        )
        self.ple_buffers: dict[int, torch.Tensor] = {}
        for layer_id, layer in enumerate(model.layers):
            if layer.ple is not None:
                self.ple_buffers[layer_id] = torch.zeros(
                    self.m, layer.ple.ple_embed_dim, dtype=self.dtype, device=layer.device
                )
        # When the PLE table lives on the host, split the verify graph right
        # before the first PLE layer so the remaining tokens' host gather can
        # overlap with the preceding layers' GPU work.
        host_ple_layers = [
            layer_id
            for layer_id, layer in enumerate(model.layers)
            if layer.ple is not None and layer.ple.host_table is not None
        ]
        self._split_layer: int | None = (
            min(host_ple_layers) if host_ple_layers and min(host_ple_layers) > 0 else None
        )
        # One verify graph per device group, plus an extra split right before
        # the first host-PLE layer (host gather overlaps the preceding GPU work).
        self.stages: list[_VerifyStage] = []
        for group_index, (device, layer_ids) in enumerate(self.layer_groups):
            start, end = layer_ids[0], layer_ids[-1] + 1
            if self._split_layer is not None and start < self._split_layer < end:
                pieces = [(start, self._split_layer), (self._split_layer, end)]
            else:
                pieces = [(start, end)]
            for piece_index, (piece_start, piece_end) in enumerate(pieces):
                self.stages.append(
                    _VerifyStage(
                        device=device,
                        start=piece_start,
                        end=piece_end,
                        group_start=piece_index == 0,
                        first_overall=group_index == 0 and piece_index == 0,
                        last=group_index == len(self.layer_groups) - 1
                        and piece_index == len(pieces) - 1,
                    )
                )
        self.stage_bufs: list[torch.Tensor | None] = [
            None
            if stage.last
            else torch.zeros(self.m, self.hc_hidden, dtype=self.dtype, device=stage.device)
            for stage in self.stages
        ]
        self.hidden_in = {
            device: torch.zeros(self.m, self.hc_hidden, dtype=self.dtype, device=device)
            for device, _ in self.layer_groups[1:]
        }
        self._stage_events = [torch.cuda.Event() for _ in self.stages]
        self._draft_event = torch.cuda.Event()
        self._ple_fill_stage = 0
        if self._split_layer is not None:
            for index, stage in enumerate(self.stages):
                if stage.start == self._split_layer:
                    self._ple_fill_stage = index
                    break
        self.split_hidden_buf: torch.Tensor | None = (
            self.stage_bufs[0]
            if self._split_layer is not None and len(self.stages) > 1
            else None
        )
        self.draft_tok_in = torch.zeros(1, dtype=torch.int64, device=self.head_device)
        self.draft_hc_in = torch.zeros(1, self.hc_hidden, dtype=self.dtype, device=self.head_device)
        self.draft_pos = torch.zeros(1, dtype=torch.int64, device=self.head_device)
        self.draft_tok_out = torch.zeros(1, dtype=torch.int64, device=self.head_device)
        self.draft_hc_out = torch.zeros(1, self.hc_hidden, dtype=self.dtype, device=self.head_device)
        self.pending_hc = torch.zeros(1, self.hc_hidden, dtype=self.dtype, device=self.head_device)
        self.verify_graph: torch.cuda.CUDAGraph | None = None
        self.verify_pre_graph: torch.cuda.CUDAGraph | None = None
        self.verify_post_graph: torch.cuda.CUDAGraph | None = None
        self.draft_graph: torch.cuda.CUDAGraph | None = None
        self.rollback_graphs: dict[int, dict[torch.device, torch.cuda.CUDAGraph]] = {}
        self.stats = {
            "rounds": 0,
            "drafts": 0,
            "accepted": 0,
            "pos_accepted": [0] * self.drafts,
        }
        self._capture()

    @contextlib.contextmanager
    def _stream_ctx(self, device: torch.device):
        with torch.cuda.device(device), torch.cuda.stream(self.streams[device]):
            yield

    def _verify_embed(self, state_arg: Qwen4State) -> torch.Tensor:
        model = self.model
        if model.embed_on_host:
            assert self.emb_buf is not None
            hidden = self.emb_buf
        else:
            hidden = tinyops.embedding(model.embed_tokens, self.ids_buf)
        return hidden.repeat(1, model.config.hc_count)

    def _run_verify_layers(
        self,
        state_arg: Qwen4State,
        hidden: torch.Tensor,
        start: int,
        end: int,
        device: torch.device,
    ) -> torch.Tensor:
        model = self.model
        pos_buf = self._pos_bufs[device]
        multi_seq_lens = self._multi_seq_lens[device]
        for layer_id in range(start, end):
            layer = model.layers[layer_id]
            cos_sin = None
            if layer.layer_type != "linear_attention":
                cos_sin = model._cos_sin_caches[layer.device]
            tap_out = None
            tap_slot = -1
            if self.dflash2:
                slot = model._tap_slots.get(layer_id, -1)
                if slot >= 0:
                    if layer.device == self.draft_device:
                        tap_out, tap_slot = self.taps_buf, slot
                    else:
                        tap_out = self.remote_taps[layer.device]
                        tap_slot = self._remote_tap_local[layer_id]
            hidden = layer(
                hidden,
                pos_buf,
                cos_sin,
                None,
                state_arg.layers[layer_id],
                None,
                record=self.recorder,
                multi_seq_lens=multi_seq_lens,
                tap_out=tap_out,
                tap_slot=tap_slot,
            )
        return hidden

    def _run_verify_head(self, hidden: torch.Tensor) -> None:
        model = self.model
        self.hidden_buf.copy_(hidden)
        _, mixed = model.mixer.mix(hidden)
        logits = model.lm_head(mixed)
        self.logits_buf.copy_(logits)
        self.pred_buf.copy_(torch.argmax(logits, dim=-1).to(torch.int64))

    def _run_stage(self, stage_index: int, state_arg: Qwen4State) -> None:
        stage = self.stages[stage_index]
        self.recorder.begin()
        if stage.group_start:
            self._snapshot_gpu(state_arg, stage.device)
        if stage.first_overall:
            hidden = self._verify_embed(state_arg)
        elif stage.group_start:
            hidden = self.hidden_in[stage.device]
        else:
            previous = self.stage_bufs[stage_index - 1]
            assert previous is not None
            hidden = previous
        hidden = self._run_verify_layers(
            state_arg, hidden, stage.start, stage.end, stage.device
        )
        self.recorder.flush()
        if stage.last:
            self._run_verify_head(hidden)
        else:
            buffer = self.stage_bufs[stage_index]
            assert buffer is not None
            buffer.copy_(hidden)

    def _run_draft(self, mtp_state: _LayerState) -> None:
        token, hc = self.mtp.draft_step(
            self.model.embed_tokens,
            self.model.lm_head,
            self.draft_tok_in,
            self.draft_hc_in,
            self.draft_pos,
            mtp_state,
        )
        self.draft_tok_out.copy_(token)
        self.draft_hc_out.copy_(hc)

    def _capture(self) -> None:
        model, state = self.model, self.state
        for layer_id in self.ple_buffers:
            model.layers[layer_id].ple._graph_emb = self.ple_buffers[layer_id]
        scratch = model.new_state(max_seq_len=state.max_seq_len)
        scratch_mtp = self.mtp.new_layer_state(state.max_seq_len) if not self.dflash2 else None
        for st in (state, scratch):
            for entry in st.layers:
                if entry.attn is not None:
                    entry.attn.ensure_batch_table(self.m)
        for layer_id in self.ple_buffers:
            for keep in range(1, self.m):
                state.layers[layer_id].ple.get_multi(keep)
                scratch.layers[layer_id].ple.get_multi(keep)
            state.layers[layer_id].ple.get_multi(self.m)
            scratch.layers[layer_id].ple.get_multi(self.m)
        try:
            with self._stream_ctx(self.embed_device):
                self.ids_buf.fill_(0)
            for device in self.devices:
                with self._stream_ctx(device):
                    self._pos_bufs[device].copy_(self._arange_by_device[device])
                    self._multi_seq_lens[device].copy_(self._arange_i32_by_device[device] + 1)
            with self._stream_ctx(self.head_device):
                self.draft_tok_in.fill_(0)
                self.draft_hc_in.zero_()
                self.draft_pos.fill_(0)
                if not self.dflash2:
                    assert scratch_mtp is not None and self.mtp_state is not None
                    scratch_mtp.attn.seq_lens.fill_(1)
                    self.mtp_state.attn.seq_lens.fill_(1)
            for stage_index, stage in enumerate(self.stages):
                device = stage.device
                stream = self.streams[device]
                with torch.cuda.device(device):
                    stream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(stream):
                        for _ in range(1):
                            self._run_stage(stage_index, scratch)
                    torch.cuda.current_stream(device).wait_stream(stream)
                    torch.cuda.synchronize(device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        self._run_stage(stage_index, state)
                stage.graph = graph
            draft_device = self.draft_device
            draft_stream = self.streams[draft_device]
            draft_kwargs = (
                {"embed_buf": self.draft_emb_buf} if self.draft_emb_buf is not None else {}
            )
            draft_graph = torch.cuda.CUDAGraph()
            with torch.cuda.device(draft_device):
                draft_stream.wait_stream(torch.cuda.current_stream(draft_device))
                with torch.cuda.stream(draft_stream):
                    for _ in range(1):
                        if self.dflash2:
                            self.draft_prefix.fill_(1)
                            self.draft.forward_block(
                                self.draft_state,
                                model.embed_tokens,
                                model.lm_head,
                                self.draft_ids,
                                self.draft_prefix,
                                **draft_kwargs,
                            )
                            self.draft.commit_taps(
                                self.draft_state, self.taps_buf, self.commit_pos
                            )
                        else:
                            self._run_draft(scratch_mtp)
                torch.cuda.current_stream(draft_device).wait_stream(draft_stream)
                torch.cuda.synchronize(draft_device)
                if self.dflash2:
                    with torch.cuda.graph(draft_graph, stream=draft_stream):
                        tokens = self.draft.forward_block(
                            self.draft_state,
                            model.embed_tokens,
                            model.lm_head,
                            self.draft_ids,
                            self.draft_prefix,
                            **draft_kwargs,
                        )
                        self.draft_tokens.copy_(tokens)
                    self.commit_graphs.clear()
                    for keep in range(1, self.m + 1):
                        graph_commit = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph_commit, stream=draft_stream):
                            self.draft.commit_taps(
                                self.draft_state, self.taps_buf[:keep], self.commit_pos
                            )
                        self.commit_graphs[keep] = graph_commit
                else:
                    with torch.cuda.graph(draft_graph, stream=draft_stream):
                        self._run_draft(self.mtp_state)
            rollback_graphs: dict[int, dict[torch.device, torch.cuda.CUDAGraph]] = {}
            for keep in range(1, self.m):
                for layer_id in self.ple_buffers:
                    model.layers[layer_id].ple._graph_emb = self.ple_buffers[layer_id][:keep]
                graphs: dict[torch.device, torch.cuda.CUDAGraph] = {}
                for device in self.devices:
                    stream = self.streams[device]
                    with torch.cuda.device(device):
                        stream.wait_stream(torch.cuda.current_stream(device))
                        with torch.cuda.stream(stream):
                            for _ in range(1):
                                self._run_rollback_ops(
                                    keep,
                                    scratch,
                                    self.snap_gdn,
                                    self.snap_ple,
                                    self.recorder,
                                    device=device,
                                )
                        torch.cuda.current_stream(device).wait_stream(stream)
                        torch.cuda.synchronize(device)
                        graph_rb = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph_rb, stream=stream):
                            self._run_rollback_ops(
                                keep,
                                state,
                                self.snap_gdn,
                                self.snap_ple,
                                self.recorder,
                                device=device,
                            )
                    graphs[device] = graph_rb
                rollback_graphs[keep] = graphs
                for layer_id in self.ple_buffers:
                    model.layers[layer_id].ple._graph_emb = None
            self.draft_graph = draft_graph
            self.rollback_graphs = rollback_graphs
            if len(self.stages) == 1:
                self.verify_graph = self.stages[0].graph
                self.verify_pre_graph = None
                self.verify_post_graph = None
            else:
                self.verify_graph = None
                self.verify_pre_graph = self.stages[0].graph
                self.verify_post_graph = self.stages[-1].graph
        finally:
            for layer_id in self.ple_buffers:
                model.layers[layer_id].ple._graph_emb = None
            scratch = None

    def _snapshot_gpu(self, state: Qwen4State, device: torch.device | None = None) -> None:
        if self.snap_gdn:
            conv_dst: list[torch.Tensor] = []
            rec_dst: list[torch.Tensor] = []
            conv_src: list[torch.Tensor] = []
            rec_src: list[torch.Tensor] = []
            for layer_id, (conv_snap, rec_snap) in self.snap_gdn.items():
                if device is not None and conv_snap.device != device:
                    continue
                entry = state.layers[layer_id].gdn
                assert entry is not None
                conv_dst.append(conv_snap)
                rec_dst.append(rec_snap)
                conv_src.append(entry.conv_state)
                rec_src.append(entry.recurrent)
            if conv_dst:
                tinyops.batch_copy(conv_dst, conv_src)
                tinyops.batch_copy(rec_dst, rec_src)
        if self.snap_ple:
            ple_dst: list[torch.Tensor] = []
            ple_src: list[torch.Tensor] = []
            for layer_id, conv_snap in self.snap_ple.items():
                if device is not None and conv_snap.device != device:
                    continue
                entry = state.layers[layer_id].ple
                assert entry is not None
                ple_dst.append(conv_snap)
                ple_src.append(entry.conv_state)
            if ple_dst:
                tinyops.batch_copy(ple_dst, ple_src)

    def _snapshot_history(self) -> None:
        for layer_id in self.snap_ple:
            entry = self.state.layers[layer_id].ple
            assert entry is not None
            self.snap_history[layer_id] = entry.history.clone()

    def _snapshot(self) -> None:
        self._snapshot_gpu(self.state)
        self._snapshot_history()

    def _run_rollback_ops(
        self,
        keep: int,
        state: Qwen4State,
        snap_gdn: dict[int, tuple[torch.Tensor, torch.Tensor]],
        snap_ple: dict[int, torch.Tensor],
        recorder: _VerifyRecorder,
        device: torch.device | None = None,
    ) -> None:
        model = self.model
        gdn_entries: list[tuple[int, Qwen4GDN, _GDNState]] = []
        for layer_id in snap_gdn:
            if device is not None and model.layers[layer_id].device != device:
                continue
            gdn = model.layers[layer_id].linear_attn
            entry = state.layers[layer_id].gdn
            assert gdn is not None and entry is not None
            gdn_entries.append((layer_id, gdn, entry))
        if gdn_entries:
            tinyops.batch_copy(
                [entry.conv_state for _, _, entry in gdn_entries],
                [snap_gdn[layer_id][0] for layer_id, _, _ in gdn_entries],
            )
            tinyops.batch_copy(
                [entry.recurrent for _, _, entry in gdn_entries],
                [snap_gdn[layer_id][1] for layer_id, _, _ in gdn_entries],
            )
            keep_cols = gdn_entries[0][1].kernel_size - 1
            if keep >= keep_cols:
                torch._foreach_copy_(
                    [entry.conv_state[0] for _, _, entry in gdn_entries],
                    [
                        recorder.gdn[layer_id]["mixed"][keep - keep_cols : keep].transpose(0, 1)
                        for layer_id, _, _ in gdn_entries
                    ],
                )
            elif keep > 0:
                torch._foreach_copy_(
                    [entry.conv_state[0, :, : keep_cols - keep] for _, _, entry in gdn_entries],
                    [snap_gdn[layer_id][0][0, :, keep:] for layer_id, _, _ in gdn_entries],
                )
                torch._foreach_copy_(
                    [entry.conv_state[0, :, keep_cols - keep :] for _, _, entry in gdn_entries],
                    [
                        recorder.gdn[layer_id]["mixed"][:keep].transpose(0, 1)
                        for layer_id, _, _ in gdn_entries
                    ],
                )
            if keep > 0:
                for layer_id, gdn, entry in gdn_entries:
                    rec = recorder.gdn[layer_id]
                    tinyops.attention_gdn(
                        rec["q"][:, :keep],
                        rec["k"][:, :keep],
                        rec["v"][:, :keep],
                        rec["a"][:, :keep],
                        rec["b"][:, :keep],
                        gdn.A_log,
                        gdn.dt_bias,
                        use_qk_l2norm=True,
                        initial_state=entry.recurrent,
                    )
        for layer_id, conv_snap in snap_ple.items():
            if device is not None and model.layers[layer_id].device != device:
                continue
            ple = model.layers[layer_id].ple
            entry = state.layers[layer_id].ple
            assert ple is not None and entry is not None
            entry.conv_state.copy_(conv_snap)
            if keep > 0:
                ple.forward(recorder.ple[layer_id][:keep], self.ids_buf[:keep], entry)

    def _rollback(self, keep: int, ids_host: list[int]) -> None:
        state = self.state
        if keep < self.m:
            graphs = self.rollback_graphs.get(keep)
            if graphs:
                for device, graph_rb in graphs.items():
                    with self._stream_ctx(device):
                        graph_rb.replay()
            else:
                self._run_rollback_ops(
                    keep, state, self.snap_gdn, self.snap_ple, self.recorder
                )
            for layer_id in self.snap_ple:
                entry = state.layers[layer_id].ple
                assert entry is not None
                full = torch.cat(
                    [self.snap_history[layer_id], torch.tensor(ids_host[:keep], dtype=torch.int64)]
                )
                entry.history = full[-2:].clone()
        else:
            for layer_id in self.snap_ple:
                entry = state.layers[layer_id].ple
                assert entry is not None
                full = torch.cat(
                    [self.snap_history[layer_id], torch.tensor(ids_host, dtype=torch.int64)]
                )
                entry.history = full[-2:].clone()

    def prefill(self, prompt_ids: list[int]) -> int:
        ids = torch.tensor(prompt_ids, dtype=torch.int64)
        if self.dflash2:
            assert self.draft_state is not None
            old_len = self.state.seq_len
            n = len(prompt_ids)
            taps = torch.empty(n, self.tap_cols, dtype=self.dtype, device=self.draft_device)
            logits = self.model.forward(ids, self.state, tap_out=taps)
            self.draft.commit_taps(self.draft_state, taps, old_len)
            return int(torch.argmax(logits[-1]).item())
        logits, hidden = self.model.forward(ids, self.state, return_hidden=True)
        n = len(prompt_ids)
        if n > 1:
            tokens = torch.tensor(prompt_ids[1:], dtype=torch.int64, device=self.head_device)
            positions = torch.arange(0, n - 1, dtype=torch.int64, device=self.head_device)
            self.mtp.kv_only(
                self.model.embed_tokens,
                tokens,
                hidden[:-1].contiguous(),
                positions,
                self.mtp_state,
            )
        self.pending_hc.copy_(hidden[-1:].contiguous())
        return int(torch.argmax(logits[-1]).item())

    def _fill_ple_buffers(
        self, ids_host: list[int], anchor_gathers: dict[int, np.ndarray]
    ) -> None:
        state = self.state
        for layer_id, buffer in self.ple_buffers.items():
            ple = self.model.layers[layer_id].ple
            assert ple is not None
            hist = state.layers[layer_id].ple.history
            full = torch.cat([hist, torch.tensor(ids_host, dtype=torch.int64)])
            if ple.host_table is not None:
                rest = torch.stack(
                    [full[1 : self.m], full[2 : self.m + 1], full[3 : self.m + 2]], dim=-1
                ).contiguous()
                gathered = np.concatenate(
                    [anchor_gathers[layer_id], ple._host_gather(rest)], axis=0
                )
                with self._stream_ctx(buffer.device):
                    buffer.copy_(ple._to_device_embedding(gathered))
            else:
                contexts = torch.stack(
                    [full[0 : self.m], full[1 : self.m + 1], full[2 : self.m + 2]], dim=-1
                ).contiguous()
                with self._stream_ctx(buffer.device):
                    buffer.copy_(ple._embedding(contexts))

    def _round(self, anchor: int) -> tuple[int, list[list[int]], list[int], list[int]]:
        state = self.state
        old_pos = state.seq_len
        embed_device = self.embed_device
        draft_device = self.draft_device
        with self._stream_ctx(embed_device):
            self.ids_buf[0].fill_(anchor)
        if self.dflash2:
            assert self.draft_graph is not None
            with self._stream_ctx(draft_device):
                self.draft_ids[0].fill_(anchor)
                if self.draft_emb_buf is not None:
                    if self.draft_emb_pin is not None:
                        self.draft_emb_pin[0].copy_(self.model.embed_tokens[anchor])
                        self.draft_emb_buf[0].copy_(self.draft_emb_pin[0], non_blocking=True)
                    else:
                        self.draft_emb_buf[0].copy_(self.model.embed_tokens[anchor])
                self.draft_prefix.fill_(old_pos)
                self.draft_graph.replay()
                self._draft_event.record(self.streams[draft_device])
            with self._stream_ctx(embed_device):
                self.streams[embed_device].wait_event(self._draft_event)
                self.ids_buf[1 : 1 + self.drafts].copy_(self.draft_tokens)
        else:
            with self._stream_ctx(draft_device):
                self.draft_tok_in.fill_(anchor)
                self.draft_hc_in.copy_(self.pending_hc)
                start_cell = old_pos - 1
                for j in range(self.drafts):
                    cell = start_cell + j
                    self.draft_pos.fill_(cell)
                    self.mtp_state.attn.seq_lens.fill_(cell + 1)
                    assert self.draft_graph is not None
                    self.draft_graph.replay()
                    self.ids_buf[1 + j : 2 + j].copy_(self.draft_tok_out)
                    self.draft_tok_in.copy_(self.draft_tok_out)
                    self.draft_hc_in.copy_(self.draft_hc_out)
        # Overlap the anchor's PLE host gather with the draft graph's GPU time.
        anchor_gathers: dict[int, np.ndarray] = {}
        for layer_id in self.ple_buffers:
            ple = self.model.layers[layer_id].ple
            assert ple is not None
            if ple.host_table is not None:
                hist = state.layers[layer_id].ple.history
                ctx0 = torch.tensor(
                    [[int(hist[0]), int(hist[1]), int(anchor)]], dtype=torch.int64
                )
                anchor_gathers[layer_id] = ple._host_gather(ctx0)
        # Wait for the draft -> ids_buf copy before reading the ids on the host.
        self.streams[embed_device].synchronize()
        ids_host = self.ids_buf.cpu().tolist()
        if self.emb_buf is not None:
            assert self.emb_pin is not None
            ids_t = torch.tensor(ids_host, dtype=torch.int64)
            self.emb_pin.copy_(self.model.embed_tokens.index_select(0, ids_t))
            with self._stream_ctx(embed_device):
                self.emb_buf.copy_(self.emb_pin, non_blocking=True)
        self._snapshot_history()
        prev_event: torch.cuda.Event | None = None
        prev_buf: torch.Tensor | None = None
        last_stream: torch.cuda.Stream | None = None
        for stage_index, stage in enumerate(self.stages):
            if stage_index == self._ple_fill_stage:
                # When a pre-PLE graph was queued first, the remaining tokens'
                # PLE host gather overlaps its GPU work; the next graph follows.
                self._fill_ple_buffers(ids_host, anchor_gathers)
            device = stage.device
            stream = self.streams[device]
            with self._stream_ctx(device):
                if stage.group_start and stage_index > 0:
                    assert prev_event is not None and prev_buf is not None
                    stream.wait_event(prev_event)
                    self.hidden_in[device].copy_(prev_buf)
                self._pos_bufs[device].copy_(self._arange_by_device[device] + old_pos)
                self._multi_seq_lens[device].copy_(
                    self._arange_i32_by_device[device] + (old_pos + 1)
                )
                assert stage.graph is not None
                stage.graph.replay()
            if stage_index < len(self.stages) - 1:
                event = self._stage_events[stage_index]
                event.record(stream)
                prev_event = event
                prev_buf = self.stage_bufs[stage_index]
            last_stream = stream
        assert last_stream is not None
        last_stream.synchronize()
        if self.remote_taps:
            hidden = self.model.config.hidden_size
            with self._stream_ctx(draft_device):
                for device, pairs in self.remote_tap_map.items():
                    src = self.remote_taps[device]
                    for slot, local in pairs:
                        self.taps_buf[:, slot * hidden : (slot + 1) * hidden].copy_(
                            src[:, local * hidden : (local + 1) * hidden]
                        )
        vals = torch.stack([self.pred_buf.cpu(), self.ids_buf.cpu()], dim=1).tolist()
        accepted = 0
        for j in range(self.drafts):
            if vals[j][0] == vals[j + 1][1]:
                accepted += 1
            else:
                break
        next_tok = int(vals[accepted][0])
        self.stats["rounds"] += 1
        self.stats["drafts"] += self.drafts
        self.stats["accepted"] += accepted
        for j in range(accepted):
            self.stats["pos_accepted"][j] += 1
        emitted = [int(vals[j][1]) for j in range(1, accepted + 1)] + [next_tok]
        return old_pos, vals, emitted, ids_host

    def _commit(
        self,
        old_pos: int,
        keep: int,
        accepted: int,
        next_tok: int,
        ids_host: list[int],
        advance_mtp: bool,
    ) -> None:
        if keep < self.m:
            self._rollback(keep, ids_host[:keep])
        else:
            self._rollback(self.m, ids_host)
        self.state.seq_len = old_pos + keep
        for layer_id, layer in enumerate(self.model.layers):
            entry = self.state.layers[layer_id]
            if entry.attn is not None:
                with self._stream_ctx(layer.device):
                    entry.attn.seq_lens.fill_(old_pos + keep)
        if self.dflash2:
            # Every token kept in the main state also becomes draft context: its
            # target taps project into the draft KV cache at the same position.
            assert self.draft_state is not None and self.taps_buf is not None
            graph_commit = self.commit_graphs.get(keep)
            if graph_commit is not None:
                with self._stream_ctx(self.draft_device):
                    self.commit_pos.fill_(old_pos)
                    graph_commit.replay()
                self.draft_state.length = old_pos + keep
            else:
                self.draft.commit_taps(self.draft_state, self.taps_buf[:keep], old_pos)
        elif advance_mtp:
            # Accepted drafts replace the MTP-internal K/V with main-model hidden
            # states; the next anchor pairs with the last accepted main hidden.
            with self._stream_ctx(self.head_device):
                if accepted > 0:
                    tokens = self.ids_buf[1 : 1 + accepted]
                    hc_in = self.hidden_buf[:accepted].contiguous()
                    positions = torch.arange(
                        old_pos, old_pos + accepted, dtype=torch.int64, device=self.head_device
                    )
                    self.mtp.kv_only(
                        self.model.embed_tokens, tokens, hc_in, positions, self.mtp_state
                    )
                self.pending_hc.copy_(self.hidden_buf[accepted : accepted + 1].contiguous())
                self.draft_tok_in.fill_(next_tok)

    def _fallback_step(self, token: int) -> int:
        ids = torch.tensor([token], dtype=torch.int64)
        if self.dflash2:
            assert self.draft_state is not None
            old_len = self.state.seq_len
            taps = torch.empty(1, self.tap_cols, dtype=self.dtype, device=self.draft_device)
            logits = self.model.forward(ids, self.state, tap_out=taps)
            self.draft.commit_taps(self.draft_state, taps, old_len)
            return int(torch.argmax(logits[-1]).item())
        logits, _ = self.model.forward(ids, self.state, return_hidden=True)
        return int(torch.argmax(logits[-1]).item())

    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int,
        eos_token_ids: tuple[int, ...] | list[int],
    ) -> list[int]:
        eos = {int(t) for t in eos_token_ids}
        token = self.prefill(prompt_ids)
        generated: list[int] = []
        token_emitted = False
        while True:
            if not token_emitted:
                if token in eos or len(generated) >= max_new_tokens:
                    break
                generated.append(token)
            token_emitted = False
            if len(generated) >= max_new_tokens or self.state.seq_len + 1 > self.state.max_seq_len:
                break
            if self.state.seq_len + self.m > self.state.max_seq_len:
                token = self._fallback_step(token)
                continue
            old_pos, _, emitted, ids_host = self._round(token)
            accepted = len(emitted) - 1
            next_tok = emitted[-1]
            remaining = max_new_tokens - len(generated)
            limit = min(remaining, len(emitted))
            stop_eos = False
            a = limit
            for idx in range(limit):
                if emitted[idx] in eos:
                    a = idx
                    stop_eos = True
                    break
            generated.extend(emitted[:a])
            keep = a + 1 if stop_eos else a
            advance = (
                not stop_eos
                and a == len(emitted)
                and len(generated) < max_new_tokens
                and next_tok not in eos
            )
            self._commit(old_pos, keep, accepted, next_tok, ids_host, advance)
            if not advance:
                break
            token = next_tok
            token_emitted = True
        return generated

    def close(self) -> None:
        for stage in self.stages:
            stage.graph = None
        self.verify_graph = None
        self.verify_pre_graph = None
        self.verify_post_graph = None
        self.draft_graph = None
        self.rollback_graphs.clear()
        if self.dflash2:
            self.commit_graphs.clear()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


_HOT_EXPERTS_CACHE: dict[tuple[int, ...], list[list[int]] | None] = {}


def _load_hot_expert_rankings(config: Qwen4Config) -> list[list[int]] | None:
    """Per-layer expert popularity rankings for initial GPU cache seeding."""
    key = (
        config.num_hidden_layers,
        config.num_experts,
        config.hidden_size,
        config.moe_intermediate_size,
        config.num_experts_per_tok,
        config.vocab_size,
    )
    if key in _HOT_EXPERTS_CACHE:
        return _HOT_EXPERTS_CACHE[key]
    path = os.path.join(os.path.dirname(__file__), "qwen4_hot_experts.json")
    result: list[list[int]] | None = None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        meta = data.get("meta", {})
        expected = {
            "num_hidden_layers": config.num_hidden_layers,
            "num_experts": config.num_experts,
            "hidden_size": config.hidden_size,
            "moe_intermediate_size": config.moe_intermediate_size,
            "num_experts_per_tok": config.num_experts_per_tok,
            "vocab_size": config.vocab_size,
        }
        rankings = data.get("rankings")
        if (
            all(meta.get(k) == v for k, v in expected.items())
            and isinstance(rankings, list)
            and len(rankings) == config.num_hidden_layers
        ):
            valid = all(
                isinstance(row, list)
                and len(row) >= config.num_experts
                and sorted(int(x) for x in row[: config.num_experts]) == list(range(config.num_experts))
                for row in rankings
            )
            if valid:
                result = [[int(x) for x in row] for row in rankings]
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        result = None
    _HOT_EXPERTS_CACHE[key] = result
    return result


class Qwen4ForCausalLM(nn.Module):
    """Qwen4 text model (embeddings + decoder layers + mixer + lm_head)."""

    def __init__(
        self,
        config: Qwen4Config,
        dtype: torch.dtype = torch.bfloat16,
        devices: list[torch.device | str] | None = None,
        quantized: bool = False,
        gpu_experts: int | str | list[int] | tuple[int, ...] | None = None,
        expert_cache: bool = False,
        dense_quantized: bool | None = None,
        mtp: bool = False,
        dflash2_config: DFlash2Config | None = None,
        dflash2_quantized: bool = False,
        expert_spill: bool = False,
    ) -> None:
        super().__init__()
        if devices is None:
            devices = [torch.device("cpu")]
        self.config = config
        self.dtype = dtype
        self.quantized = quantized
        self.devices = [torch.device(d) for d in devices]
        if expert_cache and gpu_experts is None:
            gpu_experts = "auto"
        if gpu_experts is not None:
            mode = "GPU expert cache" if expert_cache else "hybrid CPU+GPU MoE"
            if not quantized:
                raise ValueError(f"{mode} (gpu_experts) requires quantized=True")
            if len(self.devices) != 1:
                raise ValueError(f"{mode} (gpu_experts) requires a single device")
        if dense_quantized is None:
            dense_quantized = bool(expert_cache and quantized)
        if dense_quantized and not quantized:
            raise ValueError("dense_quantized requires quantized=True")
        # Expert-cache mode stores the large dense linears as W8A8 int8 so more
        # device memory is left for GPU expert slots and dense bandwidth halves.
        self.dense_quantized = bool(dense_quantized)
        self.mtp_enabled = bool(mtp)
        if mtp:
            if not quantized:
                raise ValueError("MTP draft head requires quantized=True")
            if len(self.devices) != 1:
                raise ValueError("MTP draft head requires a single device")
            if config.mtp_num_hidden_layers != 1:
                raise ValueError(
                    f"MTP draft head requires config mtp.num_hidden_layers == 1, "
                    f"got {config.mtp_num_hidden_layers}"
                )
        if dflash2_config is not None:
            if not quantized:
                raise ValueError("DFlash2 draft model requires quantized=True")
            if mtp:
                raise ValueError("MTP and DFlash2 draft heads cannot be enabled together")
            if dflash2_config.hidden_size != config.hidden_size:
                raise ValueError("DFlash2 hidden_size must match the target model")
            if dflash2_config.vocab_size != config.vocab_size:
                raise ValueError("DFlash2 vocab_size must match the target model")
            if dflash2_config.mask_token_id >= config.vocab_size:
                raise ValueError("DFlash2 mask_token_id out of target vocab range")
        self._decode_graph: _Qwen4DecodeGraph | None = None
        self._spec_runner: _Qwen4SpecRunner | None = None
        offload_embed = bool(
            expert_cache
            and quantized
            and dflash2_config is not None
            and self.devices[0].type == "cuda"
        )
        layer_devices = self._plan_layer_devices()
        extra_fixed = 0
        if mtp:
            extra_fixed = self._mtp_weight_bytes() + (256 << 20)
        elif dflash2_config is not None:
            if dflash2_quantized:
                extra_fixed = dflash2_config.weight_bytes_quantized() + (256 << 20)
            else:
                elem = torch.finfo(self.dtype).bits // 8
                extra_fixed = dflash2_config.weight_bytes(elem) + (512 << 20)
        if gpu_experts is None:
            gpu_slots_per_layer: list[int | None] = [None] * config.num_hidden_layers
        elif isinstance(gpu_experts, str):
            if gpu_experts != "auto":
                raise ValueError(f"gpu_experts must be an int, 'auto' or None, got {gpu_experts!r}")
            gpu_slots_per_layer = self._auto_gpu_experts(
                layer_devices,
                expert_cache=expert_cache,
                dense_quantized=self.dense_quantized,
                extra_fixed=extra_fixed,
                embed_on_host=offload_embed,
            )
        elif isinstance(gpu_experts, (list, tuple)):
            if len(gpu_experts) != config.num_hidden_layers:
                raise ValueError(
                    f"gpu_experts list length {len(gpu_experts)} != num_hidden_layers "
                    f"{config.num_hidden_layers}"
                )
            gpu_slots_per_layer = []
            for slots in gpu_experts:
                slots = int(slots)
                if slots < 0:
                    raise ValueError(f"gpu_experts must be >= 0, got {slots}")
                gpu_slots_per_layer.append(None if slots >= config.num_experts else slots)
        else:
            slots = int(gpu_experts)
            if slots < 0:
                raise ValueError(f"gpu_experts must be >= 0, got {slots}")
            if slots >= config.num_experts:
                gpu_slots_per_layer = [None] * config.num_hidden_layers
            else:
                gpu_slots_per_layer = [slots] * config.num_hidden_layers
        self.gpu_experts = gpu_slots_per_layer
        self.expert_cache_moe = bool(
            expert_cache and any(slots is not None for slots in gpu_slots_per_layer)
        )
        self.hybrid_moe = bool(
            not expert_cache and any(slots is not None for slots in gpu_slots_per_layer)
        )
        if (mtp or dflash2_config is not None) and self.hybrid_moe:
            raise ValueError("Speculative draft heads are not supported with hybrid CPU+GPU MoE")
        # DFlash2 expert-cache mode keeps the embedding table in host RAM and
        # feeds graph-captured paths from a small per-step staging buffer, so
        # the freed ~1 GiB of device memory buys ~16 more expert cache slots.
        self.embed_on_host = bool(offload_embed and self.expert_cache_moe)
        self.embed_tokens = nn.Parameter(
            torch.empty(
                config.vocab_size,
                config.hidden_size,
                dtype=dtype,
                device=torch.device("cpu") if self.embed_on_host else self.devices[0],
            ),
            requires_grad=False,
        )
        self.embed_device = self.devices[0] if self.embed_on_host else self.embed_tokens.device
        self._hybrid_steps = 0
        ple_map = config.ple_layer_map
        hot_rankings = _load_hot_expert_rankings(config) if self.expert_cache_moe else None
        self.layers = nn.ModuleList(
            [
                Qwen4DecoderLayer(
                    config,
                    layer_id,
                    dtype,
                    layer_devices[layer_id],
                    quantized=quantized,
                    ple_layer_index=ple_map.get(layer_id),
                    gpu_slots=gpu_slots_per_layer[layer_id],
                    expert_cache=expert_cache,
                    dense_quantized=self.dense_quantized,
                    hot_experts=hot_rankings[layer_id] if hot_rankings is not None else None,
                    expert_spill=expert_spill,
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )
        last_device = self.devices[-1]
        self.mixer = Qwen4HyperConnection(
            config, dtype, last_device, use_combine=False, quantized=self.dense_quantized
        )
        # lm_head stays in bf16 in the W4A8 checkpoint; expert-cache mode quantizes it on load.
        self.lm_head = Qwen4Linear(
            config.hidden_size, config.vocab_size, dtype, last_device, self.dense_quantized
        )
        if len(self.devices) != 1 or self.devices[0].type != "cuda":
            for layer in self.layers:
                layer.mlp.experts._disable_spill()
        self.mtp = Qwen4MTP(config, dtype, last_device) if mtp else None
        self.dflash2 = (
            DFlash2Model(dflash2_config, dtype, last_device, quantized=dflash2_quantized)
            if dflash2_config is not None
            else None
        )
        # Target tap layer L is captured as the attention mix input of layer L + 1.
        self._tap_slots: dict[int, int] = {}
        if dflash2_config is not None:
            for slot, target_layer in enumerate(dflash2_config.target_layer_ids):
                capture_layer = target_layer + 1
                if capture_layer < 0 or capture_layer >= config.num_hidden_layers:
                    raise ValueError(
                        f"DFlash2 target layer {target_layer} cannot be captured on a "
                        f"{config.num_hidden_layers}-layer target"
                    )
                if capture_layer in self._tap_slots:
                    raise ValueError(f"duplicate DFlash2 target layer {target_layer}")
                self._tap_slots[capture_layer] = slot
        self._rotaries: dict[torch.device, RotaryEmbedding] = {}
        # Combined fp32 [cos(rot/2) | sin(rot/2)] cache per device for the fused
        # QK-norm + RoPE op, prebuilt up to the dense-attention limit so the
        # decode path never queries the max position on the host.
        self._cos_sin_caches: dict[torch.device, torch.Tensor] = {}
        half = config.rotary_dim // 2
        for device in self.devices:
            if device not in self._rotaries:
                rotary = RotaryEmbedding(
                    config.rotary_dim, config.rope_theta, config.max_position_embeddings, device=device
                )
                rotary.ensure_capacity(config.max_dense_tokens)
                self._rotaries[device] = rotary
                self._cos_sin_caches[device] = torch.cat(
                    [rotary.cos_cache[:, :half], rotary.sin_cache[:, :half]], dim=-1
                ).contiguous()

    # -- device planning ---------------------------------------------------

    def _expert_bytes(self) -> int:
        config = self.config
        hidden = config.hidden_size
        inter = config.moe_intermediate_size
        params = config.num_experts * (2 * inter * hidden + hidden * inter)
        if self.quantized:
            return params // 2 + config.num_experts * (2 * inter + hidden) * 4
        elem = torch.finfo(self.dtype).bits // 8
        return params * elem

    def _layer_other_bytes(self, layer_id: int) -> int:
        config = self.config
        hidden = config.hidden_size
        hc_hidden = config.hc_hidden_size
        elem = torch.finfo(self.dtype).bits // 8
        total = 0
        total += 3 * config.shared_expert_intermediate_size * hidden * elem  # bf16 shared expert
        total += config.num_experts * hidden * elem  # bf16 router
        total += 2 * (hc_hidden + 2 * config.hc_lowrank * hc_hidden + config.hc_count * hc_hidden) * elem
        if config.layer_types[layer_id] == "linear_attention":
            total += (
                config.gdn_conv_dim * hidden + config.gdn_value_dim * hidden + hidden * config.gdn_value_dim
            ) * elem
        else:
            q_bytes = config.num_attention_heads * config.head_dim * 2 * hidden
            kv_bytes = 2 * config.num_key_value_heads * config.head_dim * hidden
            o_bytes = config.num_attention_heads * config.head_dim * hidden * elem
            if self.quantized:
                total += q_bytes + kv_bytes  # int8 W8A8 q/k/v
                total += 2 * (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim * 4
            else:
                total += (q_bytes + kv_bytes) * elem
            total += o_bytes  # bf16 o_proj
        if layer_id in config.ple_layer_map:
            total += (hc_hidden * config.ple_embed_dim + hidden * config.ple_embed_dim) * elem
        return total

    def _layer_weight_bytes(self, layer_id: int) -> int:
        return self._expert_bytes() + self._layer_other_bytes(layer_id)

    def _quantizable_dense_bytes(self) -> int:
        """Bytes of bf16 dense linears that the expert-cache path converts to W8A8."""
        config = self.config
        hidden = config.hidden_size
        hc_hidden = config.hc_hidden_size
        elem = torch.finfo(self.dtype).bits // 8
        total = config.vocab_size * config.hidden_size * elem  # lm_head
        for layer_id in range(config.num_hidden_layers):
            if config.layer_types[layer_id] == "linear_attention":
                total += (
                    config.gdn_conv_dim * hidden
                    + config.gdn_value_dim * hidden
                    + hidden * config.gdn_value_dim
                ) * elem
            else:
                total += config.num_attention_heads * config.head_dim * hidden * elem  # o_proj
            total += (
                2 * config.shared_expert_intermediate_size * hidden
                + hidden * config.shared_expert_intermediate_size
            ) * elem
            if layer_id in config.ple_layer_map:
                total += (hc_hidden * config.ple_embed_dim + hidden * config.ple_embed_dim) * elem
        return total

    def quantize_dense_weights(self) -> int:
        """Convert selected bf16 dense linears to W8A8 int8 (halves their bandwidth)."""
        suffixes = (
            ".self_attn.o_proj",
            ".linear_attn.out_proj",
            ".linear_attn.in_proj_qkvz",
            ".mlp.shared_gate_up",
            ".mlp.shared_down",
            ".ple.key_proj",
            ".ple.value_proj",
        )
        converted = 0
        for name, module in self.named_modules():
            if not isinstance(module, Qwen4Linear) or module.weight is None:
                continue
            if name == "lm_head" or name.endswith(suffixes):
                module.convert_to_w8a8()
                converted += 1
        return converted

    def _mtp_weight_bytes(self) -> int:
        """Approximate device memory of the MTP draft head (quantized dense + int4 experts)."""
        config = self.config
        hidden = config.hidden_size
        inter = config.moe_intermediate_size
        shared = config.shared_expert_intermediate_size
        hc_hidden = config.hc_hidden_size
        elem = torch.finfo(self.dtype).bits // 8
        q_dim = config.num_attention_heads * config.head_dim
        kv_dim = config.num_key_value_heads * config.head_dim
        total = 2 * hidden * hidden  # fc_embedding + fc_hidden (W8A8 int8)
        total += (2 * hidden + hc_hidden) * elem  # pre norms
        total += q_dim * 2 * hidden + 2 * kv_dim * hidden + q_dim * hidden  # attention W8A8
        total += 2 * (q_dim + 2 * kv_dim) * 4  # attention scales
        total += 2 * (config.num_attention_heads + config.num_key_value_heads) * config.head_dim * elem
        total += 3 * shared * hidden  # shared expert W8A8
        total += config.num_experts * hidden * elem + 2 * hidden * elem  # router + shared gate
        total += 3 * (hc_hidden + 2 * config.hc_lowrank * hc_hidden + config.hc_count * hc_hidden) * elem
        expert_params = config.num_experts * (2 * inter * hidden + hidden * inter)
        total += expert_params // 2 + config.num_experts * (2 * inter + hidden) * 4
        return total

    def _auto_gpu_experts(
        self,
        layer_devices: list[torch.device],
        expert_cache: bool = False,
        dense_quantized: bool = False,
        extra_fixed: int = 0,
        embed_on_host: bool = False,
    ) -> list[int | None]:
        """Fit as many GPU-resident expert slots per layer as the device memory allows."""
        config = self.config
        num_layers = config.num_hidden_layers
        device = layer_devices[0]
        if device.type != "cuda":
            return [None] * num_layers
        total = int(torch.cuda.get_device_properties(device).total_memory)
        elem = torch.finfo(self.dtype).bits // 8
        hc_hidden = config.hc_hidden_size
        fixed = 2 << 30  # CUDA context, activations and workspace headroom
        vocab_bytes = config.vocab_size * config.hidden_size * elem
        fixed += vocab_bytes * (1 if embed_on_host else 2)  # embed_tokens + lm_head
        fixed += (hc_hidden + 2 * config.hc_lowrank * hc_hidden) * elem  # mixer (no combine)
        fixed += sum(self._layer_other_bytes(layer_id) for layer_id in range(num_layers))
        if dense_quantized:
            fixed -= self._quantizable_dense_bytes() // 2  # dense W8A8 conversion
        fixed += int(extra_fixed)
        budget = max(0, total - fixed)
        hidden = config.hidden_size
        inter = config.moe_intermediate_size
        slot_bytes = (
            hidden * (2 * inter // 8) * 4
            + 2 * inter * 4
            + (2 * inter // 8) * 4
            + inter * (hidden // 8) * 4
            + hidden * 4
            + (hidden // 8) * 4
        )
        # CPU hybrid reserves one dummy slot per layer for cold assignments.
        slots = int(budget // (num_layers * slot_bytes)) - (0 if expert_cache else 1)
        slots = max(0, min(config.num_experts - 1, slots))
        if expert_cache and slots < config.num_experts_per_tok:
            raise ValueError(
                f"auto GPU expert cache fits only {slots} slots per layer, need at least "
                f"{config.num_experts_per_tok}"
            )
        return [slots] * num_layers

    def _plan_layer_devices(self) -> list[torch.device]:
        num_layers = self.config.num_hidden_layers
        num_devices = len(self.devices)
        if num_devices == 1:
            return [self.devices[0]] * num_layers
        layer_bytes = [self._layer_weight_bytes(i) for i in range(num_layers)]
        elem = torch.finfo(self.dtype).bits // 8
        embed_bytes = self.config.vocab_size * self.config.hidden_size * elem
        head_bytes = self.config.vocab_size * self.config.hidden_size * elem  # bf16 lm_head
        caps = []
        for device in self.devices:
            if device.type == "cuda":
                caps.append(int(torch.cuda.get_device_properties(device).total_memory))
            else:
                caps.append(64 << 30)
        reserve = 2 << 30
        if num_devices == 2:
            prefix = [0]
            for value in layer_bytes:
                prefix.append(prefix[-1] + value)
            best_split, best_ratio = None, None
            for split in range(1, num_layers):
                mem0 = embed_bytes + prefix[split]
                mem1 = head_bytes + prefix[num_layers] - prefix[split]
                ratio = max(mem0 / max(1, caps[0] - reserve), mem1 / max(1, caps[1] - reserve))
                if best_ratio is None or ratio < best_ratio:
                    best_split, best_ratio = split, ratio
            if best_split is None or best_ratio > 1.0:
                raise MemoryError("Qwen4 weights do not fit on the given devices")
            return [self.devices[0]] * best_split + [self.devices[1]] * (num_layers - best_split)
        # General case: greedy fill in order.
        assignments: list[torch.device] = []
        device_idx = 0
        used = embed_bytes
        for layer_id in range(num_layers):
            need = layer_bytes[layer_id]
            budget = caps[device_idx] - reserve
            if used + need > budget and device_idx < num_devices - 1:
                device_idx += 1
                used = head_bytes if device_idx == num_devices - 1 else 0
            if used + need > caps[device_idx] - reserve:
                raise MemoryError(f"Qwen4 layer {layer_id} does not fit on {self.devices[device_idx]}")
            used += need
            assignments.append(self.devices[device_idx])
        return assignments

    # -- forward / generation ---------------------------------------------

    def new_state(self, max_seq_len: int | None = None, block_size: int = 64) -> Qwen4State:
        return Qwen4State(self, max_seq_len=max_seq_len, block_size=block_size)

    def _prepare_mhc_quant(self) -> None:
        """Quantize mHC mix weights to int8 (dense-quantized models) before first use."""
        if not self.dense_quantized:
            return
        for layer in self.layers:
            layer.attn_hc._ensure_int8()
            layer.mlp_hc._ensure_int8()
        self.mixer._ensure_int8()
        if self.mtp is not None:
            self.mtp.layer.attn_hc._ensure_int8()
            self.mtp.layer.mlp_hc._ensure_int8()
            self.mtp.head_hc._ensure_int8()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        state: Qwen4State | None = None,
        *,
        logits_to_keep: int | None = None,
        return_hidden: bool = False,
        record: object | None = None,
        multi_seq_lens: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        tap_out: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run ``input_ids`` (``(T,)`` or ``(1, T)``) and return logits ``(T or keep, vocab)``."""
        self._prepare_mhc_quant()
        if state is None:
            state = self.new_state()
        if input_ids.dim() == 2 and input_ids.shape[0] == 1:
            input_ids = input_ids[0]
        if input_ids.dim() != 1:
            raise ValueError("Qwen4ForCausalLM supports a single sequence: input_ids shape (T,) or (1, T)")
        num_tokens = input_ids.shape[0]
        if num_tokens == 0:
            raise ValueError("input_ids must not be empty")
        if state.seq_len + num_tokens > state.max_seq_len:
            raise ValueError(
                f"sequence length {state.seq_len + num_tokens} exceeds the dense-attention limit "
                f"{state.max_seq_len} (QSA sparse indexer path not implemented)"
            )
        embed_device = self.embed_device
        ids_cpu = input_ids if input_ids.device.type == "cpu" else input_ids.cpu()
        if positions is None:
            positions = torch.arange(
                state.seq_len, state.seq_len + num_tokens, dtype=torch.int64, device=embed_device
            )
        new_seq_len = state.seq_len + num_tokens
        if self.embed_on_host:
            hidden = self.embed_tokens.index_select(0, ids_cpu).to(device=embed_device)
        else:
            ids = ids_cpu.to(device=embed_device, dtype=torch.int64)
            hidden = tinyops.embedding(self.embed_tokens, ids)
        hidden = hidden.repeat(1, self.config.hc_count)
        positions_by_device: dict[torch.device, torch.Tensor] = {}
        for layer_id, layer in enumerate(self.layers):
            device = layer.device
            if hidden.device != device:
                hidden = hidden.to(device)
            positions_dev = positions_by_device.get(device)
            if positions_dev is None:
                positions_dev = positions if device == embed_device else positions.to(device)
                positions_by_device[device] = positions_dev
            cos_sin_cache = None
            if layer.layer_type != "linear_attention":
                cos_sin_cache = self._cos_sin_caches[device]
            hidden = layer(
                hidden,
                positions_dev,
                cos_sin_cache,
                ids_cpu,
                state.layers[layer_id],
                new_seq_len,
                record=record,
                multi_seq_lens=multi_seq_lens,
                tap_out=tap_out,
                tap_slot=self._tap_slots.get(layer_id, -1) if tap_out is not None else -1,
            )
        raw_hidden = hidden
        last_device = self.devices[-1]
        if hidden.device != last_device:
            hidden = hidden.to(last_device)
        _, mixed = self.mixer.mix(hidden)
        if logits_to_keep is not None:
            mixed = mixed[-logits_to_keep:]
        logits = self.lm_head(mixed)
        state.seq_len += num_tokens
        self._maybe_rebalance(num_tokens)
        if return_hidden:
            return logits, raw_hidden
        return logits

    def rebalance_experts(self) -> int:
        """Refresh the GPU-resident hot-expert sets from accumulated routing hits."""
        if not self.hybrid_moe:
            return 0
        changed = 0
        for layer in self.layers:
            if layer.mlp.experts.rebalance():
                changed += 1
        return changed

    def _maybe_rebalance(self, num_tokens: int) -> None:
        if not self.hybrid_moe:
            return
        self._hybrid_steps += 1
        if num_tokens > 1 or self._hybrid_steps % 64 == 0:
            self.rebalance_experts()

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor | list[int],
        *,
        max_new_tokens: int = 64,
        eos_token_ids: tuple[int, ...] | list[int] = (),
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int | None = None,
        state: Qwen4State | None = None,
        mtp_steps: int = 0,
        dflash2: bool = False,
        dflash2_drafts: int | None = None,
    ) -> list[int]:
        """Greedy / sampled generation for one prompt sequence."""
        self._prepare_mhc_quant()
        if state is None:
            state = self.new_state()
        ids = torch.as_tensor(input_ids, dtype=torch.int64).reshape(-1)
        if dflash2 and self.dflash2 is not None and temperature <= 0.0:
            runner = self._get_spec_runner(
                state, 0, dflash2=True, dflash2_drafts=dflash2_drafts
            )
            if runner is not None:
                return runner.generate(
                    [int(t) for t in ids.tolist()],
                    max_new_tokens=max_new_tokens,
                    eos_token_ids=eos_token_ids,
                )
        if mtp_steps > 0 and self.mtp is not None and temperature <= 0.0:
            runner = self._get_spec_runner(state, int(mtp_steps))
            if runner is not None:
                return runner.generate(
                    [int(t) for t in ids.tolist()],
                    max_new_tokens=max_new_tokens,
                    eos_token_ids=eos_token_ids,
                )
        eos = {int(t) for t in eos_token_ids}
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(seed))
        logits = self.forward(ids, state, logits_to_keep=1)[-1]
        generated: list[int] = []
        if temperature <= 0.0:
            token = int(torch.argmax(logits).item())
            decode_graph = self._get_decode_graph(state)
            if decode_graph is not None:
                while True:
                    if token in eos:
                        break
                    generated.append(token)
                    if len(generated) >= max_new_tokens or state.seq_len + 1 > state.max_seq_len:
                        break
                    token = decode_graph.step(token)
                return generated
            for _ in range(max_new_tokens):
                if token in eos:
                    break
                generated.append(token)
                if len(generated) >= max_new_tokens or state.seq_len + 1 > state.max_seq_len:
                    break
                next_id = torch.tensor([token], dtype=torch.int64)
                logits = self.forward(next_id, state, logits_to_keep=1)[-1]
                token = int(torch.argmax(logits).item())
            return generated
        for _ in range(max_new_tokens):
            token = _sample_token(logits, temperature, top_k, top_p, generator)
            if token in eos:
                break
            generated.append(token)
            if len(generated) >= max_new_tokens or state.seq_len + 1 > state.max_seq_len:
                break
            next_id = torch.tensor([token], dtype=torch.int64)
            logits = self.forward(next_id, state, logits_to_keep=1)[-1]
        return generated

    def _get_spec_runner(
        self,
        state: Qwen4State,
        mtp_steps: int,
        dflash2: bool = False,
        dflash2_drafts: int | None = None,
    ) -> _Qwen4SpecRunner | None:
        if dflash2:
            if self.dflash2 is None or self.hybrid_moe:
                return None
            self._prepare_mhc_quant()
            if not self.devices or not all(device.type == "cuda" for device in self.devices):
                return None
            max_drafts = self.dflash2.config.num_draft_tokens
            if dflash2_drafts is None:
                drafts = min(3, max_drafts)
            else:
                try:
                    drafts = int(dflash2_drafts)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"dflash2_drafts must be an int or None, got {dflash2_drafts!r}"
                    ) from exc
            if drafts < 1 or drafts > max_drafts:
                raise ValueError(
                    f"DFlash2 draft count must be in [1, {max_drafts}], got {drafts}"
                )
            m = drafts + 1
            if state.max_seq_len < m:
                return None
            runner = self._spec_runner
            if (
                runner is not None
                and runner.state is state
                and runner.dflash2
                and runner.m == m
            ):
                return runner
            if runner is not None:
                runner.close()
            if state.seq_len != 0:
                return None
            runner = _Qwen4SpecRunner(self, state, drafts, dflash2=True)
            self._spec_runner = runner
            return runner
        if self.mtp is None or self.hybrid_moe:
            return None
        self._prepare_mhc_quant()
        if len(self.devices) != 1 or self.devices[0].type != "cuda":
            return None
        if state.seq_len != 0 or mtp_steps < 1:
            return None
        if state.max_seq_len < mtp_steps + 2:
            return None
        runner = self._spec_runner
        if runner is not None and runner.state is state and runner.drafts == mtp_steps:
            return runner
        if runner is not None:
            runner.close()
        runner = _Qwen4SpecRunner(self, state, mtp_steps)
        self._spec_runner = runner
        return runner

    def _get_decode_graph(
        self, state: Qwen4State
    ) -> _Qwen4DecodeGraph | _Qwen4HybridDecodeGraph | None:
        if state.seq_len >= state.max_seq_len:
            return None
        if not all(device.type == "cuda" for device in self.devices):
            return None
        self._prepare_mhc_quant()
        graph = self._decode_graph
        if graph is not None and graph.state is state:
            return graph
        if graph is not None:
            graph.close()
        if self.hybrid_moe:
            graph = _Qwen4HybridDecodeGraph(self, state)
        else:
            graph = _Qwen4DecodeGraph(self, state)
        self._decode_graph = graph
        return graph

    # -- weight loading: float (tiny HF models) ----------------------------

    def _load_hc_float(self, module: Qwen4HyperConnection, suffix: str, tensor: torch.Tensor) -> None:
        if suffix == "hc_norm.weight":
            module.hc_norm_weight.data.copy_(tensor.to(module.hc_norm_weight.device, module.hc_norm_weight.dtype))
        elif suffix == "input_mix_weight_down.weight":
            module.input_mix_weight_down.data.copy_(
                tensor.to(module.input_mix_weight_down.device, module.input_mix_weight_down.dtype)
            )
        elif suffix == "input_mix_weight_up.weight":
            module.input_mix_weight_up.data.copy_(
                tensor.to(module.input_mix_weight_up.device, module.input_mix_weight_up.dtype)
            )
        elif suffix == "block_inject_weight.weight" and module.block_inject_weight is not None:
            module.block_inject_weight.data.copy_(
                tensor.to(module.block_inject_weight.device, module.block_inject_weight.dtype)
            )
        else:
            raise KeyError(f"unexpected hyper-connection weight: {suffix}")

    def _load_ple_shared(self, ple: Qwen4PLE, suffix: str, tensor: torch.Tensor) -> bool:
        """Load the checkpoint tensors shared by both formats; returns False if unknown."""
        if suffix == "key_proj.weight":
            ple.key_proj.load_weight(tensor)
        elif suffix == "value_proj.weight":
            ple.value_proj.load_weight(tensor)
        elif suffix == "norm_key.weight":
            ple.norm_key_weight.data.copy_(tensor.to(ple.norm_key_weight.device, ple.norm_key_weight.dtype))
        elif suffix == "norm_query.weight":
            ple.norm_query_weight.data.copy_(
                tensor.to(ple.norm_query_weight.device, ple.norm_query_weight.dtype)
            )
        elif suffix == "norm_conv.weight":
            ple.norm_conv_weight.data.copy_(tensor.to(ple.norm_conv_weight.device, ple.norm_conv_weight.dtype))
        elif suffix == "conv1d.weight":
            ple.conv1d_weight.data.copy_(tensor.to(ple.conv1d_weight.device, ple.conv1d_weight.dtype))
        elif suffix == "ple_embedding.layer_multipliers":
            if not torch.equal(tensor.to(torch.int64).cpu(), ple.multipliers.cpu()):
                raise ValueError("PLE layer_multipliers do not match the computed hash parameters")
        elif suffix == "ple_embedding.ngram_heads_vocab_sizes":
            if not torch.equal(tensor.to(torch.int64).cpu(), ple.vocab_sizes.cpu()):
                raise ValueError("PLE ngram_heads_vocab_sizes do not match the computed head vocab")
        elif suffix == "ple_embedding.ngram_heads_offsets":
            if not torch.equal(tensor.to(torch.int64).cpu(), ple.offsets.cpu()):
                raise ValueError("PLE ngram_heads_offsets do not match the computed head offsets")
        else:
            return False
        return True

    @torch.no_grad()
    def load_float_state_dict(self, state_dict: dict[str, torch.Tensor]) -> set[str]:
        """Load an unquantized HF ``Qwen4ExpForCausalLM`` state dict (tiny parity models)."""
        loaded: set[str] = set()
        for raw_name, tensor in state_dict.items():
            name = raw_name
            if name.startswith("model.language_model."):
                name = name[len("model.language_model.") :]
            elif name.startswith("model."):
                name = name[len("model.") :]
            if name.startswith("embed_tokens."):
                self.embed_tokens.data.copy_(
                    tensor.to(self.embed_tokens.device, self.embed_tokens.dtype)
                )
            elif name.startswith("layers."):
                parts = name.split(".")
                layer_id = int(parts[1])
                self._load_layer_float(self.layers[layer_id], ".".join(parts[2:]), tensor)
            elif name.startswith("hyper_connection_mixer."):
                self._load_hc_float(self.mixer, name[len("hyper_connection_mixer.") :], tensor)
            elif name.startswith("rotary_emb."):
                continue
            elif name == "lm_head.weight":
                self.lm_head.load_weight(tensor)
            else:
                raise KeyError(f"unexpected Qwen4 float weight: {raw_name}")
            loaded.add(raw_name)
        return loaded

    def _load_layer_float(self, layer: Qwen4DecoderLayer, suffix: str, tensor: torch.Tensor) -> None:
        if suffix.startswith("linear_attn."):
            gdn = layer.linear_attn
            assert gdn is not None
            rest = suffix[len("linear_attn.") :]
            if rest == "conv1d.weight":
                gdn.conv1d_weight.data.copy_(tensor.to(gdn.conv1d_weight.device, gdn.conv1d_weight.dtype))
            elif rest == "dt_bias":
                gdn.dt_bias.data.copy_(tensor.to(gdn.dt_bias.device, gdn.dt_bias.dtype))
            elif rest == "A_log":
                gdn.A_log.data.copy_(tensor.float().to(gdn.A_log.device))
            elif rest == "norm.weight":
                gdn.norm_weight.data.copy_(tensor.to(gdn.norm_weight.device, gdn.norm_weight.dtype))
            elif rest == "in_proj_qkv.weight":
                gdn.load_proj_qkv(tensor)
            elif rest == "in_proj_z.weight":
                gdn.load_proj_z(tensor)
            elif rest == "in_proj_b.weight":
                gdn.load_proj_b(tensor)
            elif rest == "in_proj_a.weight":
                gdn.load_proj_a(tensor)
            elif rest.endswith(".weight"):
                getattr(gdn, rest[: -len(".weight")]).load_weight(tensor)
            else:
                raise KeyError(f"unexpected GDN weight: {suffix}")
        elif suffix.startswith("self_attn."):
            attn = layer.self_attn
            assert attn is not None
            rest = suffix[len("self_attn.") :]
            if rest.startswith("indexer."):
                return
            if rest.endswith(".weight") and rest[:-len(".weight")] in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(attn, rest[: -len(".weight")]).load_weight(tensor)
            elif rest == "q_norm.weight":
                attn.q_norm_weight.data.copy_(tensor.to(attn.q_norm_weight.device, attn.q_norm_weight.dtype))
            elif rest == "k_norm.weight":
                attn.k_norm_weight.data.copy_(tensor.to(attn.k_norm_weight.device, attn.k_norm_weight.dtype))
            else:
                raise KeyError(f"unexpected attention weight: {suffix}")
        elif suffix.startswith("mlp."):
            moe = layer.mlp
            rest = suffix[len("mlp.") :]
            if rest == "gate.weight":
                moe.router_weight.data.copy_(tensor.to(moe.router_weight.device, moe.router_weight.dtype))
            elif rest == "shared_expert_gate.weight":
                moe.shared_expert_gate_weight.data.copy_(
                    tensor.reshape(-1).to(moe.shared_expert_gate_weight.device, moe.shared_expert_gate_weight.dtype)
                )
            elif rest == "experts.gate_up_proj":
                moe.experts.gate_up_proj.data.copy_(
                    tensor.to(moe.experts.gate_up_proj.device, moe.experts.gate_up_proj.dtype)
                )
            elif rest == "experts.down_proj":
                moe.experts.down_proj.data.copy_(
                    tensor.to(moe.experts.down_proj.device, moe.experts.down_proj.dtype)
                )
            elif rest.startswith("shared_expert."):
                sub = rest[len("shared_expert.") :]
                inter = moe.shared_inter
                target = moe.shared_gate_up.weight.data
                if sub == "gate_proj.weight":
                    target[:inter].copy_(tensor.to(target.device, target.dtype))
                elif sub == "up_proj.weight":
                    target[inter:].copy_(tensor.to(target.device, target.dtype))
                elif sub == "down_proj.weight":
                    moe.shared_down.weight.data.copy_(tensor.to(moe.shared_down.weight.device, moe.shared_down.weight.dtype))
                else:
                    raise KeyError(f"unexpected shared expert weight: {suffix}")
            else:
                raise KeyError(f"unexpected MoE weight: {suffix}")
        elif suffix.startswith("attn_hyper_connection."):
            self._load_hc_float(layer.attn_hc, suffix[len("attn_hyper_connection.") :], tensor)
        elif suffix.startswith("mlp_hyper_connection."):
            self._load_hc_float(layer.mlp_hc, suffix[len("mlp_hyper_connection.") :], tensor)
        elif suffix.startswith("ple."):
            ple = layer.ple
            assert ple is not None
            rest = suffix[len("ple.") :]
            if rest == "ple_embedding.ngram_embedding.weight":
                if ple.ngram_table is None:
                    ple.ngram_table = nn.Parameter(
                        torch.empty(
                            ple.padded_vocab, ple.head_dim, dtype=self.dtype, device=layer.device
                        ),
                        requires_grad=False,
                    )
                if tuple(tensor.shape) != tuple(ple.ngram_table.shape):
                    raise ValueError(
                        f"PLE ngram table shape mismatch: {tuple(tensor.shape)} vs {tuple(ple.ngram_table.shape)}"
                    )
                ple.ngram_table.data.copy_(tensor.to(ple.ngram_table.device, ple.ngram_table.dtype))
            elif not self._load_ple_shared(ple, rest, tensor):
                raise KeyError(f"unexpected PLE weight: {suffix}")
        else:
            raise KeyError(f"unexpected Qwen4 layer weight: {suffix}")


# ---------------------------------------------------------------------------
# Quantized checkpoint loading
# ---------------------------------------------------------------------------


def _read_safetensors_header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_len))
    return header, 8 + header_len


def _scan_ple_shards(model_path: str, shard_files: list[str], layer_id: int) -> list[dict]:
    """Locate PLE n-gram embedding shard tensors in safetensors headers (no data read)."""
    prefix = f"model.language_model.layers.{layer_id}.ple.ple_embedding.ngram_embedding.shard_"
    found: dict[int, dict] = {}
    for shard in shard_files:
        path = os.path.join(model_path, shard)
        header, data_start = _read_safetensors_header(path)
        for key, meta in header.items():
            if key == "__metadata__" or not key.startswith(prefix):
                continue
            rest = key[len(prefix) :]
            index_str, _, suffix = rest.partition(".")
            shard_index = int(index_str)
            entry = found.setdefault(shard_index, {"path": path})
            offset = data_start + int(meta["data_offsets"][0])
            if suffix == "weight":
                entry["weight_offset"] = offset
                entry["rows"] = int(meta["shape"][0])
                entry["head_dim"] = int(meta["shape"][1])
                if meta["dtype"] != "I8":
                    raise ValueError(f"unexpected PLE shard dtype {meta['dtype']} for {key}")
            elif suffix in ("scale", "weight_scale"):
                if meta["dtype"] != "F32":
                    raise ValueError(f"unexpected PLE shard scale dtype {meta['dtype']} for {key}")
                shape = [int(v) for v in meta["shape"]]
                entry["scale_offset"] = offset
                entry["scale_rows"] = shape[0]
                entry["scale_groups"] = shape[1] if len(shape) > 1 else 1
    ordered = [found[i] for i in sorted(found)]
    if not ordered:
        return []
    for entry in ordered:
        if "weight_offset" not in entry or "scale_offset" not in entry:
            raise ValueError("incomplete PLE shard descriptor (missing weight or scale)")
        if entry["scale_rows"] != entry["rows"]:
            raise ValueError("PLE shard weight and scale row counts differ")
    return ordered


def _checkpoint_shard_files(model_path: str) -> list[str]:
    """Return the safetensors shard files of a checkpoint (via index or single file)."""
    indexes = sorted(f for f in os.listdir(model_path) if f.endswith(".safetensors.index.json"))
    if indexes:
        with open(os.path.join(model_path, indexes[0]), "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        return sorted(set(weight_map.values()))
    singles = sorted(f for f in os.listdir(model_path) if f.endswith(".safetensors"))
    if not singles:
        raise FileNotFoundError(f"no safetensors files found in {model_path}")
    return singles


def _parse_expert_tensor(name: str) -> tuple[int, str, int, str] | None:
    """Parse ``layers.<L>.mlp.experts.<E>.<proj>.<suffix>`` -> ``(L, proj, E, suffix)``."""
    marker = ".mlp.experts."
    if marker not in name:
        return None
    head, _, tail = name.partition(marker)
    if not head.startswith("layers."):
        return None
    layer_id = int(head[len("layers.") :])
    expert_str, _, rest = tail.partition(".")
    expert_id = int(expert_str)
    proj, _, suffix = rest.partition(".")
    if proj not in ("gate_proj", "up_proj", "down_proj"):
        raise KeyError(f"unexpected expert projection in checkpoint tensor: {name}")
    return layer_id, proj, expert_id, suffix


@torch.no_grad()
def _load_mtp_tensor(model: Qwen4ForCausalLM, raw_name: str, tensor: torch.Tensor) -> None:
    mtp = model.mtp
    assert mtp is not None
    name = raw_name[len("mtp.") :]
    if name == "pre_fc_norm_embedding.weight":
        mtp.pre_norm_embedding.data.copy_(
            tensor.to(mtp.pre_norm_embedding.device, mtp.pre_norm_embedding.dtype)
        )
    elif name == "pre_fc_norm_hidden.weight":
        mtp.pre_norm_hidden.data.copy_(
            tensor.to(mtp.pre_norm_hidden.device, mtp.pre_norm_hidden.dtype)
        )
    elif name == "fc_embedding.weight":
        mtp.fc_embedding.load_weight(tensor)
    elif name == "fc_hidden.weight":
        mtp.fc_hidden.load_weight(tensor)
    elif name.startswith("hyper_connection_mixer."):
        model._load_hc_float(mtp.head_hc, name[len("hyper_connection_mixer.") :], tensor)
    elif name.startswith("layers.0."):
        _load_layer_quantized(model, mtp.layer, name[len("layers.0.") :], tensor)
    else:
        raise KeyError(f"unexpected MTP checkpoint tensor: {raw_name}")


def _load_mtp_expert_tensor(
    experts: Qwen4Experts, expert_id: int, proj: str, tensor: torch.Tensor
) -> None:
    """Quantize one bf16 MTP expert projection to per-channel symmetric int4 AWQ."""
    if proj not in ("gate_proj", "up_proj", "down_proj"):
        raise KeyError(f"unexpected MTP expert projection: {proj}")
    device = experts.gate_up_qweight.device
    w = tensor.to(device=device, dtype=torch.float32).unsqueeze(0)  # (1, N, K)
    scale = (w.abs().amax(dim=2, keepdim=True) / 7.0).clamp(min=1e-8)
    q = torch.round(w / scale).clamp(-8, 7).to(torch.int8) + 8
    q = q.transpose(1, 2).contiguous()  # (1, K, N)
    qw = tinyops.pack_int4(q)  # (1, K, N // 8)
    sc = scale.squeeze(-1).view(1, 1, -1)
    inter = experts.intermediate
    cols = inter // 8
    if proj == "gate_proj":
        experts.gate_up_qweight[expert_id : expert_id + 1, :, :cols].copy_(qw)
        experts.gate_up_scales[expert_id : expert_id + 1, :, :inter].copy_(sc)
    elif proj == "up_proj":
        experts.gate_up_qweight[expert_id : expert_id + 1, :, cols:].copy_(qw)
        experts.gate_up_scales[expert_id : expert_id + 1, :, inter:].copy_(sc)
    else:
        experts.down_qweight[expert_id : expert_id + 1].copy_(qw)
        experts.down_scales[expert_id : expert_id + 1].copy_(sc)


def _load_experts_quantized(
    experts: Qwen4Experts,
    proj: str,
    tensors: dict[int, dict[str, str]],
    handle,
    chunk: int = 32,
) -> None:
    """Repack the per-expert int4 weights of one projection into the AWQ buffers."""
    expert_ids = sorted(tensors)
    device = experts.gate_up_qweight.device
    cols = experts.intermediate // 8
    inter = experts.intermediate
    for start in range(0, len(expert_ids), chunk):
        batch = expert_ids[start : start + chunk]
        for expert_id in batch:
            entry = tensors[expert_id]
            if "weight" not in entry or "weight_scale" not in entry:
                raise KeyError(f"expert {expert_id} {proj} is missing weight or weight_scale")
        weights = torch.stack([handle.get_tensor(tensors[e]["weight"]) for e in batch])
        scales = torch.stack([handle.get_tensor(tensors[e]["weight_scale"]).reshape(-1) for e in batch])
        if experts.cache:
            # Repack on the GPU, stage the GPU-layout AWQ weights into pinned
            # host memory, and fill the initially seeded GPU slots (0..S-1).
            qweight, awq_scales = repack_expert_int4_to_awq(weights, scales, device)
            qw_cpu = qweight.to("cpu")
            sc_cpu = awq_scales.to("cpu")
            index = torch.tensor(batch, dtype=torch.int64)
            if proj == "gate_proj":
                experts.host_gate_up_qweight[:, :, :cols].index_copy_(0, index, qw_cpu)
                experts.host_gate_up_scales[:, :inter].index_copy_(0, index, sc_cpu)
            elif proj == "up_proj":
                experts.host_gate_up_qweight[:, :, cols:].index_copy_(0, index, qw_cpu)
                experts.host_gate_up_scales[:, inter:].index_copy_(0, index, sc_cpu)
            else:
                experts.host_down_qweight.index_copy_(0, index, qw_cpu)
                experts.host_down_scales.index_copy_(0, index, sc_cpu)
            hot_positions = [i for i, e in enumerate(batch) if e in experts.hot_slot_of]
            if hot_positions:
                pos_t = torch.tensor(hot_positions, dtype=torch.int64, device=device)
                hot_slots = torch.tensor(
                    [experts.hot_slot_of[batch[i]] for i in hot_positions],
                    dtype=torch.int64,
                    device=device,
                )
                qw = qweight.index_select(0, pos_t)
                sc = awq_scales.index_select(0, pos_t)
                if proj == "gate_proj":
                    experts.gate_up_qweight[:, :, :cols].index_copy_(0, hot_slots, qw)
                    experts.gate_up_scales[:, :, :inter].index_copy_(0, hot_slots, sc.unsqueeze(1))
                elif proj == "up_proj":
                    experts.gate_up_qweight[:, :, cols:].index_copy_(0, hot_slots, qw)
                    experts.gate_up_scales[:, :, inter:].index_copy_(0, hot_slots, sc.unsqueeze(1))
                else:
                    experts.down_qweight.index_copy_(0, hot_slots, qw)
                    experts.down_scales.index_copy_(0, hot_slots, sc.unsqueeze(1))
            continue
        if not experts.hybrid:
            qweight, awq_scales = repack_expert_int4_to_awq(weights, scales, device)
            index = torch.tensor(batch, dtype=torch.int64, device=device)
            if proj == "gate_proj":
                experts.gate_up_qweight[:, :, :cols].index_copy_(0, index, qweight)
                experts.gate_up_scales[:, :, :inter].index_copy_(0, index, awq_scales.unsqueeze(1))
            elif proj == "up_proj":
                experts.gate_up_qweight[:, :, cols:].index_copy_(0, index, qweight)
                experts.gate_up_scales[:, :, inter:].index_copy_(0, index, awq_scales.unsqueeze(1))
            else:
                experts.down_qweight.index_copy_(0, index, qweight)
                experts.down_scales.index_copy_(0, index, awq_scales.unsqueeze(1))
            continue
        # Hybrid: repack on the GPU (fast), stage every expert into host memory
        # in transposed AWQ layout (N // 8, K) for the CPU GEMV, and fill the
        # GPU slots of the initially hot experts directly.
        qweight, awq_scales = repack_expert_int4_to_awq(weights, scales, device)
        qweight_t = qweight.transpose(1, 2).contiguous().to("cpu")
        awq_scales_cpu = awq_scales.to("cpu")
        index = torch.tensor(batch, dtype=torch.int64)
        if proj == "gate_proj":
            experts.host_gate_up_qweight[:, :cols, :].index_copy_(0, index, qweight_t)
            experts.host_gate_up_scales[:, :inter].index_copy_(0, index, awq_scales_cpu)
        elif proj == "up_proj":
            experts.host_gate_up_qweight[:, cols:, :].index_copy_(0, index, qweight_t)
            experts.host_gate_up_scales[:, inter:].index_copy_(0, index, awq_scales_cpu)
        else:
            experts.host_down_qweight.index_copy_(0, index, qweight_t)
            experts.host_down_scales.index_copy_(0, index, awq_scales_cpu)
        slots = experts.slot_of_id_cpu[index]
        hot_mask = slots >= 0
        if bool(hot_mask.any()):
            hot_slots = slots[hot_mask].long().to(device)
            qw = qweight[hot_mask].to(device)
            sc = awq_scales[hot_mask].to(device)
            if proj == "gate_proj":
                experts.gate_up_qweight[:, :, :cols].index_copy_(0, hot_slots, qw)
                experts.gate_up_scales[:, :, :inter].index_copy_(0, hot_slots, sc.unsqueeze(1))
            elif proj == "up_proj":
                experts.gate_up_qweight[:, :, cols:].index_copy_(0, hot_slots, qw)
                experts.gate_up_scales[:, :, inter:].index_copy_(0, hot_slots, sc.unsqueeze(1))
            else:
                experts.down_qweight.index_copy_(0, hot_slots, qw)
                experts.down_scales.index_copy_(0, hot_slots, sc.unsqueeze(1))


@torch.no_grad()
def _preload_ple_tables(model: Qwen4ForCausalLM, verbose: bool = False) -> None:
    """Read the mmap'd PLE shard files once to warm the OS page cache."""
    import time

    files: set[str] = set()
    for layer_id in model.config.ple_layer_map:
        host_table = model.layers[layer_id].ple.host_table
        if host_table is None:
            continue
        for memmap in host_table._weights:
            files.add(str(memmap.filename))
    started = time.time()
    total = 0
    for path in sorted(files):
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(64 << 20)
                if not chunk:
                    break
                total += len(chunk)
    if verbose:
        print(f"preloaded PLE tables ({total / 2**30:.1f} GiB) in {time.time() - started:.1f}s", flush=True)


def load_qwen4_checkpoint(
    model: Qwen4ForCausalLM, model_path: str, verbose: bool = False, preload_ple: bool = False
) -> None:
    """Load a quantized W4A8 Qwen4 checkpoint into ``model``.

    ``model`` must be built with ``quantized=True`` and ``dtype=torch.bfloat16``.
    Routed int4 experts are repacked into AWQ int4 on the fly; the PLE n-gram
    table stays in the checkpoint files and is memory-mapped for host gathers.
    """
    from safetensors import safe_open

    if not model.quantized:
        raise ValueError("load_qwen4_checkpoint requires a model built with quantized=True")
    config = model.config
    shard_files = _checkpoint_shard_files(model_path)

    for layer_id in config.ple_layer_map:
        ple = model.layers[layer_id].ple
        assert ple is not None
        shards = _scan_ple_shards(model_path, shard_files, layer_id)
        if not shards:
            raise FileNotFoundError(f"PLE n-gram shard tensors for layer {layer_id} not found")
        if len(shards) != config.split_ngram_parts:
            raise ValueError(
                f"expected {config.split_ngram_parts} PLE shards, found {len(shards)}"
            )
        rows = {entry["rows"] for entry in shards}
        head_dims = {entry["head_dim"] for entry in shards}
        if len(rows) != 1 or len(head_dims) != 1:
            raise ValueError("PLE shards have inconsistent shapes")
        rows_per_shard = rows.pop()
        head_dim = head_dims.pop()
        if head_dim != config.ple_head_dim:
            raise ValueError(f"PLE shard head_dim {head_dim} != {config.ple_head_dim}")
        if rows_per_shard * len(shards) < ple.padded_vocab:
            raise ValueError(
                f"PLE shard table ({rows_per_shard * len(shards)} rows) is smaller than "
                f"padded_vocab ({ple.padded_vocab})"
            )
        ple.set_host_table(NgramHostTable(shards, rows_per_shard, head_dim))

    pending: dict[str, torch.Tensor] = {}
    ignored_suffixes = (".weight_offset", ".scale_bias")
    for shard_index, shard in enumerate(shard_files):
        path = os.path.join(model_path, shard)
        expert_groups: dict[tuple[int, str], dict[int, dict[str, str]]] = {}
        with safe_open(path, framework="pt", device="cpu") as handle:
            raw_names = handle.keys()
            for raw_name in raw_names:
                if ".visual." in raw_name:
                    continue
                if raw_name.startswith("mtp."):
                    if model.mtp is None:
                        continue
                    if raw_name.startswith("mtp.layers.0.mlp.experts."):
                        rest = raw_name[len("mtp.layers.0.mlp.experts.") :]
                        parts = rest.split(".")
                        if len(parts) != 3 or parts[2] != "weight":
                            raise KeyError(f"unexpected MTP expert checkpoint tensor: {raw_name}")
                        tensor = handle.get_tensor(raw_name)
                        _load_mtp_expert_tensor(
                            model.mtp.layer.mlp.experts, int(parts[0]), parts[1], tensor
                        )
                        del tensor
                        continue
                    tensor = handle.get_tensor(raw_name)
                    _load_mtp_tensor(model, raw_name, tensor)
                    del tensor
                    continue
                name = raw_name.removeprefix("model.language_model.")
                if ".ple.ple_embedding.ngram_embedding.shard_" in name:
                    continue  # memory-mapped host table
                if ".self_attn.indexer." in name:
                    continue  # dense attention path; QSA sparse indexer not implemented
                if name.endswith(ignored_suffixes):
                    continue  # symmetric quant zero offsets and unused scale metadata
                parsed = _parse_expert_tensor(name)
                if parsed is not None:
                    layer_id, proj, expert_id, suffix = parsed
                    if suffix not in ("weight", "weight_scale"):
                        raise KeyError(f"unexpected expert checkpoint tensor: {raw_name}")
                    entry = expert_groups.setdefault((layer_id, proj), {}).setdefault(expert_id, {})
                    entry[suffix] = raw_name
                    continue
                tensor = handle.get_tensor(raw_name)
                if name.startswith(("embed_tokens.", "lm_head.")):
                    pending[name] = tensor
                elif name.startswith("layers."):
                    parts = name.split(".")
                    layer_id = int(parts[1])
                    _load_layer_quantized(model, model.layers[layer_id], ".".join(parts[2:]), tensor)
                elif name.startswith("hyper_connection_mixer."):
                    model._load_hc_float(model.mixer, name[len("hyper_connection_mixer.") :], tensor)
                else:
                    raise KeyError(f"unexpected Qwen4 checkpoint tensor: {raw_name}")
                del tensor
            for (layer_id, proj), tensors in expert_groups.items():
                _load_experts_quantized(model.layers[layer_id].mlp.experts, proj, tensors, handle)
        if verbose:
            print(f"loaded shard {shard_index + 1}/{len(shard_files)}: {shard}", flush=True)

    _finalize_embed_and_head(model, pending)
    if pending:
        raise KeyError(f"unused checkpoint tensors: {sorted(pending)[:8]}")
    if preload_ple:
        _preload_ple_tables(model, verbose=verbose)


def _finalize_embed_and_head(model: Qwen4ForCausalLM, pending: dict[str, torch.Tensor]) -> None:
    expected = (model.config.vocab_size, model.config.hidden_size)
    embed = pending.pop("embed_tokens.weight")
    if tuple(embed.shape) != expected:
        raise ValueError(f"embed shape {tuple(embed.shape)} does not match config {expected}")
    rows = 32768
    for start in range(0, expected[0], rows):
        end = min(start + rows, expected[0])
        model.embed_tokens.data[start:end].copy_(
            embed[start:end].to(model.embed_tokens.device, model.embed_tokens.dtype)
        )
    head = pending.pop("lm_head.weight")
    if tuple(head.shape) != expected:
        raise ValueError(f"lm_head shape {tuple(head.shape)} does not match config {expected}")
    if model.lm_head.weight_q is not None:
        for start in range(0, expected[0], rows):
            end = min(start + rows, expected[0])
            model.lm_head.load_weight_rows(head[start:end], start)
    else:
        model.lm_head.load_weight(head)


def _load_layer_quantized(
    model: Qwen4ForCausalLM, layer: Qwen4DecoderLayer, suffix: str, tensor: torch.Tensor
) -> None:
    if suffix.startswith("linear_attn."):
        gdn = layer.linear_attn
        assert gdn is not None
        rest = suffix[len("linear_attn.") :]
        if rest == "conv1d.weight":
            gdn.conv1d_weight.data.copy_(tensor.to(gdn.conv1d_weight.device, gdn.conv1d_weight.dtype))
        elif rest == "dt_bias":
            gdn.dt_bias.data.copy_(tensor.to(gdn.dt_bias.device, gdn.dt_bias.dtype))
        elif rest == "A_log":
            gdn.A_log.data.copy_(tensor.float().to(gdn.A_log.device))
        elif rest == "norm.weight":
            gdn.norm_weight.data.copy_(tensor.to(gdn.norm_weight.device, gdn.norm_weight.dtype))
        elif rest == "in_proj_qkv.weight":
            gdn.load_proj_qkv(tensor)
        elif rest == "in_proj_z.weight":
            gdn.load_proj_z(tensor)
        elif rest == "in_proj_b.weight":
            gdn.load_proj_b(tensor)
        elif rest == "in_proj_a.weight":
            gdn.load_proj_a(tensor)
        elif rest.endswith(".weight"):
            getattr(gdn, rest[: -len(".weight")]).load_weight(tensor)
        else:
            raise KeyError(f"unexpected GDN checkpoint weight: {suffix}")
    elif suffix.startswith("self_attn."):
        attn = layer.self_attn
        assert attn is not None
        rest = suffix[len("self_attn.") :]
        if rest.startswith("indexer."):
            return  # dense attention path; QSA sparse indexer not implemented
        if rest in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"):
            getattr(attn, rest[: -len(".weight")]).load_weight(tensor)
        elif rest in ("q_proj.weight_scale", "k_proj.weight_scale", "v_proj.weight_scale"):
            getattr(attn, rest[: -len(".weight_scale")]).load_scale(tensor)
        elif rest == "q_norm.weight":
            attn.q_norm_weight.data.copy_(tensor.to(attn.q_norm_weight.device, attn.q_norm_weight.dtype))
        elif rest == "k_norm.weight":
            attn.k_norm_weight.data.copy_(tensor.to(attn.k_norm_weight.device, attn.k_norm_weight.dtype))
        else:
            raise KeyError(f"unexpected attention checkpoint weight: {suffix}")
    elif suffix.startswith("mlp."):
        moe = layer.mlp
        rest = suffix[len("mlp.") :]
        if rest == "gate.weight":
            moe.router_weight.data.copy_(tensor.to(moe.router_weight.device, moe.router_weight.dtype))
        elif rest == "shared_expert_gate.weight":
            moe.shared_expert_gate_weight.data.copy_(
                tensor.reshape(-1).to(moe.shared_expert_gate_weight.device, moe.shared_expert_gate_weight.dtype)
            )
        elif rest.startswith("shared_expert."):
            sub = rest[len("shared_expert.") :]
            inter = moe.shared_inter
            if sub == "gate_proj.weight":
                moe.shared_gate_up.load_weight_rows(tensor, 0)
            elif sub == "up_proj.weight":
                moe.shared_gate_up.load_weight_rows(tensor, inter)
            elif sub == "down_proj.weight":
                moe.shared_down.load_weight(tensor)
            else:
                raise KeyError(f"unexpected shared expert checkpoint weight: {suffix}")
        else:
            raise KeyError(f"unexpected MoE checkpoint weight: {suffix}")
    elif suffix.startswith("attn_hyper_connection."):
        model._load_hc_float(layer.attn_hc, suffix[len("attn_hyper_connection.") :], tensor)
    elif suffix.startswith("mlp_hyper_connection."):
        model._load_hc_float(layer.mlp_hc, suffix[len("mlp_hyper_connection.") :], tensor)
    elif suffix.startswith("ple."):
        ple = layer.ple
        assert ple is not None
        rest = suffix[len("ple.") :]
        if rest.startswith("ple_embedding."):
            if rest.startswith("ple_embedding.ngram_embedding.shard_"):
                return
            if not model._load_ple_shared(ple, rest, tensor):
                raise KeyError(f"unexpected PLE embedding checkpoint tensor: {suffix}")
            return
        if not model._load_ple_shared(ple, rest, tensor):
            raise KeyError(f"unexpected PLE checkpoint weight: {suffix}")
    else:
        raise KeyError(f"unexpected Qwen4 checkpoint weight: {suffix}")
