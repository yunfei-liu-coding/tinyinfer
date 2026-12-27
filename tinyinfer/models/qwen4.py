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

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
import tinyops
import torch
from torch import nn

from ..layers.rotary import RotaryEmbedding

__all__ = [
    "NgramHostTable",
    "Qwen4Config",
    "Qwen4ForCausalLM",
    "Qwen4State",
    "build_layer_multipliers",
    "build_ngram_head_vocab",
    "load_qwen4_checkpoint",
    "repack_expert_int4_to_awq",
]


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
        if self.weight is None:
            raise RuntimeError("cannot load a floating-point weight into a quantized Qwen4Linear")
        if tuple(weight.shape) != tuple(self.weight.shape):
            raise ValueError(f"weight shape mismatch: {tuple(weight.shape)} vs {tuple(self.weight.shape)}")
        self.weight.data.copy_(weight.to(device=self.weight.device, dtype=self.weight.dtype))

    def load_scale(self, scale: torch.Tensor) -> None:
        flat = scale.reshape(-1).float()
        if flat.numel() != self.out_features:
            raise ValueError(f"scale shape mismatch: {tuple(scale.shape)} vs ({self.out_features},)")
        self.weight_scale.copy_(flat.to(self.weight_scale.device))


class Qwen4GDN(nn.Module):
    """GatedDeltaNet linear-attention layer (causal conv + gated delta rule)."""

    def __init__(
        self,
        config: Qwen4Config,
        dtype: torch.dtype,
        device: torch.device,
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
        # GDN projections stay in bf16 in the W4A8 checkpoint (never quantized).
        self.in_proj_qkv = Qwen4Linear(hidden, self.conv_dim, dtype, device)
        self.in_proj_z = Qwen4Linear(hidden, self.value_dim, dtype, device)
        self.in_proj_b = Qwen4Linear(hidden, self.num_v_heads, dtype, device)
        self.in_proj_a = Qwen4Linear(hidden, self.num_v_heads, dtype, device)
        self.out_proj = Qwen4Linear(self.value_dim, hidden, dtype, device)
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

    def forward(self, x: torch.Tensor, state: _GDNState) -> torch.Tensor:
        num_tokens = x.shape[0]
        mixed = self.in_proj_qkv(x)
        z = self.in_proj_z(x)
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)
        split = [self.key_dim, self.key_dim, self.value_dim]
        if num_tokens == 1:
            q_out, k_out, v_out = tinyops.causal_conv_decode(
                mixed, state.conv_state, self.conv1d_weight, split, "silu"
            )
            q = q_out.view(1, 1, self.num_k_heads, self.head_k_dim)
            k = k_out.view(1, 1, self.num_k_heads, self.head_k_dim)
            v = v_out.view(1, 1, self.num_v_heads, self.head_v_dim)
        else:
            q_out, k_out, v_out = tinyops.causal_conv(
                mixed.view(1, num_tokens, self.conv_dim), self.conv1d_weight, split, "silu"
            )
            q = q_out.view(1, num_tokens, self.num_k_heads, self.head_k_dim)
            k = k_out.view(1, num_tokens, self.num_k_heads, self.head_k_dim)
            v = v_out.view(1, num_tokens, self.num_v_heads, self.head_v_dim)
            keep = self.kernel_size - 1
            state.conv_state.zero_()
            if num_tokens >= keep:
                state.conv_state[0] = mixed[-keep:].transpose(0, 1)
            else:
                state.conv_state[0, :, keep - num_tokens :] = mixed.transpose(0, 1)
        out, _ = tinyops.attention_gdn(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            a.view(1, num_tokens, self.num_v_heads).contiguous(),
            b.view(1, num_tokens, self.num_v_heads).contiguous(),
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
            gated = tinyops.rmsnorm_silu_mul(out.contiguous(), z_flat.contiguous(), self.norm_weight, self.eps)
        return self.out_proj(gated.reshape(num_tokens, self.value_dim))


class Qwen4Attention(nn.Module):
    """Full-attention layer: GQA + output gate + q/k GemmaRMSNorm + partial RoPE."""

    def __init__(
        self,
        config: Qwen4Config,
        dtype: torch.dtype,
        device: torch.device,
        quantized: bool = False,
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
        # o_proj stays in bf16 in the W4A8 checkpoint (q/k/v are int8 W8A8).
        self.o_proj = Qwen4Linear(self.num_heads * self.head_dim, hidden, dtype, device)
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
    ) -> torch.Tensor:
        num_tokens = x.shape[0]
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
        else:
            cu_seqlens = torch.tensor([0, num_tokens], dtype=torch.int32, device=q.device)
            attn = tinyops.attention_prefill(
                q, k, v, is_causal=True, sm_scale=self.scale, cu_seqlens_q=cu_seqlens
            ).reshape(num_tokens, self.num_heads * self.head_dim)
        attn = tinyops.sigmoid_gate_mul(attn, gate.reshape(num_tokens, self.num_heads * self.head_dim))
        return self.o_proj(attn)


class Qwen4Experts(nn.Module):
    """Routed MoE experts: float weights or repacked AWQ int4 W4A8 weights."""

    def __init__(
        self,
        config: Qwen4Config,
        dtype: torch.dtype,
        device: torch.device,
        awq: bool = False,
    ) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.intermediate = config.moe_intermediate_size
        self.hidden = config.hidden_size
        self.awq = awq
        self.top_k = config.num_experts_per_tok
        self._decode_sorted_ids: dict[tuple[int, int], torch.Tensor] = {}
        if awq:
            # AWQ int4: qweight (E, K, N // 8), scales (E, 1, N), qzeros (E, 1, N // 8)
            self.gate_up_proj = None
            self.down_proj = None
            self.register_buffer(
                "gate_up_qweight",
                torch.empty(
                    self.num_experts,
                    self.hidden,
                    2 * self.intermediate // 8,
                    dtype=torch.int32,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "gate_up_scales",
                torch.empty(self.num_experts, 1, 2 * self.intermediate, dtype=torch.float32, device=device),
                persistent=False,
            )
            self.register_buffer(
                "gate_up_qzeros",
                torch.full(
                    (self.num_experts, 1, 2 * self.intermediate // 8),
                    _AWQ_ZEROPOINT_PACKED,
                    dtype=torch.int32,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "down_qweight",
                torch.empty(
                    self.num_experts,
                    self.intermediate,
                    self.hidden // 8,
                    dtype=torch.int32,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "down_scales",
                torch.empty(self.num_experts, 1, self.hidden, dtype=torch.float32, device=device),
                persistent=False,
            )
            self.register_buffer(
                "down_qzeros",
                torch.full(
                    (self.num_experts, 1, self.hidden // 8),
                    _AWQ_ZEROPOINT_PACKED,
                    dtype=torch.int32,
                    device=device,
                ),
                persistent=False,
            )
        else:
            self.gate_up_proj = nn.Parameter(
                torch.empty(self.num_experts, 2 * self.intermediate, self.hidden, dtype=dtype, device=device),
                requires_grad=False,
            )
            self.down_proj = nn.Parameter(
                torch.empty(self.num_experts, self.hidden, self.intermediate, dtype=dtype, device=device),
                requires_grad=False,
            )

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

    def forward(
        self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = x.shape[0]
        top_k = topk_ids.shape[1]
        block_m = 16 if num_tokens <= 16 else 64
        if not self.awq:
            return tinyops.fused_experts(
                x.contiguous(), self.gate_up_proj, self.down_proj, topk_weights, topk_ids, block_m=block_m
            )
        if num_tokens == 1 and top_k == self.top_k:
            # Single-token decode: topk_softmax already yields unique expert ids
            # in selection order, which is a valid block layout on its own.
            sorted_ids = self._decode_block_layout(x.device, block_m)
            expert_ids = topk_ids.reshape(-1)
            num_rows = None
        else:
            sorted_ids, expert_ids, num_rows = tinyops.moe_align_block_size(
                topk_ids, self.num_experts, block_m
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
        inter = self.intermediate
        gate = gate_up[:, :inter].contiguous()
        up = gate_up[:, inter:].contiguous()
        act_q, act_scale = tinyops.silu_and_mul_quant(gate, up)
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
        return tinyops.moe_sum_reduce(down.contiguous(), topk_weights.contiguous(), sorted_ids, top_k, num_tokens)


class Qwen4MoE(nn.Module):
    """Top-k routed MoE block + gated shared expert."""

    def __init__(
        self,
        config: Qwen4Config,
        dtype: torch.dtype,
        device: torch.device,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.shared_inter = config.shared_expert_intermediate_size
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.experts = Qwen4Experts(config, dtype, device, awq=quantized)
        # The shared expert stays in bf16 in the W4A8 checkpoint.
        self.shared_gate_up = Qwen4Linear(hidden, 2 * self.shared_inter, dtype, device)
        self.shared_down = Qwen4Linear(self.shared_inter, hidden, dtype, device)
        self.router_weight = nn.Parameter(
            torch.empty(config.num_experts, hidden, dtype=dtype, device=device), requires_grad=False
        )
        self.shared_expert_gate_weight = nn.Parameter(
            torch.empty(hidden, dtype=dtype, device=device), requires_grad=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        gate_up = self.shared_gate_up(x)
        inter = self.shared_inter
        gate = gate_up[:, :inter].contiguous()
        up = gate_up[:, inter:].contiguous()
        shared = self.shared_down(tinyops.silu_and_mul(gate, up))
        shared = tinyops.shared_expert_gate(x, self.shared_expert_gate_weight, shared.contiguous())
        logits = tinyops.router_gemv(x, self.router_weight)
        weights, ids = tinyops.topk_softmax(logits, self.top_k, normalize=self.norm_topk_prob)
        routed = self.experts(x, weights, ids)
        return routed + shared


class Qwen4HyperConnection(nn.Module):
    """mHC low-rank input mix + gated residual write-back over ``hc_count`` streams."""

    def __init__(
        self,
        config: Qwen4Config,
        dtype: torch.dtype,
        device: torch.device,
        use_combine: bool = True,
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
        if use_combine:
            self.block_inject_weight = nn.Parameter(
                torch.empty(self.hc, hc_hidden, dtype=dtype, device=device), requires_grad=False
            )
        else:
            self.block_inject_weight = None

    def mix(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(normed_streams, mixed_sublayer_input)``."""
        if not x.is_contiguous():
            x = x.contiguous()
        return tinyops.fused_hc_mix(
            x,
            self.hc_norm_weight,
            self.input_mix_weight_down,
            self.input_mix_weight_up,
            self.hc,
            self.eps,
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
        self.key_proj = Qwen4Linear(self.ple_embed_dim, self.hc_hidden, dtype, device)
        self.value_proj = Qwen4Linear(self.ple_embed_dim, self.hidden, dtype, device)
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
        ids = tinyops.qwen4_ngram_hash(
            contexts,
            self._cpu_multipliers,
            self._cpu_vocab_sizes,
            self._cpu_offsets,
            self.eos_token_id,
        )
        gathered = self.host_table.gather(ids.numpy())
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
            device = flat.device
            state_indices = torch.tensor([1], dtype=torch.int32, device=device)
            query_start_loc = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
            req_indices = torch.zeros(num_tokens, dtype=torch.int32, device=device)
            token_offsets = torch.arange(num_tokens, dtype=torch.int32, device=device)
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
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.layer_type = config.layer_types[layer_id]
        self.device = device
        self.hc = config.hc_count
        self.hidden = config.hidden_size
        self.eps = config.rms_norm_eps
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GDN(config, dtype, device)
            self.self_attn = None
        else:
            self.self_attn = Qwen4Attention(config, dtype, device, quantized=quantized)
            self.linear_attn = None
        self.mlp = Qwen4MoE(config, dtype, device, quantized=quantized)
        self.attn_hc = Qwen4HyperConnection(config, dtype, device, use_combine=True)
        self.mlp_hc = Qwen4HyperConnection(config, dtype, device, use_combine=True)
        self.ple = (
            Qwen4PLE(config, ple_layer_index, dtype, device) if ple_layer_index is not None else None
        )

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor | None,
        input_ids: torch.Tensor | None,
        state: _LayerState,
        seq_len: int | None,
    ) -> torch.Tensor:
        if self.ple is not None:
            hidden = hidden + self.ple(hidden, input_ids, state.ple)
        normed, mixed = self.attn_hc.mix(hidden)
        if self.linear_attn is not None:
            attn_out = self.linear_attn(mixed, state.gdn)
        else:
            assert cos_sin_cache is not None
            attn_out = self.self_attn(mixed, cos_sin_cache, positions, state.attn, seq_len)
        combined, normed_mlp = tinyops.hc_combine_norm(
            attn_out.contiguous(),
            hidden.contiguous(),
            normed.contiguous(),
            self.attn_hc.block_inject_weight,
            self.mlp_hc.hc_norm_weight,
            self.hc,
            self.eps,
        )
        mixed_mlp = tinyops.hc_mix(
            normed_mlp.contiguous(),
            self.mlp_hc.input_mix_weight_down,
            self.mlp_hc.input_mix_weight_up,
            self.hc,
        )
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
        self.seq_lens = torch.zeros(1, dtype=torch.int32, device=device)

    def write(
        self, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor, seq_len: int | None = None
    ) -> None:
        # The single-sequence block table is the identity, so logical position
        # ``p`` maps to flat cache row ``p``.
        num_kv_heads, head_dim = k.shape[1], k.shape[2]
        self.k_cache.view(-1, num_kv_heads, head_dim)[positions] = k
        self.v_cache.view(-1, num_kv_heads, head_dim)[positions] = v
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
        self.ids_buf = torch.zeros(1, dtype=torch.int64, device=model.embed_tokens.device)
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


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class Qwen4ForCausalLM(nn.Module):
    """Qwen4 text model (embeddings + decoder layers + mixer + lm_head)."""

    def __init__(
        self,
        config: Qwen4Config,
        dtype: torch.dtype = torch.bfloat16,
        devices: list[torch.device | str] | None = None,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        if devices is None:
            devices = [torch.device("cpu")]
        self.config = config
        self.dtype = dtype
        self.quantized = quantized
        self.devices = [torch.device(d) for d in devices]
        self._decode_graph: _Qwen4DecodeGraph | None = None
        self.embed_tokens = nn.Parameter(
            torch.empty(config.vocab_size, config.hidden_size, dtype=dtype, device=self.devices[0]),
            requires_grad=False,
        )
        layer_devices = self._plan_layer_devices()
        ple_map = config.ple_layer_map
        self.layers = nn.ModuleList(
            [
                Qwen4DecoderLayer(
                    config,
                    layer_id,
                    dtype,
                    layer_devices[layer_id],
                    quantized=quantized,
                    ple_layer_index=ple_map.get(layer_id),
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )
        last_device = self.devices[-1]
        self.mixer = Qwen4HyperConnection(config, dtype, last_device, use_combine=False)
        # lm_head stays in bf16 in the W4A8 checkpoint.
        self.lm_head = Qwen4Linear(config.hidden_size, config.vocab_size, dtype, last_device)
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

    def _layer_weight_bytes(self, layer_id: int) -> int:
        config = self.config
        hidden = config.hidden_size
        hc_hidden = config.hc_hidden_size
        elem = torch.finfo(self.dtype).bits // 8
        expert_params = config.num_experts * (
            2 * config.moe_intermediate_size * hidden + hidden * config.moe_intermediate_size
        )
        total = 0
        if self.quantized:
            total += expert_params // 2  # int4 experts
            total += config.num_experts * (2 * config.moe_intermediate_size + hidden) * 4  # scales
            total += 3 * config.shared_expert_intermediate_size * hidden * elem  # bf16 shared expert
            total += config.num_experts * hidden * elem  # bf16 router
        else:
            total += expert_params * elem
            total += 3 * config.shared_expert_intermediate_size * hidden * elem
            total += config.num_experts * hidden * elem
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

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        state: Qwen4State | None = None,
        *,
        logits_to_keep: int | None = None,
    ) -> torch.Tensor:
        """Run ``input_ids`` (``(T,)`` or ``(1, T)``) and return logits ``(T or keep, vocab)``."""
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
        embed_device = self.embed_tokens.device
        ids_cpu = input_ids if input_ids.device.type == "cpu" else input_ids.cpu()
        ids = ids_cpu.to(device=embed_device, dtype=torch.int64)
        positions = torch.arange(state.seq_len, state.seq_len + num_tokens, dtype=torch.int64, device=embed_device)
        new_seq_len = state.seq_len + num_tokens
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
            )
        last_device = self.devices[-1]
        if hidden.device != last_device:
            hidden = hidden.to(last_device)
        _, mixed = self.mixer.mix(hidden)
        if logits_to_keep is not None:
            mixed = mixed[-logits_to_keep:]
        logits = self.lm_head(mixed)
        state.seq_len += num_tokens
        return logits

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
    ) -> list[int]:
        """Greedy / sampled generation for one prompt sequence."""
        if state is None:
            state = self.new_state()
        ids = torch.as_tensor(input_ids, dtype=torch.int64).reshape(-1)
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

    def _get_decode_graph(self, state: Qwen4State) -> _Qwen4DecodeGraph | None:
        if state.seq_len >= state.max_seq_len:
            return None
        if not all(device.type == "cuda" for device in self.devices):
            return None
        graph = self._decode_graph
        if graph is not None and graph.state is state:
            return graph
        if graph is not None:
            graph.close()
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
    for start in range(0, len(expert_ids), chunk):
        batch = expert_ids[start : start + chunk]
        for expert_id in batch:
            entry = tensors[expert_id]
            if "weight" not in entry or "weight_scale" not in entry:
                raise KeyError(f"expert {expert_id} {proj} is missing weight or weight_scale")
        weights = torch.stack([handle.get_tensor(tensors[e]["weight"]) for e in batch])
        scales = torch.stack([handle.get_tensor(tensors[e]["weight_scale"]).reshape(-1) for e in batch])
        qweight, awq_scales = repack_expert_int4_to_awq(weights, scales, device)
        index = torch.tensor(batch, dtype=torch.int64, device=device)
        cols = experts.intermediate // 8
        if proj == "gate_proj":
            experts.gate_up_qweight[:, :, :cols].index_copy_(0, index, qweight)
            experts.gate_up_scales[:, :, : experts.intermediate].index_copy_(0, index, awq_scales.unsqueeze(1))
        elif proj == "up_proj":
            experts.gate_up_qweight[:, :, cols:].index_copy_(0, index, qweight)
            experts.gate_up_scales[:, :, experts.intermediate :].index_copy_(
                0, index, awq_scales.unsqueeze(1)
            )
        else:
            experts.down_qweight.index_copy_(0, index, qweight)
            experts.down_scales.index_copy_(0, index, awq_scales.unsqueeze(1))


@torch.no_grad()
def load_qwen4_checkpoint(model: Qwen4ForCausalLM, model_path: str, verbose: bool = False) -> None:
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
                if raw_name.startswith("mtp.") or ".visual." in raw_name:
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


def _finalize_embed_and_head(model: Qwen4ForCausalLM, pending: dict[str, torch.Tensor]) -> None:
    expected = (model.config.vocab_size, model.config.hidden_size)
    embed = pending.pop("embed_tokens.weight")
    if tuple(embed.shape) != expected:
        raise ValueError(f"embed shape {tuple(embed.shape)} does not match config {expected}")
    model.embed_tokens.data.copy_(embed.to(model.embed_tokens.device, model.embed_tokens.dtype))
    head = pending.pop("lm_head.weight")
    if tuple(head.shape) != expected:
        raise ValueError(f"lm_head shape {tuple(head.shape)} does not match config {expected}")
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
                target = moe.shared_gate_up.weight
                target[:inter].copy_(tensor.to(target.device, target.dtype))
            elif sub == "up_proj.weight":
                target = moe.shared_gate_up.weight
                target[inter:].copy_(tensor.to(target.device, target.dtype))
            elif sub == "down_proj.weight":
                target = moe.shared_down.weight
                target.copy_(tensor.to(target.device, target.dtype))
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
