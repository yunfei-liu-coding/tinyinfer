"""DFlash2 dedicated speculative draft model for Qwen4.

Architecture (``config.json`` from the DFlash2 checkpoint):

- Target-context projector: concatenated hidden taps from ``target_layer_ids``
  (``[N, K * hidden]``) -> ``fc`` -> ``hidden_norm`` -> per-layer KV projection
  into the draft KV cache (standard RMSNorm on K + NeoX RoPE).
- 5 draft layers over a block of ``block_size`` tokens (anchor + masks): each
  sublayer is wrapped by a grouped dynamic depthwise conv (``taps=2``,
  ``group_size=16``) whose coefficients come from one projection of the
  sublayer input; attention is causal GQA with a sliding window and no output
  gate; MLP is SwiGLU.
- Candidate selector: the last ``block_size - 1`` hidden rows are scored with
  the target LM head (top-k unary logits) plus a predecessor/successor codebook
  bilinear term, then walked greedily to produce draft tokens.

The draft borrows the target model's token embedding and LM head.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import tinyops
import torch
from torch import nn

from ..layers.rotary import RotaryEmbedding

__all__ = [
    "DFlash2Config",
    "DFlash2Model",
    "DFlash2State",
    "load_dflash2_checkpoint",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class DFlash2Config:
    """DFlash2 draft model configuration parsed from ``config.json``."""

    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 1048576
    rope_theta: float = 10000000.0
    sliding_window: int = 2048
    use_sliding_window: bool = True
    is_causal: bool = True
    block_size: int = 8
    mask_token_id: int = 0
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    output_multiplier: float = 1.0
    final_logit_softcapping: float | None = None
    target_layer_ids: list[int] = field(default_factory=list)
    use_gemma_norm: bool = False
    shift_label: bool = False

    @property
    def num_taps(self) -> int:
        return len(self.target_layer_ids)

    @property
    def num_draft_tokens(self) -> int:
        return max(0, self.block_size - 1)

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def conv_num_groups(self) -> int:
        return self.hidden_size // self.conv_group_size if self.conv_group_size > 0 else 0

    @property
    def conv_proj_out(self) -> int:
        return 2 * self.conv_kernel_size * self.conv_num_groups

    @classmethod
    def from_pretrained(cls, model_path: str) -> DFlash2Config:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, raw: dict) -> DFlash2Config:
        df = raw.get("dflash_config") or {}
        rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
        block_size = int(df.get("block_size", raw.get("block_size", 8)))
        head_dim = int(raw.get("head_dim") or int(raw["hidden_size"]) // int(raw["num_attention_heads"]))
        config = cls(
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=head_dim,
            vocab_size=int(raw.get("vocab_size", raw.get("draft_vocab_size", 248320))),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 1048576)),
            rope_theta=float(rope.get("rope_theta", raw.get("rope_theta", 10000000.0))),
            sliding_window=int(raw.get("sliding_window", 2048)),
            use_sliding_window=bool(raw.get("use_sliding_window", True)),
            is_causal=bool(raw.get("is_causal", True)),
            block_size=block_size,
            mask_token_id=int(df.get("mask_token_id", 0)),
            conv_kernel_size=int(df.get("conv_kernel_size", 0)),
            conv_group_size=int(df.get("conv_group_size", 0)),
            selector_rank=int(df.get("selector_rank", 0)),
            selector_top_k=int(df.get("selector_top_k", 16)),
            output_multiplier=float(df.get("output_multiplier", 1.0)),
            final_logit_softcapping=(
                float(df["final_logit_softcapping"])
                if df.get("final_logit_softcapping") is not None
                else None
            ),
            target_layer_ids=[int(i) for i in (df.get("target_layer_ids") or [])],
            use_gemma_norm=bool(raw.get("use_gemma_norm", False)),
            shift_label=bool(df.get("shift_label", raw.get("shift_label", False))),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.hidden_size <= 0 or self.hidden_size % 8 != 0:
            raise ValueError("DFlash2 hidden_size must be positive and divisible by 8")
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError(f"DFlash2 head_dim must be positive and even, got {self.head_dim}")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("DFlash2 attention head counts must be divisible")
        if self.block_size < 2:
            raise ValueError("DFlash2 block_size must be >= 2")
        if not (0 <= self.mask_token_id < self.vocab_size):
            raise ValueError("DFlash2 mask_token_id out of vocab range")
        if not self.target_layer_ids:
            raise ValueError("DFlash2 target_layer_ids must not be empty")
        if self.conv_kernel_size > 0 and (
            self.conv_group_size <= 0 or self.hidden_size % self.conv_group_size != 0
        ):
            raise ValueError("DFlash2 conv_group_size must divide hidden_size")
        if self.selector_rank <= 0 or self.selector_top_k <= 0:
            raise ValueError("DFlash2 selector requires positive selector_rank and selector_top_k")

    def weight_bytes(self, elem_bytes: int = 2) -> int:
        """Approximate parameter bytes of the draft checkpoint."""
        hidden = self.hidden_size
        inter = self.intermediate_size
        q_dim = self.q_dim
        kv_dim = self.kv_dim
        total = self.num_taps * hidden * hidden  # fc
        total += 2 * hidden  # hidden_norm + norm
        total += hidden * self.selector_rank + 2 * self.vocab_size * self.selector_rank
        per_layer = 2 * hidden  # norms
        per_layer += 2 * q_dim * hidden + 2 * kv_dim * hidden + q_dim * hidden
        per_layer += 2 * q_dim  # q_norm + k_norm (head_dim * heads)
        per_layer += 3 * inter * hidden
        if self.conv_kernel_size > 0:
            per_layer += 2 * (2 * self.conv_kernel_size * hidden + self.conv_proj_out * hidden)
        total += self.num_hidden_layers * per_layer
        return total * elem_bytes

    def weight_bytes_quantized(self) -> int:
        """Parameter + scale bytes after W8A8 linear and int8 codebook conversion."""
        hidden = self.hidden_size
        inter = self.intermediate_size
        q_dim = self.q_dim
        kv_dim = self.kv_dim

        def lin(in_f: int, out_f: int) -> int:
            return in_f * out_f + out_f * 4

        total = lin(self.num_taps * hidden, hidden)  # fc
        total += 2 * hidden * 2  # hidden_norm + norm
        total += lin(hidden, self.selector_rank)
        total += 2 * (self.vocab_size * self.selector_rank + self.vocab_size * 4)
        per_layer = 2 * hidden * 2
        per_layer += lin(hidden, q_dim) + 2 * lin(hidden, kv_dim) + lin(q_dim, hidden)
        per_layer += 2 * self.head_dim * 2
        per_layer += 2 * lin(hidden, inter) + lin(inter, hidden)
        if self.conv_kernel_size > 0:
            per_layer += 2 * (
                2 * self.conv_kernel_size * hidden * 2 + lin(hidden, self.conv_proj_out)
            )
        total += self.num_hidden_layers * per_layer
        return total


# ---------------------------------------------------------------------------
# Small tensor helpers
# ---------------------------------------------------------------------------


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    shape = x.shape
    flat = x.reshape(-1, shape[-1]).contiguous()
    out = tinyops.rmsnorm(flat, weight.contiguous(), eps)
    return out.view(shape)


def _grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    *,
    out_fp32: bool = False,
) -> torch.Tensor:
    """Dynamic grouped depthwise conv across one draft block.

    ``x`` is ``[B, hidden]``, ``delta`` is ``[B, taps * num_groups]`` and
    ``base`` is ``[taps, hidden]``. Row ``i`` only looks back at ``i - tap``
    within the same block (``i >= tap``).
    """
    batch = x.shape[0]
    blocks = x.to(torch.float32).view(batch, num_groups, group_size)
    delta_f = delta.to(torch.float32).view(batch, taps, num_groups, 1)
    base_f = base.to(torch.float32).view(1, taps, num_groups, group_size)
    coeffs = base_f + delta_f
    out = coeffs[:, 0] * blocks
    for tap in range(1, taps):
        if batch > tap:
            out[tap:].addcmul_(coeffs[tap:, tap], blocks[: batch - tap])
    out = out.view(batch, -1)
    return out if out_fp32 else out.to(x.dtype)


# ---------------------------------------------------------------------------
# Modules (names mirror the checkpoint tensor layout)
# ---------------------------------------------------------------------------


class DFlash2RMSNorm(nn.Module):
    def __init__(self, hidden: int, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(hidden, dtype=dtype, device=device), requires_grad=False
        )

    def forward(self, x: torch.Tensor, eps: float) -> torch.Tensor:
        return _rmsnorm(x, self.weight, eps)


class DFlash2Linear(nn.Module):
    """Linear layer stored as BF16 or per-channel symmetric W8A8 int8."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dtype: torch.dtype,
        device: torch.device,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.quantized = bool(quantized)
        if self.quantized:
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

    def load_weight(self, weight: torch.Tensor) -> None:
        if self.weight_q is not None:
            w = weight.to(torch.float32)
            scale = w.abs().amax(dim=1) / 127.0
            inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
            q = torch.round(w * inv[:, None]).clamp(-127, 127).to(torch.int8)
            self.weight_q.copy_(q.to(self.weight_q.device))
            self.weight_scale.copy_(scale.to(self.weight_scale.device))
            return
        self.weight.data.copy_(weight.to(self.weight.device, self.weight.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight_q is not None:
            x_q, x_scale = tinyops.quantize_per_token(x.contiguous())
            return tinyops.linear_w8a8(
                x_q, x_scale, self.weight_q, self.weight_scale, None, out_dtype=x.dtype
            )
        return tinyops.linear(x.contiguous(), self.weight)

    def forward_quantized(
        self, x_q: torch.Tensor, x_scale: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """Run a W8A8 linear on an already-quantized activation."""
        assert self.weight_q is not None
        return tinyops.linear_w8a8(
            x_q, x_scale, self.weight_q, self.weight_scale, None, out_dtype=out_dtype
        )

    def convert_to_w8a8(self) -> None:
        if self.weight is None or self.weight_q is not None:
            return
        w = self.weight.data.to(torch.float32)
        max_abs = w.abs().amax(dim=1)
        scale = max_abs / 127.0
        inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
        q = torch.round(w * inv[:, None]).clamp(-127, 127).to(torch.int8)
        device = self.weight.device
        self.weight = None
        self.register_buffer("weight_q", q.contiguous().to(device), persistent=False)
        self.register_buffer(
            "weight_scale", scale.to(torch.float32).contiguous().to(device), persistent=False
        )


class DFlash2GroupedConv(nn.Module):
    def __init__(
        self,
        hidden: int,
        taps: int,
        group_size: int,
        dtype: torch.dtype,
        device: torch.device,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.taps = int(taps)
        self.group_size = int(group_size)
        self.num_groups = self.hidden // self.group_size
        base = torch.zeros(2, self.taps, self.hidden, dtype=dtype, device=device)
        base[:, 0] = 1.0
        self.base_kernel = nn.Parameter(base, requires_grad=False)
        self.kernel_projection = DFlash2Linear(
            self.hidden, 2 * self.taps * self.num_groups, dtype, device, quantized
        )


class DFlash2Attention(nn.Module):
    def __init__(
        self,
        config: DFlash2Config,
        dtype: torch.dtype,
        device: torch.device,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        q_dim = config.q_dim
        kv_dim = config.kv_dim
        self.q_proj = DFlash2Linear(hidden, q_dim, dtype, device, quantized)
        self.k_proj = DFlash2Linear(hidden, kv_dim, dtype, device, quantized)
        self.v_proj = DFlash2Linear(hidden, kv_dim, dtype, device, quantized)
        self.o_proj = DFlash2Linear(q_dim, hidden, dtype, device, quantized)
        self.q_norm = DFlash2RMSNorm(config.head_dim, dtype, device)
        self.k_norm = DFlash2RMSNorm(config.head_dim, dtype, device)


class DFlash2MLP(nn.Module):
    def __init__(
        self,
        config: DFlash2Config,
        dtype: torch.dtype,
        device: torch.device,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        inter = config.intermediate_size
        self.gate_proj = DFlash2Linear(hidden, inter, dtype, device, quantized)
        self.up_proj = DFlash2Linear(hidden, inter, dtype, device, quantized)
        self.down_proj = DFlash2Linear(inter, hidden, dtype, device, quantized)


class DFlash2Layer(nn.Module):
    def __init__(
        self,
        config: DFlash2Config,
        dtype: torch.dtype,
        device: torch.device,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.input_layernorm = DFlash2RMSNorm(hidden, dtype, device)
        self.post_attention_layernorm = DFlash2RMSNorm(hidden, dtype, device)
        self.self_attn = DFlash2Attention(config, dtype, device, quantized)
        self.mlp = DFlash2MLP(config, dtype, device, quantized)
        if config.conv_kernel_size > 0:
            self.attention_conv = DFlash2GroupedConv(
                hidden, config.conv_kernel_size, config.conv_group_size, dtype, device, quantized
            )
            self.mlp_conv = DFlash2GroupedConv(
                hidden, config.conv_kernel_size, config.conv_group_size, dtype, device, quantized
            )
        else:
            self.attention_conv = None
            self.mlp_conv = None


class DFlash2CandidateSelector(nn.Module):
    def __init__(
        self,
        config: DFlash2Config,
        dtype: torch.dtype,
        device: torch.device,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        self.quantized = bool(quantized)
        self.hidden_projection = DFlash2Linear(
            config.hidden_size, config.selector_rank, dtype, device, quantized
        )
        if self.quantized:
            self.predecessor_codebook = None
            self.successor_codebook = None
            self.register_buffer(
                "predecessor_q",
                torch.empty(
                    config.vocab_size, config.selector_rank, dtype=torch.int8, device=device
                ),
                persistent=False,
            )
            self.register_buffer(
                "predecessor_scale",
                torch.empty(config.vocab_size, dtype=torch.float32, device=device),
                persistent=False,
            )
            self.register_buffer(
                "successor_q",
                torch.empty(
                    config.vocab_size, config.selector_rank, dtype=torch.int8, device=device
                ),
                persistent=False,
            )
            self.register_buffer(
                "successor_scale",
                torch.empty(config.vocab_size, dtype=torch.float32, device=device),
                persistent=False,
            )
        else:
            self.predecessor_codebook = nn.Parameter(
                torch.empty(config.vocab_size, config.selector_rank, dtype=dtype, device=device),
                requires_grad=False,
            )
            self.successor_codebook = nn.Parameter(
                torch.empty(config.vocab_size, config.selector_rank, dtype=dtype, device=device),
                requires_grad=False,
            )
            self.register_buffer("predecessor_q", None, persistent=False)
            self.register_buffer("predecessor_scale", None, persistent=False)
            self.register_buffer("successor_q", None, persistent=False)
            self.register_buffer("successor_scale", None, persistent=False)

    def load_codebook(self, name: str, weight: torch.Tensor) -> None:
        w = weight.to(torch.float32)
        scale = w.abs().amax(dim=1) / 127.0
        inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
        q = torch.round(w * inv[:, None]).clamp(-127, 127).to(torch.int8)
        short = "predecessor" if name == "predecessor" else "successor"
        q_buf = getattr(self, f"{short}_q")
        s_buf = getattr(self, f"{short}_scale")
        q_buf.copy_(q.to(q_buf.device))
        s_buf.copy_(scale.to(s_buf.device))

    def convert_to_int8(self) -> None:
        if self.predecessor_q is not None:
            return
        for name, short in (
            ("predecessor_codebook", "predecessor"),
            ("successor_codebook", "successor"),
        ):
            weight = getattr(self, name).data
            w = weight.to(torch.float32)
            scale = w.abs().amax(dim=1) / 127.0
            inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
            q = torch.round(w * inv[:, None]).clamp(-127, 127).to(torch.int8)
            setattr(self, name, None)
            self.register_buffer(f"{short}_q", q.contiguous(), persistent=False)
            self.register_buffer(
                f"{short}_scale", scale.to(torch.float32).contiguous(), persistent=False
            )

    def predecessor_rows(self, ids: torch.Tensor) -> torch.Tensor:
        if self.predecessor_q is not None:
            rows = torch.index_select(self.predecessor_q, 0, ids).to(torch.float32)
            scale = torch.index_select(self.predecessor_scale, 0, ids)
            return rows * scale.unsqueeze(-1)
        return torch.index_select(self.predecessor_codebook, 0, ids).to(torch.float32)

    def successor_rows(self, ids: torch.Tensor) -> torch.Tensor:
        if self.successor_q is not None:
            rows = torch.index_select(self.successor_q, 0, ids).to(torch.float32)
            scale = torch.index_select(self.successor_scale, 0, ids)
            return rows * scale.unsqueeze(-1)
        return torch.index_select(self.successor_codebook, 0, ids).to(torch.float32)


class DFlash2Model(nn.Module):
    def __init__(
        self,
        config: DFlash2Config,
        dtype: torch.dtype,
        device: torch.device,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.dtype = dtype
        self.device = device
        self.quantized = bool(quantized)
        self.eps = config.rms_norm_eps
        hidden = config.hidden_size
        self.fc = DFlash2Linear(config.num_taps * hidden, hidden, dtype, device, quantized)
        self.hidden_norm = DFlash2RMSNorm(hidden, dtype, device)
        self.norm = DFlash2RMSNorm(hidden, dtype, device)
        self.layers = nn.ModuleList(
            [
                DFlash2Layer(config, dtype, device, quantized)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.candidate_selector = DFlash2CandidateSelector(config, dtype, device, quantized)
        self.rotary = RotaryEmbedding(
            config.head_dim, config.rope_theta, config.max_position_embeddings, device=device
        )
        self._position_capacity = 0

    # -- weights -----------------------------------------------------------

    def ensure_position_capacity(self, length: int) -> None:
        if length > self._position_capacity:
            self.rotary.ensure_capacity(length)
            self._position_capacity = length

    def convert_to_w8a8(self) -> int:
        """Convert dense linears to W8A8 and the selector codebooks to int8 rows."""
        converted = 0
        for module in self.modules():
            if isinstance(module, DFlash2Linear):
                module.convert_to_w8a8()
                converted += 1
        self.candidate_selector.convert_to_int8()
        return converted

    # -- runtime state -----------------------------------------------------

    def new_state(self, max_seq_len: int) -> DFlash2State:
        return DFlash2State(self.config, self.dtype, self.device, max_seq_len)

    # -- target context projection ----------------------------------------

    @torch.no_grad()
    def commit_taps(
        self,
        state: DFlash2State,
        taps: torch.Tensor,
        start_pos: int | torch.Tensor,
    ) -> None:
        """Project target taps ``[rows, num_taps * hidden]`` into the draft KV cache."""
        rows = int(taps.shape[0])
        if rows == 0:
            return
        if isinstance(start_pos, torch.Tensor):
            positions = start_pos.to(torch.int64).reshape(1) + state.index_rows[:rows]
        else:
            start_pos = int(start_pos)
            if rows > state.max_seq_len or start_pos < 0 or start_pos + rows > state.max_seq_len:
                raise ValueError(
                    f"DFlash2 commit range [{start_pos}, {start_pos + rows}) exceeds "
                    f"max_seq_len={state.max_seq_len}"
                )
            self.ensure_position_capacity(start_pos + rows)
            positions = start_pos + state.index_rows[:rows]
        ctx = self.hidden_norm(self.fc(taps.contiguous()), self.eps)
        cos = torch.index_select(self.rotary.cos_cache, 0, positions)
        sin = torch.index_select(self.rotary.sin_cache, 0, positions)
        config = self.config
        for layer_id, layer in enumerate(self.layers):
            attn = layer.self_attn
            k = attn.k_proj(ctx).view(rows, config.num_key_value_heads, config.head_dim)
            v = attn.v_proj(ctx).view(rows, config.num_key_value_heads, config.head_dim)
            k = _rmsnorm(k, attn.k_norm.weight, self.eps)
            k = tinyops.apply_rope(k, k, cos, sin)[1]
            state.k_cache[layer_id].index_copy_(0, positions, k)
            state.v_cache[layer_id].index_copy_(0, positions, v)
        if isinstance(start_pos, int):
            state.length = start_pos + rows

    # -- draft block forward ----------------------------------------------

    def _block_attention(
        self,
        layer_id: int,
        state: DFlash2State,
        q: torch.Tensor,
        k_blk: torch.Tensor,
        v_blk: torch.Tensor,
        prefix_t: torch.Tensor,
        cu_q: torch.Tensor,
        cu_k: torch.Tensor,
    ) -> torch.Tensor:
        block = q.shape[0]
        if state.k_cache[layer_id].is_cuda and prefix_t.dtype in (torch.int32, torch.int64):
            tinyops.dflash2_block_write_kv(
                state.k_cache[layer_id],
                state.v_cache[layer_id],
                k_blk.contiguous(),
                v_blk.contiguous(),
                prefix_t.reshape(1).contiguous(),
            )
        else:
            positions = prefix_t + state.q_index[:block]
            state.k_cache[layer_id].index_copy_(0, positions, k_blk)
            state.v_cache[layer_id].index_copy_(0, positions, v_blk)
        out = tinyops.attention_prefill(
            q.contiguous(),
            state.k_cache[layer_id],
            state.v_cache[layer_id],
            is_causal=True,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
        )
        return out.reshape(block, self.config.q_dim)

    def _conv_add_norm(
        self,
        x: torch.Tensor,
        delta: torch.Tensor,
        base: torch.Tensor,
        norm_weight: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        config = self.config
        taps = config.conv_kernel_size
        ng = config.conv_num_groups
        side = taps * ng
        return tinyops.dflash2_conv_add_norm(
            x.contiguous(),
            delta.contiguous(),
            base.contiguous(),
            residual.contiguous(),
            norm_weight.contiguous(),
            ng,
            config.conv_group_size,
            taps,
            self.eps,
            side,
        )

    @torch.no_grad()
    def forward_block(
        self,
        state: DFlash2State,
        embed_tokens: torch.Tensor,
        lm_head: nn.Module,
        block_ids: torch.Tensor,
        prefix_t: torch.Tensor,
        *,
        embed_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one draft block (CUDA-graph safe) and return greedy draft tokens.

        ``block_ids`` holds ``[anchor, mask, ...]`` with length ``k + 1`` where
        ``k`` is the number of draft tokens to predict. Because both the grouped
        conv and the causal attention only look backwards inside the block,
        rows ``0..k`` are identical to a full ``block_size`` forward. When
        ``embed_buf`` is provided the caller pre-filled the block embeddings
        (host-offloaded embedding table path).
        """
        config = self.config
        block = int(block_ids.shape[0])
        num_pred = block - 1
        if not (1 <= num_pred <= config.num_draft_tokens):
            raise ValueError(f"invalid DFlash2 draft token count {num_pred}")
        if embed_buf is not None:
            residual = embed_buf
        else:
            residual = tinyops.embedding(embed_tokens, block_ids)
        positions = prefix_t.to(torch.int64).reshape(1) + state.q_index[:block]
        cos = torch.index_select(self.rotary.cos_cache, 0, positions)
        sin = torch.index_select(self.rotary.sin_cache, 0, positions)
        k_end = prefix_t.to(torch.int64).reshape(1) + block
        if config.use_sliding_window and config.sliding_window > 0:
            k_start = torch.clamp(k_end - config.sliding_window, min=0)
        else:
            k_start = torch.zeros_like(k_end)
        cu_k = torch.cat([k_start, k_end], dim=0).to(torch.int32)
        cu_q = state.q_cu_by_m[block]
        h = _rmsnorm(residual, self.layers[0].input_layernorm.weight, self.eps)
        taps = config.conv_kernel_size
        ng = config.conv_num_groups
        gs = config.conv_group_size
        for layer_id, layer in enumerate(self.layers):
            attn = layer.self_attn
            if taps > 0:
                attn_delta = layer.attention_conv.kernel_projection(h)
                h_in = tinyops.dflash2_grouped_conv(
                    h.contiguous(),
                    attn_delta.contiguous(),
                    layer.attention_conv.base_kernel[0].contiguous(),
                    ng,
                    gs,
                    taps,
                    0,
                )
            else:
                attn_delta = None
                h_in = h
            if (
                attn.q_proj.weight_q is not None
                and attn.k_proj.weight_q is not None
                and attn.v_proj.weight_q is not None
            ):
                h_q, h_scale = tinyops.quantize_per_token(h_in.contiguous())
                q = attn.q_proj.forward_quantized(h_q, h_scale, h_in.dtype)
                k = attn.k_proj.forward_quantized(h_q, h_scale, h_in.dtype)
                v = attn.v_proj.forward_quantized(h_q, h_scale, h_in.dtype)
            else:
                q = attn.q_proj(h_in)
                k = attn.k_proj(h_in)
                v = attn.v_proj(h_in)
            q = q.view(block, config.num_attention_heads, config.head_dim)
            k = k.view(block, config.num_key_value_heads, config.head_dim)
            v = v.view(block, config.num_key_value_heads, config.head_dim)
            q = _rmsnorm(q, attn.q_norm.weight, self.eps)
            k = _rmsnorm(k, attn.k_norm.weight, self.eps)
            q, k = tinyops.apply_rope(q, k, cos, sin)
            attn_out = self._block_attention(
                layer_id, state, q, k, v, prefix_t, cu_q, cu_k
            )
            o = attn.o_proj(attn_out)
            if taps > 0:
                h, residual = self._conv_add_norm(
                    o,
                    attn_delta,
                    layer.attention_conv.base_kernel[1],
                    layer.post_attention_layernorm.weight,
                    residual,
                )
            else:
                updated = (residual.to(torch.float32) + o.to(torch.float32)).to(self.dtype)
                residual = updated
                h = _rmsnorm(updated, layer.post_attention_layernorm.weight, self.eps)
            if taps > 0:
                mlp_delta = layer.mlp_conv.kernel_projection(h)
                h_in = tinyops.dflash2_grouped_conv(
                    h.contiguous(),
                    mlp_delta.contiguous(),
                    layer.mlp_conv.base_kernel[0].contiguous(),
                    ng,
                    gs,
                    taps,
                    0,
                )
            else:
                mlp_delta = None
                h_in = h
            if (
                layer.mlp.gate_proj.weight_q is not None
                and layer.mlp.up_proj.weight_q is not None
            ):
                h_q, h_scale = tinyops.quantize_per_token(h_in.contiguous())
                gate = layer.mlp.gate_proj.forward_quantized(h_q, h_scale, h_in.dtype)
                up = layer.mlp.up_proj.forward_quantized(h_q, h_scale, h_in.dtype)
            else:
                gate = layer.mlp.gate_proj(h_in)
                up = layer.mlp.up_proj(h_in)
            if layer.mlp.down_proj.weight_q is not None:
                act_q, act_scale = tinyops.silu_and_mul_quant(gate.contiguous(), up.contiguous())
                mlp_out = layer.mlp.down_proj.forward_quantized(act_q, act_scale, gate.dtype)
            else:
                mlp_out = layer.mlp.down_proj(
                    tinyops.silu_and_mul(gate.contiguous(), up.contiguous())
                )
            if taps > 0:
                next_norm = (
                    self.layers[layer_id + 1].input_layernorm.weight
                    if layer_id + 1 < config.num_hidden_layers
                    else self.norm.weight
                )
                h, residual = self._conv_add_norm(
                    mlp_out,
                    mlp_delta,
                    layer.mlp_conv.base_kernel[1],
                    next_norm,
                    residual,
                )
            else:
                updated = (residual.to(torch.float32) + mlp_out.to(torch.float32)).to(self.dtype)
                residual = updated
                next_norm = (
                    self.layers[layer_id + 1].input_layernorm.weight
                    if layer_id + 1 < config.num_hidden_layers
                    else self.norm.weight
                )
                h = _rmsnorm(updated, next_norm, self.eps)
        pred_hidden = h[:num_pred] if config.shift_label else h[1 : 1 + num_pred]
        logits = lm_head(pred_hidden)
        if config.output_multiplier != 1.0 or config.final_logit_softcapping:
            logits = logits.to(torch.float32)
            if config.output_multiplier != 1.0:
                logits = logits * config.output_multiplier
            if config.final_logit_softcapping:
                cap = float(config.final_logit_softcapping)
                logits = torch.tanh(logits / cap) * cap
            unary, cand_ids = torch.topk(logits, config.selector_top_k, dim=-1)
        else:
            # topk on bf16 logits is order-equivalent to fp32 (conversion is
            # exact); only the small selected values need the fp32 cast.
            unary, cand_ids = torch.topk(logits, config.selector_top_k, dim=-1)
            unary = unary.to(torch.float32)
        selector = self.candidate_selector
        h_sel = selector.hidden_projection(pred_hidden).to(torch.float32)
        # Slot 0: predecessor is the verified anchor token.
        anchor_t = block_ids[:1]
        if selector.predecessor_q is not None:
            return tinyops.dflash2_selector_walk(
                unary.to(torch.float32).contiguous(),
                cand_ids.to(torch.int64).contiguous(),
                h_sel.contiguous(),
                selector.predecessor_q,
                selector.predecessor_scale,
                selector.successor_q,
                selector.successor_scale,
                anchor_t.to(torch.int64).contiguous(),
            )
        pred0 = selector.predecessor_rows(anchor_t).squeeze(0) * h_sel[0]
        succ0 = selector.successor_rows(cand_ids[0])
        scores0 = unary[0] + (succ0 * pred0.unsqueeze(0)).sum(dim=-1)
        idx = torch.argmax(scores0).reshape(1)
        tokens = [torch.index_select(cand_ids[0], 0, idx)]
        for slot in range(1, num_pred):
            pred = selector.predecessor_rows(tokens[-1]).squeeze(0) * h_sel[slot]
            succ = selector.successor_rows(cand_ids[slot])
            scores = unary[slot] + (succ * pred.unsqueeze(0)).sum(dim=-1)
            idx = torch.argmax(scores).reshape(1)
            tokens.append(torch.index_select(cand_ids[slot], 0, idx))
        return torch.cat(tokens, dim=0).to(torch.int64)

    @torch.no_grad()
    def propose(
        self,
        state: DFlash2State,
        embed_tokens: torch.Tensor,
        lm_head: nn.Module,
        anchor: int,
        prefix_len: int,
        num_draft_tokens: int | None = None,
    ) -> torch.Tensor:
        """Eager wrapper around :meth:`forward_block` for a single anchor token."""
        config = self.config
        k = config.num_draft_tokens if num_draft_tokens is None else int(num_draft_tokens)
        if not (1 <= k <= config.num_draft_tokens):
            raise ValueError(f"invalid DFlash2 draft token count {k}")
        block = k + 1
        self.ensure_position_capacity(int(prefix_len) + block)
        ids = torch.full(
            (block,), config.mask_token_id, dtype=torch.int64, device=self.device
        )
        ids[0] = int(anchor)
        prefix_t = torch.tensor([int(prefix_len)], dtype=torch.int64, device=self.device)
        return self.forward_block(state, embed_tokens, lm_head, ids, prefix_t)


class DFlash2State:
    """Draft KV cache: committed positions plus block scratch slots at the end."""

    def __init__(
        self, config: DFlash2Config, dtype: torch.dtype, device: torch.device, max_seq_len: int
    ) -> None:
        self.max_seq_len = int(max_seq_len)
        self.length = 0
        self.block_size = config.block_size
        self.device = device
        total = self.max_seq_len + self.block_size
        shape = (
            config.num_hidden_layers,
            total,
            config.num_key_value_heads,
            config.head_dim,
        )
        self.k_cache = torch.zeros(shape, dtype=dtype, device=device)
        self.v_cache = torch.zeros(shape, dtype=dtype, device=device)
        self.index_rows = torch.arange(
            total, dtype=torch.int64, device=device
        )
        self.q_index = torch.arange(
            self.block_size, dtype=torch.int64, device=device
        )
        self.q_cu_by_m = {
            m: torch.tensor([0, m], dtype=torch.int32, device=device)
            for m in range(2, self.block_size + 1)
        }


def _resolve_dflash2_linear(draft: DFlash2Model, name: str) -> DFlash2Linear | None:
    if name == "fc.weight":
        return draft.fc
    if name == "candidate_selector.hidden_projection.weight":
        return draft.candidate_selector.hidden_projection
    parts = name.split(".")
    if len(parts) == 5 and parts[0] == "layers" and parts[4] == "weight":
        layer = draft.layers[int(parts[1])]
        if parts[2] == "self_attn" and parts[3] in ("q_proj", "k_proj", "v_proj", "o_proj"):
            return getattr(layer.self_attn, parts[3])
        if parts[2] == "mlp" and parts[3] in ("gate_proj", "up_proj", "down_proj"):
            return getattr(layer.mlp, parts[3])
        if parts[2] in ("attention_conv", "mlp_conv") and parts[3] == "kernel_projection":
            conv = getattr(layer, parts[2])
            return None if conv is None else conv.kernel_projection
    return None


@torch.no_grad()
def load_dflash2_checkpoint(draft: DFlash2Model, model_path: str, verbose: bool = False) -> None:
    """Load a DFlash2 checkpoint (``model.safetensors``) into ``draft``.

    BF16 drafts copy floating-point tensors directly; quantized drafts quantize
    each dense linear / codebook on the fly from CPU, avoiding a BF16 GPU peak.
    """
    from safetensors import safe_open

    files = sorted(f for f in os.listdir(model_path) if f.endswith(".safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors files found in {model_path}")
    if draft.quantized:
        params = dict(draft.named_parameters())
        expected_names = set(params)
        expected_names.update(
            {
                "fc.weight",
                "candidate_selector.hidden_projection.weight",
                "candidate_selector.predecessor_codebook",
                "candidate_selector.successor_codebook",
            }
        )
        for layer_id, layer in enumerate(draft.layers):
            projs = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
            projs += ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
            if layer.attention_conv is not None:
                projs += ["attention_conv.kernel_projection", "mlp_conv.kernel_projection"]
            for proj in projs:
                expected_names.add(f"layers.{layer_id}.{proj}.weight")
    else:
        expected = dict(draft.state_dict())
        expected_names = set(expected)
    seen: set[str] = set()
    for filename in files:
        path = os.path.join(model_path, filename)
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():  # noqa: SIM118
                if name not in expected_names:
                    raise KeyError(f"unexpected DFlash2 checkpoint tensor: {name}")
                tensor = handle.get_tensor(name)
                if draft.quantized:
                    linear = _resolve_dflash2_linear(draft, name)
                    if linear is not None:
                        if tuple(tensor.shape) != (
                            linear.out_features,
                            linear.in_features,
                        ):
                            raise ValueError(
                                f"DFlash2 tensor {name} shape mismatch: "
                                f"{tuple(tensor.shape)} vs "
                                f"({linear.out_features}, {linear.in_features})"
                            )
                        linear.load_weight(tensor)
                    elif name in (
                        "candidate_selector.predecessor_codebook",
                        "candidate_selector.successor_codebook",
                    ):
                        expected_shape = (
                            draft.config.vocab_size,
                            draft.config.selector_rank,
                        )
                        if tuple(tensor.shape) != expected_shape:
                            raise ValueError(
                                f"DFlash2 tensor {name} shape mismatch: "
                                f"{tuple(tensor.shape)} vs {expected_shape}"
                            )
                        short = "predecessor" if "predecessor" in name else "successor"
                        draft.candidate_selector.load_codebook(short, tensor)
                    else:
                        target = params[name]
                        if tuple(tensor.shape) != tuple(target.shape):
                            raise ValueError(
                                f"DFlash2 tensor {name} shape mismatch: "
                                f"{tuple(tensor.shape)} vs {tuple(target.shape)}"
                            )
                        target.copy_(tensor.to(device=target.device, dtype=target.dtype))
                else:
                    target = expected[name]
                    if tuple(tensor.shape) != tuple(target.shape):
                        raise ValueError(
                            f"DFlash2 tensor {name} shape mismatch: "
                            f"{tuple(tensor.shape)} vs {tuple(target.shape)}"
                        )
                    target.copy_(tensor.to(device=target.device, dtype=target.dtype))
                seen.add(name)
                del tensor
        if verbose:
            print(f"loaded DFlash2 weights: {filename}", flush=True)
    missing = sorted(expected_names - seen)
    if missing:
        raise KeyError(f"missing DFlash2 checkpoint tensors: {missing[:8]}")
