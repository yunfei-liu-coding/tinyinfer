"""Qwen3.5 dense text model (Qwen3.5-4B: 24 GatedDeltaNet + 8 full-attention layers)."""
from __future__ import annotations

from collections.abc import Iterable

import tinyops
import torch
from torch import nn

from ..cache.gdn_state_pool import GDNStatePool
from ..cache.kv_pool import KVCachePool
from ..config import ModelConfig
from ..executor.forward_batch import ForwardBatch
from ..layers.attention import Qwen3_5Attention
from ..layers.linear import (
    LinearBase,
    MergedColumnParallelLinear,
    ParallelLMHead,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from ..layers.linear_attn import Qwen3_5GatedDeltaNet
from ..layers.norm import GemmaRMSNorm
from ..layers.rotary import RotaryEmbedding
from ..parallel.context import get_parallel
from ..parallel.pp import PPProxyTensors, make_pp_layers
from ..utils.weights import default_weight_loader
from .base import BaseModel

# (merged parameter name, checkpoint tensor name, shard id inside the merged weight)
_STACKED_WEIGHT_MAPPING = (
    ("qkv_proj", "q_proj", 0),
    ("qkv_proj", "k_proj", 1),
    ("qkv_proj", "v_proj", 2),
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
    ("in_proj_qkvz", "in_proj_qkv", 0),
    ("in_proj_qkvz", "in_proj_z", 1),
    ("in_proj_ba", "in_proj_b", 0),
    ("in_proj_ba", "in_proj_a", 1),
)


def canonical_weight_name(name: str, tie_word_embeddings: bool) -> str | None:
    """Map a checkpoint tensor name to a local parameter name (None = skip).

    Qwen3.5-4B is a VL checkpoint: text weights live under
    ``model.language_model.``; ``model.visual.*``, ``mtp.*`` and
    ``rotary_emb.inv_freq`` are not part of the text model.
    """
    if name.startswith("mtp.") or "visual" in name or "rotary_emb.inv_freq" in name:
        return None
    if name.startswith("model.language_model."):
        name = name[len("model.language_model."):]
    elif name.startswith("language_model."):
        name = name[len("language_model."):]
    elif name.startswith("model."):
        name = name[len("model."):]
    if name.startswith("lm_head.") and tie_word_embeddings:
        return None
    return name


def _normalize_quantization(value: str | None) -> str | None:
    if value in (None, "", "none"):
        return None
    if value in ("w8a8", "fp8"):
        return value
    raise ValueError(f"unsupported quantization: {value!r} (supported: 'w8a8', 'fp8')")


class Qwen3_5MLP(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size, config.intermediate_size],
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def forward_quantized(
        self,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """W8A8 path on an already-quantized activation (fused norm + quant)."""
        gate_up = self.gate_up_proj.forward_quantized(x_q, x_scale, out_dtype=out_dtype)
        gate, up = gate_up.split(self.gate_up_proj.output_sizes, dim=-1)
        activated_q, activated_scale = tinyops.silu_and_mul_quant(
            gate.contiguous(), up.contiguous()
        )
        return self.down_proj.forward_quantized(activated_q, activated_scale, out_dtype=out_dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.gate_up_proj.is_quantized and self.gate_up_proj.quantization == "w8a8":
            # W8A8: one int8 GEMM over the merged gate|up weight, then fused SwiGLU + quant.
            x_q, x_scale = tinyops.quantize_per_token(hidden_states.contiguous())
            return self.forward_quantized(x_q, x_scale, hidden_states.dtype)
        if self.gate_up_proj.is_quantized and self.gate_up_proj.quantization == "fp8":
            # FP8: fused activation quant + merged gate|up GEMM + SwiGLU epilogue.
            hidden = hidden_states.contiguous()
            activated = tinyops.fp8_scaled_mm_quant_silu_mul(
                hidden.reshape(-1, hidden.shape[-1]),
                self.gate_up_proj.weight_q,
                self.gate_up_proj.weight_scale,
                self.gate_up_proj.bias,
                out_dtype=hidden_states.dtype,
            )
            activated = activated.reshape(*hidden_states.shape[:-1], activated.shape[-1])
            return self.down_proj(activated)
        gate_up = self.gate_up_proj(hidden_states)
        activated = tinyops.gated_activation(gate_up, "silu")
        return self.down_proj(activated)


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.layer_type = config.layer_types[layer_id]
        self.quantization = quantization
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(
                config, layer_id, dtype, device, quantization=quantization
            )
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(
                config, layer_id, dtype, device, quantization=quantization
            )
        else:
            raise ValueError(f"unknown layer type: {self.layer_type}")
        self.mlp = Qwen3_5MLP(config, dtype, device, quantization=quantization)
        self.input_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, device=device
        )
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, device=device
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
        forward_batch: ForwardBatch,
        residual: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one decoder layer, fusing residual adds with the next RMSNorm.

        ``hidden_states`` is either the layer input (``residual is None``, first
        layer) or the pending sublayer output from the previous layer.
        Returns ``(pending_output, residual_stream)``; the caller fuses the final
        residual add with the next layer's input norm (or the final norm).
        """
        dtype = hidden_states.dtype
        if self.layer_type == "linear_attention":
            attn_quantized = self.linear_attn.in_proj_qkvz.is_quantized
        else:
            attn_quantized = self.self_attn.qkv_proj.is_quantized
        # Fused norm+quant only applies to the int8 W8A8 path; FP8 quantizes
        # activations inside each linear layer.
        if self.quantization != "w8a8":
            attn_quantized = False
        mlp_quantized = self.mlp.gate_up_proj.is_quantized and self.quantization == "w8a8"

        x_q = x_scale = None
        if residual is None:
            residual = hidden_states
            if attn_quantized:
                x_q, x_scale = self.input_layernorm.forward_quant(hidden_states)
            else:
                hidden_states = self.input_layernorm(hidden_states)
        elif attn_quantized:
            residual, x_q, x_scale = self.input_layernorm.forward_add_quant(
                hidden_states, residual, inplace=True
            )
        else:
            residual, hidden_states = self.input_layernorm.forward_add(
                hidden_states, residual, inplace=True
            )

        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(
                hidden_states, forward_batch, x_q=x_q, x_scale=x_scale
            )
        else:
            attn_out = self.self_attn(
                hidden_states,
                positions,
                cos_sin,
                forward_batch,
                x_q=x_q,
                x_scale=x_scale,
                cos_sin_cache=cos_sin_cache,
            )

        if mlp_quantized:
            residual, x_q, x_scale = self.post_attention_layernorm.forward_add_quant(
                attn_out, residual, inplace=True
            )
            mlp_out = self.mlp.forward_quantized(x_q, x_scale, dtype)
        else:
            residual, normed = self.post_attention_layernorm.forward_add(
                attn_out, residual, inplace=True
            )
            mlp_out = self.mlp(normed)
        return mlp_out, residual


class Qwen3_5ForCausalLM(BaseModel):
    def __init__(
        self,
        config: ModelConfig,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        parallel = get_parallel()
        self.config = config
        self.dtype = dtype
        self.quantization = _normalize_quantization(quantization)
        self.tp_rank = parallel.tp_rank
        self.tp_size = parallel.tp_size
        self.pp_rank = parallel.pp_rank
        self.pp_size = parallel.pp_size
        if config.num_attention_heads % self.tp_size != 0:
            raise ValueError(
                f"num_attention_heads {config.num_attention_heads} not divisible by tp_size {self.tp_size}"
            )
        if config.num_key_value_heads % self.tp_size != 0:
            raise NotImplementedError(
                f"tp_size={self.tp_size} exceeds num_key_value_heads={config.num_key_value_heads}; "
                "KV head replication is not supported yet"
            )
        if (
            config.linear_num_key_heads % self.tp_size != 0
            or config.linear_num_value_heads % self.tp_size != 0
        ):
            raise ValueError(
                f"GDN heads ({config.linear_num_key_heads} key / "
                f"{config.linear_num_value_heads} value) not divisible by tp_size {self.tp_size}"
            )
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.local_layer_ids = make_pp_layers(
            config.num_hidden_layers, self.pp_size, self.pp_rank
        )
        self.full_attention_layer_ids = [
            layer_id
            for layer_id in self.local_layer_ids
            if config.layer_types[layer_id] == "full_attention"
        ]
        self.linear_attention_layer_ids = [
            layer_id
            for layer_id in self.local_layer_ids
            if config.layer_types[layer_id] == "linear_attention"
        ]
        self.num_kv_heads = config.num_key_value_heads // self.tp_size
        if parallel.is_first_rank:
            self.embed_tokens: VocabParallelEmbedding | None = VocabParallelEmbedding(
                config.vocab_size, config.hidden_size, dtype=dtype, device=device
            )
        else:
            self.embed_tokens = None
        self.layers = nn.ModuleList(
            [
                Qwen3_5DecoderLayer(config, i, dtype, device, quantization=self.quantization)
                for i in self.local_layer_ids
            ]
        )
        if parallel.is_last_rank:
            self.norm: GemmaRMSNorm | None = GemmaRMSNorm(
                config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, device=device
            )
            self.lm_head: ParallelLMHead | None = ParallelLMHead(
                config.hidden_size,
                config.vocab_size,
                dtype=dtype,
                device=device,
                quantization=self.quantization,
            )
            if config.tie_word_embeddings and self.pp_size == 1:
                self.lm_head.weight = self.embed_tokens.weight
        else:
            self.norm = None
            self.lm_head = None
        self.rotary = RotaryEmbedding(
            config.rotary_dim,
            config.rope_theta,
            config.max_position_embeddings,
            device=device,
        )
        # Decoder-layer projections reuse static output buffers per shape (decode
        # allocation-free); the lm_head is excluded because its output is returned.
        for module in self.layers.modules():
            if isinstance(module, LinearBase):
                module.enable_out_reuse()
        self.kv_pool: KVCachePool | None = None
        self.gdn_pool: GDNStatePool | None = None

    @torch.no_grad()
    def quantize_weights(self) -> int:
        """Convert every linear weight to int8 (``w8a8`` mode); call after loading.

        The bf16 ``weight`` parameters are replaced by ``weight_q`` /
        ``weight_scale`` buffers; the embedding table (and the tied lm_head
        source) stays in the model dtype. Returns the number of quantized layers.
        """
        if self.quantization is None:
            return 0
        count = 0
        for module in self.modules():
            if isinstance(module, LinearBase):
                module.quantize_weights()
                count += 1
        return count

    def bind_cache(self, kv_pool: KVCachePool, gdn_pool: GDNStatePool) -> None:
        """Attach runtime KV / GDN state pools to the attention layers."""
        self.kv_pool = kv_pool
        self.gdn_pool = gdn_pool
        for layer in self.layers:
            if layer.layer_type == "full_attention":
                layer.self_attn.kv_pool = kv_pool
            else:
                layer.linear_attn.state_pool = gdn_pool

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
        *,
        static_rope: bool = False,
    ) -> torch.Tensor | PPProxyTensors:
        """Run this pipeline stage's layers.

        Returns hidden states ``(T, hidden_size)`` on the last PP stage and a
        :class:`PPProxyTensors` holding ``hidden_states`` on earlier stages.
        ``static_rope=True`` skips the host-side RoPE capacity check (CUDA Graph).
        """
        if pp_proxy_tensors is not None:
            hidden_states = pp_proxy_tensors["hidden_states"]
        elif input_embeds is not None:
            hidden_states = input_embeds
        elif self.embed_tokens is not None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            raise RuntimeError(
                "first PP stage needs input_ids or input_embeds; other stages need pp_proxy_tensors"
            )
        cos_sin = self.rotary(positions, static=static_rope)
        cos_sin_cache = self.rotary.cos_sin_cache
        # Full-attention layers append their (layer_id, k, v) here; the flush below
        # writes every layer's K/V into the paged cache with a single kernel launch.
        forward_batch.pending_kv = []
        residual: torch.Tensor | None = None
        for layer in self.layers:
            hidden_states, residual = layer(
                hidden_states,
                positions,
                cos_sin,
                forward_batch,
                residual,
                cos_sin_cache=cos_sin_cache,
            )
        pending = forward_batch.pending_kv
        forward_batch.pending_kv = None
        if pending:
            assert self.kv_pool is not None
            assert forward_batch.kv_block_ids is not None and forward_batch.kv_offsets is not None
            self.kv_pool.flush_pending(pending, forward_batch.kv_block_ids, forward_batch.kv_offsets)
        if self.pp_rank != self.pp_size - 1:
            if residual is not None:
                hidden_states = residual + hidden_states
            return PPProxyTensors({"hidden_states": hidden_states})
        assert self.norm is not None
        lm_head_quantized = (
            self.lm_head is not None
            and self.lm_head.is_quantized
            and self.quantization == "w8a8"
        )
        if residual is None:
            # No local layers ran on this stage; normalize the input directly.
            if lm_head_quantized:
                return self.norm.forward_quant(hidden_states)
            return self.norm(hidden_states)
        if lm_head_quantized:
            # Fuse the last residual add + final norm + lm_head input quantization.
            _, q, scale = self.norm.forward_add_quant(hidden_states, residual, inplace=True)
            return (q, scale)
        _, normed = self.norm.forward_add(hidden_states, residual, inplace=True)
        return normed

    def _load_param_weight(self, name: str, loaded_weight: torch.Tensor) -> bool:
        """Route a tensor to the deepest module implementing ``load_weight``."""
        parts = name.split(".")
        for split in range(len(parts) - 1, 0, -1):
            module_path = ".".join(parts[:split])
            try:
                module = self.get_submodule(module_path)
            except AttributeError:
                continue
            if hasattr(module, "load_weight"):
                module.load_weight(".".join(parts[split:]), loaded_weight)
                return True
        return False

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        local_index = {layer_id: i for i, layer_id in enumerate(self.local_layer_ids)}
        loaded: set[str] = set()
        for raw_name, loaded_weight in weights:
            name = canonical_weight_name(raw_name, self.config.tie_word_embeddings)
            if name is None:
                continue
            if name.startswith("layers."):
                parts = name.split(".")
                layer_id = int(parts[1])
                if layer_id not in local_index:
                    continue
                name = ".".join(["layers", str(local_index[layer_id]), *parts[2:]])
            elif name.startswith("embed_tokens.") and self.embed_tokens is None:
                # With tied embeddings on PP > 1, the last stage owns lm_head
                # and loads the embedding table into it.
                if (
                    self.lm_head is not None
                    and self.config.tie_word_embeddings
                    and self.pp_size > 1
                ):
                    self.lm_head.load_weight("weight", loaded_weight)
                    loaded.add("lm_head.weight")
                continue
            elif (
                (name.startswith("norm.") and self.norm is None)
                or (name.startswith("lm_head.") and self.lm_head is None)
            ):
                continue
            for param_name, weight_name, shard_id in _STACKED_WEIGHT_MAPPING:
                marker = f".{weight_name}."
                if marker in name:
                    name = name.replace(marker, f".{param_name}.")
                    module_name = name.rsplit(".", 1)[0]
                    module = self.get_submodule(module_name)
                    if name.endswith(".weight_scale"):
                        module.load_scale_shard(shard_id, loaded_weight)
                    else:
                        module.load_shard(shard_id, loaded_weight)
                    loaded.add(name)
                    break
            else:
                if name.endswith(".weight_scale"):
                    if not self._load_param_weight(name, loaded_weight):
                        raise KeyError(f"unexpected checkpoint scale: {raw_name} -> {name}")
                    loaded.add(name)
                    continue
                if name not in params_dict:
                    raise KeyError(f"unexpected checkpoint weight: {raw_name} -> {name}")
                if not self._load_param_weight(name, loaded_weight):
                    default_weight_loader(params_dict[name], loaded_weight)
                loaded.add(name)

        expected = set(params_dict)
        if self.config.tie_word_embeddings and self.pp_size == 1:
            expected.discard("lm_head.weight")
        missing = expected - loaded
        if missing:
            raise RuntimeError(
                f"missing {len(missing)} weights, e.g. {sorted(missing)[:8]}"
            )
        for module_name, module in self.named_modules():
            if (
                isinstance(module, LinearBase)
                and module.is_quantized
                and f"{module_name}.weight_scale" not in loaded
            ):
                raise RuntimeError(f"quantized layer {module_name} is missing weight_scale")
        return loaded
