"""CosyVoice2 flow-matching decoder (``CausalMaskedDiffWithXvec``).

Implements the non-streaming inference path of CosyVoice2's flow model:

* ``UpsampleConformerEncoder``: linear embedding + relative-position
  conformer layers, causal lookahead conv, 2x nearest upsample + conv and
  4 more conformer layers (``input 512 -> output 512``).
* ``CausalConditionalDecoder``: causal 1D U-Net with 12 mid blocks and
  diffusers-style self-attention transformer blocks.
* ``CausalConditionalCFM``: cosine-schedule Euler ODE solver with
  classifier-free guidance (rate 0.7) and a fixed ``rand_noise`` buffer.
* ``CosyVoice2Flow``: token embedding -> encoder -> projection -> CFM.

Module names mirror the official checkpoint (``flow.pt``) so weights load
strictly after ``tools/convert_cosyvoice2_checkpoint.py``.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from ..utils.weights import default_weight_loader
from .base import BaseModel


@dataclass
class CosyVoice2FlowConfig:
    input_size: int = 512
    output_size: int = 80
    vocab_size: int = 6561
    spk_embed_dim: int = 192
    encoder_output_size: int = 512
    encoder_heads: int = 8
    encoder_linear_units: int = 2048
    encoder_num_blocks: int = 6
    encoder_num_up_blocks: int = 4
    pre_lookahead_len: int = 3
    decoder_in_channels: int = 320
    decoder_out_channels: int = 80
    decoder_channels: tuple[int, ...] = field(default_factory=lambda: (256,))
    decoder_attention_head_dim: int = 64
    decoder_n_blocks: int = 4
    decoder_num_mid_blocks: int = 12
    decoder_num_heads: int = 8
    token_frame_rate: int = 25
    token_mel_ratio: int = 2
    n_timesteps: int = 10
    inference_cfg_rate: float = 0.7
    rand_noise_frames: int = 15000

    @classmethod
    def from_pretrained(cls, model_path: str) -> CosyVoice2FlowConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f).get("flow", {})
        kwargs = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        if "decoder_channels" in kwargs:
            kwargs["decoder_channels"] = tuple(kwargs["decoder_channels"])
        return cls(**kwargs)


class RelPositionalEncoding(nn.Module):
    """Sinusoidal relative positional encoding (ESPnet convention, fp32 table)."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        self.d_model = d_model
        self.xscale = math.sqrt(d_model)
        self.max_len = max_len
        self._pe: torch.Tensor | None = None

    def _table(self, device: torch.device) -> torch.Tensor:
        if self._pe is None or self._pe.device != device:
            pe = torch.zeros(self.max_len, self.d_model, dtype=torch.float32, device=device)
            position = torch.arange(0, self.max_len, dtype=torch.float32, device=device).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, self.d_model, 2, dtype=torch.float32, device=device)
                * -(math.log(10000.0) / self.d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self._pe = pe.unsqueeze(0)
        return self._pe

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        length = x.size(1)
        if length > self.max_len:
            self.max_len = length
            self._pe = None
        pe = self._table(x.device)[:, :length]
        return x * self.xscale, pe.to(x.dtype)


class MultiHeadedAttention(nn.Module):
    def __init__(self, n_head: int, n_feat: int, key_bias: bool = True) -> None:
        super().__init__()
        self.h = n_head
        self.d_k = n_feat // n_head
        self.linear_q = nn.Linear(n_feat, n_feat)
        self.linear_k = nn.Linear(n_feat, n_feat, bias=key_bias)
        self.linear_v = nn.Linear(n_feat, n_feat)
        self.linear_out = nn.Linear(n_feat, n_feat)

    def forward_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = x.size(0)
        q = self.linear_q(x).view(batch, -1, self.h, self.d_k).transpose(1, 2)
        k = self.linear_k(x).view(batch, -1, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(batch, -1, self.h, self.d_k).transpose(1, 2)
        return q, k, v


class RelPositionMultiHeadedAttention(MultiHeadedAttention):
    def __init__(self, n_head: int, n_feat: int, key_bias: bool = True) -> None:
        super().__init__(n_head, n_feat, key_bias)
        self.linear_pos = nn.Linear(n_feat, n_feat, bias=False)
        self.pos_bias_u = nn.Parameter(torch.empty(self.h, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.empty(self.h, self.d_k))

    def rel_shift(self, x: torch.Tensor) -> torch.Tensor:
        zero_pad = torch.zeros((x.size(0), x.size(1), x.size(2), 1), device=x.device, dtype=x.dtype)
        x_padded = torch.cat([zero_pad, x], dim=-1)
        x_padded = x_padded.view(x.size(0), x.size(1), x.size(3) + 1, x.size(2))
        return x_padded[:, :, 1:].view_as(x)[:, :, :, : x.size(-1) // 2 + 1]

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor) -> torch.Tensor:
        q, k, v = self.forward_qkv(x)
        q = q.transpose(1, 2)  # (B, T, H, D)
        p = self.linear_pos(pos_emb).view(pos_emb.size(0), -1, self.h, self.d_k).transpose(1, 2)
        q_u = (q + self.pos_bias_u).transpose(1, 2)
        q_v = (q + self.pos_bias_v).transpose(1, 2)
        matrix_ac = q_u @ k.transpose(-2, -1)
        matrix_bd = q_v @ p.transpose(-2, -1)
        if matrix_ac.shape != matrix_bd.shape:
            matrix_bd = self.rel_shift(matrix_bd)
        scores = (matrix_ac + matrix_bd) / math.sqrt(self.d_k)
        attn = torch.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(x.size(0), -1, self.h * self.d_k)
        return self.linear_out(out)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.w_1 = nn.Linear(dim, hidden)
        self.w_2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(F.silu(self.w_1(x)))


class ConformerEncoderLayer(nn.Module):
    """Conformer layer without macaron / convolution modules (as in CosyVoice2)."""

    def __init__(self, size: int, heads: int, linear_units: int) -> None:
        super().__init__()
        self.self_attn = RelPositionMultiHeadedAttention(heads, size, key_bias=True)
        self.feed_forward = PositionwiseFeedForward(size, linear_units)
        self.norm_mha = nn.LayerNorm(size, eps=1e-12)
        self.norm_ff = nn.LayerNorm(size, eps=1e-12)

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor) -> torch.Tensor:
        residual = x
        x = residual + self.self_attn(self.norm_mha(x), pos_emb)
        return x + self.feed_forward(self.norm_ff(x))


class LinearSubsampling(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim, eps=1e-5), nn.Dropout(0.1))
        self.pos_enc = RelPositionalEncoding(dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pos_enc(self.out(x))


class PreLookaheadLayer(nn.Module):
    def __init__(self, channels: int = 512, pre_lookahead_len: int = 3) -> None:
        super().__init__()
        self.pre_lookahead_len = pre_lookahead_len
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=pre_lookahead_len + 1, stride=1, padding=0)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, stride=1, padding=0)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs.transpose(1, 2).contiguous()
        x = F.pad(x, (0, self.pre_lookahead_len), value=0.0)
        x = F.leaky_relu(self.conv1(x))
        x = F.pad(x, (self.conv2.kernel_size[0] - 1, 0), value=0.0)
        x = self.conv2(x)
        return x.transpose(1, 2).contiguous() + inputs


class Upsample1D(nn.Module):
    def __init__(self, channels: int = 512, stride: int = 2) -> None:
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv1d(channels, channels, stride * 2 + 1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        x = F.interpolate(x.transpose(1, 2), scale_factor=float(self.stride), mode="nearest")
        x = F.pad(x, (self.stride * 2, 0), value=0.0)
        return self.conv(x).transpose(1, 2).contiguous()


class UpsampleConformerEncoder(nn.Module):
    """CosyVoice2 flow encoder (non-streaming, single unpadded sequence)."""

    def __init__(self, config: CosyVoice2FlowConfig) -> None:
        super().__init__()
        size = config.encoder_output_size
        self.embed = LinearSubsampling(size)
        self.after_norm = nn.LayerNorm(size, eps=1e-5)
        self.pre_lookahead_layer = PreLookaheadLayer(size, config.pre_lookahead_len)
        self.encoders = nn.ModuleList(
            [ConformerEncoderLayer(size, config.encoder_heads, config.encoder_linear_units)
             for _ in range(config.encoder_num_blocks)]
        )
        self.up_layer = Upsample1D(size, stride=2)
        self.up_embed = LinearSubsampling(size)
        self.up_encoders = nn.ModuleList(
            [ConformerEncoderLayer(size, config.encoder_heads, config.encoder_linear_units)
             for _ in range(config.encoder_num_up_blocks)]
        )

    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        x, pos_emb = self.embed(xs)
        x = self.pre_lookahead_layer(x)
        for layer in self.encoders:
            x = layer(x, pos_emb)
        x = self.up_layer(x)
        x, pos_emb = self.up_embed(x)
        for layer in self.up_encoders:
            x = layer(x, pos_emb)
        return self.after_norm(x)


# ------------------------------------------------------------------ CFM decoder
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor, scale: float = 1000.0) -> torch.Tensor:
        half_dim = self.dim // 2
        emb = math.log(10000.0) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device, dtype=torch.float32) * -emb)
        emb = scale * x.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class CausalConv1d(nn.Conv1d):
    """Conv1d with left zero-padding ``kernel_size - 1`` (stride 1)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=1, padding=0)
        self.causal_padding = kernel_size - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.causal_padding, 0), value=0.0)
        return super().forward(x)


class Transpose(nn.Module):
    def __init__(self, dim0: int, dim1: int) -> None:
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.transpose(x, self.dim0, self.dim1)


class CausalBlock1D(nn.Module):
    def __init__(self, dim: int, dim_out: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            CausalConv1d(dim, dim_out, 3),
            Transpose(1, 2),
            nn.LayerNorm(dim_out),
            Transpose(1, 2),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CausalResnetBlock1D(nn.Module):
    def __init__(self, dim: int, dim_out: int, time_emb_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Mish(), nn.Linear(time_emb_dim, dim_out))
        self.block1 = CausalBlock1D(dim, dim_out)
        self.block2 = CausalBlock1D(dim_out, dim_out)
        self.res_conv = nn.Conv1d(dim, dim_out, 1)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        h = h + self.mlp(time_emb).unsqueeze(-1)
        h = self.block2(h)
        return h + self.res_conv(x)


class FeedForward(nn.Module):
    """diffusers ``FeedForward(activation_fn="gelu")`` (exact GELU)."""

    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        inner_dim = int(dim * mult)
        gelu = nn.Module()
        gelu.proj = nn.Linear(dim, inner_dim)
        self.net = nn.ModuleList([gelu, nn.Dropout(0.0), nn.Linear(inner_dim, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.net[0].proj(x))
        return self.net[2](x)


class Attention(nn.Module):
    """diffusers-style multi-head self-attention (``to_q/k/v/out`` layout)."""

    def __init__(self, dim: int, heads: int, head_dim: int) -> None:
        super().__init__()
        inner_dim = heads * head_dim
        self.heads = heads
        self.head_dim = head_dim
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, dim), nn.Dropout(0.0)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        q = self.to_q(x).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.to_k(x).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        v = self.to_v(x).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(batch, length, self.heads * self.head_dim)
        return self.to_out[0](out)


class BasicTransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = Attention(dim, heads, head_dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn1(self.norm1(x))
        return x + self.ff(self.norm3(x))


class CausalConditionalDecoder(nn.Module):
    def __init__(self, config: CosyVoice2FlowConfig) -> None:
        super().__init__()
        in_channels = config.decoder_in_channels
        channels = tuple(config.decoder_channels)
        time_embed_dim = channels[0] * 4
        self.time_embeddings = SinusoidalPosEmb(in_channels)
        self.time_mlp = TimestepEmbedding(in_channels, time_embed_dim)
        self.down_blocks = nn.ModuleList()
        self.mid_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        heads = config.decoder_num_heads
        head_dim = config.decoder_attention_head_dim
        n_blocks = config.decoder_n_blocks

        output_channel = in_channels
        for i, channel in enumerate(channels):
            input_channel = output_channel
            output_channel = channel
            is_last = i == len(channels) - 1
            resnet = CausalResnetBlock1D(input_channel, output_channel, time_embed_dim)
            transformer_blocks = nn.ModuleList(
                [BasicTransformerBlock(output_channel, heads, head_dim) for _ in range(n_blocks)]
            )
            downsample = (
                CausalConv1d(output_channel, output_channel, 3)
                if is_last
                else nn.Conv1d(output_channel, output_channel, 3, 2, 1)
            )
            self.down_blocks.append(nn.ModuleList([resnet, transformer_blocks, downsample]))

        for _ in range(config.decoder_num_mid_blocks):
            resnet = CausalResnetBlock1D(channels[-1], channels[-1], time_embed_dim)
            transformer_blocks = nn.ModuleList(
                [BasicTransformerBlock(channels[-1], heads, head_dim) for _ in range(n_blocks)]
            )
            self.mid_blocks.append(nn.ModuleList([resnet, transformer_blocks]))

        up_channels = channels[::-1] + (channels[0],)
        for i in range(len(up_channels) - 1):
            input_channel = up_channels[i] * 2
            output_channel = up_channels[i + 1]
            is_last = i == len(up_channels) - 2
            resnet = CausalResnetBlock1D(input_channel, output_channel, time_embed_dim)
            transformer_blocks = nn.ModuleList(
                [BasicTransformerBlock(output_channel, heads, head_dim) for _ in range(n_blocks)]
            )
            if is_last:
                upsample = CausalConv1d(output_channel, output_channel, 3)
            else:
                upsample = nn.ConvTranspose1d(output_channel, output_channel, 4, 2, 1)
            self.up_blocks.append(nn.ModuleList([resnet, transformer_blocks, upsample]))

        self.final_block = CausalBlock1D(up_channels[-1], up_channels[-1])
        self.final_proj = nn.Conv1d(up_channels[-1], config.decoder_out_channels, 1)

    def _blocks(self, x: torch.Tensor, transformer_blocks: nn.ModuleList) -> torch.Tensor:
        x = x.transpose(1, 2).contiguous()
        for block in transformer_blocks:
            x = block(x)
        return x.transpose(1, 2).contiguous()

    def forward(
        self, x: torch.Tensor, mu: torch.Tensor, t: torch.Tensor, spks: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        t = self.time_mlp(self.time_embeddings(t).to(t.dtype))
        spks = spks.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        x = torch.cat((x, mu, spks, cond), dim=1)

        hiddens: list[torch.Tensor] = []
        for resnet, transformer_blocks, downsample in self.down_blocks:
            x = resnet(x, t)
            x = self._blocks(x, transformer_blocks)
            hiddens.append(x)
            x = downsample(x)

        for resnet, transformer_blocks in self.mid_blocks:
            x = resnet(x, t)
            x = self._blocks(x, transformer_blocks)

        for resnet, transformer_blocks, upsample in self.up_blocks:
            skip = hiddens.pop()
            x = torch.cat((x[:, :, : skip.shape[-1]], skip), dim=1)
            x = resnet(x, t)
            x = self._blocks(x, transformer_blocks)
            x = upsample(x)

        x = self.final_block(x)
        return self.final_proj(x)


class CausalConditionalCFM(nn.Module):
    """Cosine-schedule Euler solver with CFG (rate 0.7) and fixed noise."""

    def __init__(self, config: CosyVoice2FlowConfig) -> None:
        super().__init__()
        self.inference_cfg_rate = config.inference_cfg_rate
        self.out_channels = config.output_size
        self.estimator = CausalConditionalDecoder(config)

    def forward(
        self,
        mu: torch.Tensor,
        spks: torch.Tensor,
        cond: torch.Tensor,
        rand_noise: torch.Tensor,
        n_timesteps: int = 10,
        cfg_rate: float | None = None,
    ) -> torch.Tensor:
        frames = mu.size(2)
        dtype = mu.dtype
        device = mu.device
        channels = self.out_channels
        cfg_rate = self.inference_cfg_rate if cfg_rate is None else float(cfg_rate)
        x = rand_noise[:, :, :frames].to(device=device, dtype=dtype)
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=device, dtype=dtype)
        t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)

        x_in = torch.zeros(2, channels, frames, dtype=dtype, device=device)
        mu_in = torch.zeros(2, channels, frames, dtype=dtype, device=device)
        cond_in = torch.zeros(2, channels, frames, dtype=dtype, device=device)
        spks_in = torch.zeros(2, channels, dtype=dtype, device=device)
        t_in = torch.zeros(2, dtype=dtype, device=device)

        t = t_span[0]
        dt = t_span[1] - t_span[0]
        for step in range(1, len(t_span)):
            x_in[:] = x
            mu_in[0] = mu
            cond_in[0] = cond
            spks_in[0] = spks
            t_in[:] = t
            dphi = self.estimator(x_in, mu_in, t_in, spks_in, cond_in)
            dphi_cond, dphi_uncond = dphi.chunk(2, dim=0)
            dphi = (1.0 + cfg_rate) * dphi_cond - cfg_rate * dphi_uncond
            x = x + dt * dphi
            t = t + dt
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t
        return x.float()


class CosyVoice2Flow(BaseModel):
    """CosyVoice2 flow model (token + prompt tokens -> mel frames)."""

    def __init__(
        self,
        config: CosyVoice2FlowConfig,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.config = config
        self.dtype = dtype
        self.device = device
        self.input_embedding = nn.Embedding(config.vocab_size, config.input_size, dtype=dtype, device=device)
        self.spk_embed_affine_layer = nn.Linear(
            config.spk_embed_dim, config.output_size, dtype=dtype, device=device
        )
        self.encoder = UpsampleConformerEncoder(config).to(dtype=dtype, device=device)
        self.encoder_proj = nn.Linear(
            config.encoder_output_size, config.output_size, dtype=dtype, device=device
        )
        self.decoder = CausalConditionalCFM(config).to(dtype=dtype, device=device)
        generator = torch.Generator().manual_seed(0)
        rand_noise = torch.randn(1, config.output_size, config.rand_noise_frames, generator=generator)
        self.register_buffer("rand_noise", rand_noise.to(dtype=dtype, device=device))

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
                raise KeyError(f"unexpected cosyvoice2 flow weight: {name}")
            loaded.add(name)
        missing = (set(params) | set(buffers)) - loaded
        if missing:
            raise RuntimeError(f"missing {len(missing)} cosyvoice2 flow weights, e.g. {sorted(missing)[:8]}")
        return loaded

    @torch.no_grad()
    def inference(
        self,
        token: torch.Tensor,
        prompt_token: torch.Tensor,
        prompt_feat: torch.Tensor,
        embedding: torch.Tensor,
        n_timesteps: int = 10,
        cfg_rate: float | None = None,
    ) -> torch.Tensor:
        """``token``/``prompt_token``: (1, T) int; ``prompt_feat``: (1, T_mel, 80); ``embedding``: (1, 192).

        Returns generated mel frames ``(1, 80, T_mel_gen)``.
        """
        device = self.device
        dtype = self.dtype
        spks = self.spk_embed_affine_layer(
            F.normalize(embedding.to(device=device, dtype=dtype), dim=1)
        )
        tokens = torch.cat((prompt_token, token), dim=1).to(device=device, dtype=torch.long)
        h = self.input_embedding(tokens)
        h = self.encoder(h)
        mel_len1 = prompt_feat.shape[1]
        mel_len2 = h.shape[1] - mel_len1
        h = self.encoder_proj(h)
        cond = torch.zeros(1, mel_len2, self.config.output_size, dtype=dtype, device=device)
        cond = torch.cat((prompt_feat.to(dtype=dtype, device=device), cond), dim=1).transpose(1, 2)
        feat = self.decoder(
            h.transpose(1, 2).contiguous(),
            spks,
            cond,
            self.rand_noise,
            n_timesteps=n_timesteps,
            cfg_rate=cfg_rate,
        )
        return feat[:, :, mel_len1:]
