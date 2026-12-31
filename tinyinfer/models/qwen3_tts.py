"""Qwen3-TTS-12Hz-1.7B talker, code predictor and ECAPA-TDNN speaker encoder.

Checkpoint layout (``Qwen/Qwen3-TTS-12Hz-1.7B-Base/model.safetensors``)::

    talker.model.layers.{0..27}.*            # Qwen3 dense talker (28 layers)
    talker.model.norm.weight
    talker.model.text_embedding.weight       # 151936 x 2048
    talker.model.codec_embedding.weight      # 3072 x 2048
    talker.text_projection.linear_fc{1,2}.*  # 2048 -> 2048 -> 2048 (silu)
    talker.codec_head.weight                 # 3072 x 2048
    talker.code_predictor.model.layers.{0..4}.*   # 5-layer Qwen3 (hidden 1024)
    talker.code_predictor.model.norm.weight
    talker.code_predictor.model.codec_embedding.{0..14}.weight
    talker.code_predictor.lm_head.{0..14}.weight
    talker.code_predictor.small_to_mtp_projection.{weight,bias}
    speaker_encoder.*                        # ECAPA-TDNN, 128-bin mel -> 2048-d

The speech-tokenizer decoder lives in :mod:`tinyinfer.models.qwen3_tts_tokenizer`.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import tinyops
import torch
import torch.nn.functional as F
from torch import nn

from ..layers.linear import Embedding, LinearBase
from ..utils.weights import default_weight_loader
from .base import BaseModel
from .qwen3 import Qwen3Config, Qwen3Model


def normalize_quantization(value: str | None) -> str | None:
    if value in (None, "", "none"):
        return None
    if value == "w8a8":
        return value
    raise ValueError(f"unsupported quantization: {value!r} (supported: 'w8a8')")


@dataclass
class Qwen3TTSSpeakerEncoderConfig:
    mel_dim: int = 128
    enc_dim: int = 2048
    enc_channels: tuple[int, ...] = (512, 512, 512, 512, 1536)
    enc_kernel_sizes: tuple[int, ...] = (5, 3, 3, 3, 1)
    enc_dilations: tuple[int, ...] = (1, 2, 3, 4, 1)
    enc_attention_channels: int = 128
    enc_res2net_scale: int = 8
    enc_se_channels: int = 128
    sample_rate: int = 24000

    @classmethod
    def from_dict(cls, raw: dict | None) -> Qwen3TTSSpeakerEncoderConfig:
        raw = raw or {}
        return cls(
            mel_dim=int(raw.get("mel_dim", 128)),
            enc_dim=int(raw.get("enc_dim", 2048)),
            enc_channels=tuple(int(v) for v in raw.get("enc_channels", [512, 512, 512, 512, 1536])),
            enc_kernel_sizes=tuple(int(v) for v in raw.get("enc_kernel_sizes", [5, 3, 3, 3, 1])),
            enc_dilations=tuple(int(v) for v in raw.get("enc_dilations", [1, 2, 3, 4, 1])),
            enc_attention_channels=int(raw.get("enc_attention_channels", 128)),
            enc_res2net_scale=int(raw.get("enc_res2net_scale", 8)),
            enc_se_channels=int(raw.get("enc_se_channels", 128)),
            sample_rate=int(raw.get("sample_rate", 24000)),
        )


@dataclass
class Qwen3TTSTalkerConfig:
    qwen: Qwen3Config
    code_predictor: Qwen3Config
    text_hidden_size: int = 2048
    text_vocab_size: int = 151936
    vocab_size: int = 3072
    num_code_groups: int = 16
    codec_bos_id: int = 2149
    codec_eos_token_id: int = 2150
    codec_pad_id: int = 2148
    codec_nothink_id: int = 2155
    codec_think_id: int = 2154
    codec_think_bos_id: int = 2156
    codec_think_eos_id: int = 2157
    codec_language_id: dict[str, int] = field(default_factory=dict)
    spk_id: dict[str, int] = field(default_factory=dict)
    spk_is_dialect: dict[str, object] = field(default_factory=dict)
    im_start_token_id: int = 151644
    im_end_token_id: int = 151645
    assistant_token_id: int = 77091
    tts_bos_token_id: int = 151672
    tts_eos_token_id: int = 151673
    tts_pad_token_id: int = 151671

    @classmethod
    def from_dict(cls, raw: dict, top: dict) -> Qwen3TTSTalkerConfig:
        predictor_raw = raw.get("code_predictor_config", {})
        lang_ids = {str(k).lower(): int(v) for k, v in raw.get("codec_language_id", {}).items()}
        return cls(
            qwen=Qwen3Config.from_dict(raw),
            code_predictor=Qwen3Config.from_dict(predictor_raw),
            text_hidden_size=int(raw.get("text_hidden_size", 2048)),
            text_vocab_size=int(raw.get("text_vocab_size", 151936)),
            vocab_size=int(raw.get("vocab_size", 3072)),
            num_code_groups=int(raw.get("num_code_groups", 16)),
            codec_bos_id=int(raw.get("codec_bos_id", 2149)),
            codec_eos_token_id=int(raw.get("codec_eos_token_id", 2150)),
            codec_pad_id=int(raw.get("codec_pad_id", 2148)),
            codec_nothink_id=int(raw.get("codec_nothink_id", 2155)),
            codec_think_id=int(raw.get("codec_think_id", 2154)),
            codec_think_bos_id=int(raw.get("codec_think_bos_id", 2156)),
            codec_think_eos_id=int(raw.get("codec_think_eos_id", 2157)),
            codec_language_id=lang_ids,
            spk_id=dict(raw.get("spk_id", {})),
            spk_is_dialect=dict(raw.get("spk_is_dialect", {})),
            im_start_token_id=int(top.get("im_start_token_id", 151644)),
            im_end_token_id=int(top.get("im_end_token_id", 151645)),
            assistant_token_id=int(top.get("assistant_token_id", 77091)),
            tts_bos_token_id=int(top.get("tts_bos_token_id", 151672)),
            tts_eos_token_id=int(top.get("tts_eos_token_id", 151673)),
            tts_pad_token_id=int(top.get("tts_pad_token_id", 151671)),
        )


@dataclass
class Qwen3TTSConfig:
    talker: Qwen3TTSTalkerConfig
    speaker_encoder: Qwen3TTSSpeakerEncoderConfig
    tts_model_type: str = "base"
    tts_model_size: str = "1b7"

    @classmethod
    def from_pretrained(cls, model_path: str) -> Qwen3TTSConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> Qwen3TTSConfig:
        return cls(
            talker=Qwen3TTSTalkerConfig.from_dict(raw.get("talker_config", {}), raw),
            speaker_encoder=Qwen3TTSSpeakerEncoderConfig.from_dict(
                raw.get("speaker_encoder_config", {})
            ),
            tts_model_type=str(raw.get("tts_model_type", "base")),
            tts_model_size=str(raw.get("tts_model_size", "1b7")),
        )


# --------------------------------------------------------------- speaker encoder
class TimeDelayNetBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding="same",
            padding_mode="reflect",
            dtype=dtype,
            device=device,
        )
        self.activation = nn.ReLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.activation(self.conv(hidden_states))


class Res2NetBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale: int = 8,
        kernel_size: int = 3,
        dilation: int = 1,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        in_channel = in_channels // scale
        hidden_channel = out_channels // scale
        self.blocks = nn.ModuleList(
            [
                TimeDelayNetBlock(
                    in_channel,
                    hidden_channel,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(scale - 1)
            ]
        )
        self.scale = scale

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        outputs = []
        output_part = None
        for i, hidden_part in enumerate(torch.chunk(hidden_states, self.scale, dim=1)):
            if i == 0:
                output_part = hidden_part
            elif i == 1:
                output_part = self.blocks[i - 1](hidden_part)
            else:
                output_part = self.blocks[i - 1](hidden_part + output_part)
            outputs.append(output_part)
        return torch.cat(outputs, dim=1)


class SqueezeExcitationBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        se_channels: int,
        out_channels: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels=in_channels,
            out_channels=se_channels,
            kernel_size=1,
            padding="same",
            padding_mode="reflect",
            dtype=dtype,
            device=device,
        )
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            in_channels=se_channels,
            out_channels=out_channels,
            kernel_size=1,
            padding="same",
            padding_mode="reflect",
            dtype=dtype,
            device=device,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states_mean = hidden_states.mean(dim=2, keepdim=True)
        hidden_states_mean = self.relu(self.conv1(hidden_states_mean))
        hidden_states_mean = self.sigmoid(self.conv2(hidden_states_mean))
        return hidden_states * hidden_states_mean


class SqueezeExcitationRes2NetBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        res2net_scale: int = 8,
        se_channels: int = 128,
        kernel_size: int = 3,
        dilation: int = 1,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.tdnn1 = TimeDelayNetBlock(
            in_channels, out_channels, kernel_size=1, dilation=1, dtype=dtype, device=device
        )
        self.res2net_block = Res2NetBlock(
            out_channels,
            out_channels,
            res2net_scale,
            kernel_size,
            dilation,
            dtype=dtype,
            device=device,
        )
        self.tdnn2 = TimeDelayNetBlock(
            out_channels, out_channels, kernel_size=1, dilation=1, dtype=dtype, device=device
        )
        self.se_block = SqueezeExcitationBlock(
            out_channels, se_channels, out_channels, dtype=dtype, device=device
        )

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        residual = hidden_state
        hidden_state = self.tdnn1(hidden_state)
        hidden_state = self.res2net_block(hidden_state)
        hidden_state = self.tdnn2(hidden_state)
        hidden_state = self.se_block(hidden_state)
        return hidden_state + residual


class AttentiveStatisticsPooling(nn.Module):
    def __init__(
        self,
        channels: int,
        attention_channels: int = 128,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.eps = 1e-12
        self.tdnn = TimeDelayNetBlock(
            channels * 3, attention_channels, 1, 1, dtype=dtype, device=device
        )
        self.tanh = nn.Tanh()
        self.conv = nn.Conv1d(
            in_channels=attention_channels,
            out_channels=channels,
            kernel_size=1,
            padding="same",
            padding_mode="reflect",
            dtype=dtype,
            device=device,
        )

    def _length_to_mask(
        self, length: torch.Tensor, max_len: int, dtype, device
    ) -> torch.Tensor:
        mask = torch.arange(max_len, device=length.device, dtype=length.dtype).expand(
            len(length), max_len
        ) < length.unsqueeze(1)
        return torch.as_tensor(mask, dtype=dtype, device=device)

    def _compute_statistics(
        self, x: torch.Tensor, m: torch.Tensor, dim: int = 2
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean = (m * x).sum(dim)
        std = torch.sqrt((m * (x - mean.unsqueeze(dim)).pow(2)).sum(dim).clamp(self.eps))
        return mean, std

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        seq_length = hidden_states.shape[-1]
        lengths = torch.ones(hidden_states.shape[0], device=hidden_states.device)
        mask = self._length_to_mask(
            lengths * seq_length,
            max_len=seq_length,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        mask = mask.unsqueeze(1)
        total = mask.sum(dim=2, keepdim=True)
        mean, std = self._compute_statistics(hidden_states, mask / total)
        mean = mean.unsqueeze(2).repeat(1, 1, seq_length)
        std = std.unsqueeze(2).repeat(1, 1, seq_length)
        attention = torch.cat([hidden_states, mean, std], dim=1)
        attention = self.conv(self.tanh(self.tdnn(attention)))
        attention = attention.masked_fill(mask == 0, float("-inf"))
        attention = F.softmax(attention, dim=2)
        mean, std = self._compute_statistics(hidden_states, attention)
        pooled_stats = torch.cat((mean, std), dim=1)
        return pooled_stats.unsqueeze(2)


class Qwen3TTSSpeakerEncoder(nn.Module):
    """ECAPA-TDNN speaker encoder; input ``(B, T, 128)`` mel -> ``(B, enc_dim)``."""

    def __init__(
        self,
        config: Qwen3TTSSpeakerEncoderConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if len(config.enc_channels) != len(config.enc_kernel_sizes) or len(
            config.enc_channels
        ) != len(config.enc_dilations):
            raise ValueError("enc_channels, enc_kernel_sizes and enc_dilations should have same length")
        self.channels = list(config.enc_channels)
        self.blocks = nn.ModuleList()
        self.blocks.append(
            TimeDelayNetBlock(
                config.mel_dim,
                config.enc_channels[0],
                config.enc_kernel_sizes[0],
                config.enc_dilations[0],
                dtype=dtype,
                device=device,
            )
        )
        for i in range(1, len(config.enc_channels) - 1):
            self.blocks.append(
                SqueezeExcitationRes2NetBlock(
                    config.enc_channels[i - 1],
                    config.enc_channels[i],
                    res2net_scale=config.enc_res2net_scale,
                    se_channels=config.enc_se_channels,
                    kernel_size=config.enc_kernel_sizes[i],
                    dilation=config.enc_dilations[i],
                    dtype=dtype,
                    device=device,
                )
            )
        self.mfa = TimeDelayNetBlock(
            config.enc_channels[-1],
            config.enc_channels[-1],
            config.enc_kernel_sizes[-1],
            config.enc_dilations[-1],
            dtype=dtype,
            device=device,
        )
        self.asp = AttentiveStatisticsPooling(
            config.enc_channels[-1],
            attention_channels=config.enc_attention_channels,
            dtype=dtype,
            device=device,
        )
        self.fc = nn.Conv1d(
            in_channels=config.enc_channels[-1] * 2,
            out_channels=config.enc_dim,
            kernel_size=1,
            padding="same",
            padding_mode="reflect",
            dtype=dtype,
            device=device,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.transpose(1, 2)
        hidden_states_list = []
        for layer in self.blocks:
            hidden_states = layer(hidden_states)
            hidden_states_list.append(hidden_states)
        hidden_states = torch.cat(hidden_states_list[1:], dim=1)
        hidden_states = self.mfa(hidden_states)
        hidden_states = self.asp(hidden_states)
        hidden_states = self.fc(hidden_states)
        return hidden_states.squeeze(-1)


# ----------------------------------------------------------------------- talker
class Qwen3TTSTalkerResizeMLP(nn.Module):
    def __init__(
        self,
        input_size: int,
        intermediate_size: int,
        output_size: int,
        bias: bool = True,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.linear_fc1 = LinearBase(
            input_size,
            intermediate_size,
            bias=bias,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.linear_fc2 = LinearBase(
            intermediate_size,
            output_size,
            bias=bias,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        hidden_state = self.linear_fc1(hidden_state)
        hidden_state = tinyops.silu(hidden_state.contiguous())
        return self.linear_fc2(hidden_state)


class Qwen3TTSCodePredictor(nn.Module):
    """5-layer code predictor producing the 15 acoustic codebooks per frame."""

    def __init__(
        self,
        config: Qwen3TTSTalkerConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        pred = config.code_predictor
        num_tables = config.num_code_groups - 1
        self.config = pred
        self.num_tables = num_tables
        self.model = Qwen3Model(pred, dtype=dtype, device=device, quantization=quantization)
        self.small_to_mtp_projection = LinearBase(
            config.qwen.hidden_size,
            pred.hidden_size,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.codec_embedding = nn.ModuleList(
            [
                Embedding(pred.vocab_size, config.qwen.hidden_size, dtype=dtype, device=device)
                for _ in range(num_tables)
            ]
        )
        self.lm_head = nn.ModuleList(
            [
                LinearBase(
                    pred.hidden_size,
                    pred.vocab_size,
                    bias=False,
                    dtype=dtype,
                    device=device,
                    quantization=quantization,
                )
                for _ in range(num_tables)
            ]
        )

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.small_to_mtp_projection(hidden)


class Qwen3TTSTalker(nn.Module):
    def __init__(
        self,
        config: Qwen3TTSTalkerConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.model = Qwen3Model(
            config.qwen, dtype=dtype, device=device, quantization=quantization
        )
        self.text_embedding = Embedding(
            config.text_vocab_size, config.text_hidden_size, dtype=dtype, device=device
        )
        self.codec_embedding = Embedding(
            config.vocab_size, config.qwen.hidden_size, dtype=dtype, device=device
        )
        self.text_projection = Qwen3TTSTalkerResizeMLP(
            config.text_hidden_size,
            config.text_hidden_size,
            config.qwen.hidden_size,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.codec_head = LinearBase(
            config.qwen.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.code_predictor = Qwen3TTSCodePredictor(
            config, dtype=dtype, device=device, quantization=quantization
        )

    def embed_text(self, ids: torch.Tensor) -> torch.Tensor:
        return self.text_projection(self.text_embedding(ids))

    def embed_codec(self, ids: torch.Tensor) -> torch.Tensor:
        return self.codec_embedding(ids)

    def forward_hidden(
        self, hidden_states: torch.Tensor, cache=None
    ) -> torch.Tensor:
        return self.model(hidden_states, cache)

    def logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.codec_head(hidden_states)


class Qwen3TTSModel(BaseModel):
    """Talker + code predictor + speaker encoder."""

    def __init__(
        self,
        config: Qwen3TTSConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.quantization = normalize_quantization(quantization)
        self.talker = Qwen3TTSTalker(
            config.talker, dtype=dtype, device=device, quantization=self.quantization
        )
        self.speaker_encoder = Qwen3TTSSpeakerEncoder(
            config.speaker_encoder, dtype=dtype, device=device
        )

    @torch.no_grad()
    def quantize_weights(self) -> int:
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
        for name, tensor in weights:
            if name.startswith("speaker_encoder."):
                target = name
            elif name.startswith("talker.model.text_embedding."):
                target = "talker.text_embedding." + name[len("talker.model.text_embedding.") :]
            elif name.startswith("talker.model.codec_embedding."):
                target = "talker.codec_embedding." + name[len("talker.model.codec_embedding.") :]
            elif name.startswith("talker.code_predictor.model.codec_embedding."):
                target = "talker.code_predictor.codec_embedding." + name[
                    len("talker.code_predictor.model.codec_embedding.") :
                ]
            elif name.startswith("talker."):
                target = name
            else:
                raise KeyError(f"unexpected qwen3-tts weight: {name}")
            if target not in params:
                raise KeyError(f"unexpected qwen3-tts weight: {name} -> {target}")
            default_weight_loader(params[target], tensor)
            loaded.add(target)
        missing = set(params) - loaded
        if missing:
            raise RuntimeError(f"missing {len(missing)} weights, e.g. {sorted(missing)[:8]}")
        return loaded

    def embed_text(self, ids: torch.Tensor) -> torch.Tensor:
        return self.talker.embed_text(ids)

    def embed_codec(self, ids: torch.Tensor) -> torch.Tensor:
        return self.talker.embed_codec(ids)

    def forward_hidden(self, hidden_states: torch.Tensor, cache=None) -> torch.Tensor:
        return self.talker.forward_hidden(hidden_states, cache)

    def logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.talker.logits(hidden_states)


def speaker_mel_spectrogram(
    waveform: np.ndarray | torch.Tensor,
    mel_fb: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """ECAPA-TDNN frontend: 24 kHz, n_fft 1024, hop 256, 128-bin slaney log-mel.

    Returns ``(1, T, 128)`` float32 on CPU (matches the official
    ``mel_spectrogram(..., center=False)`` with reflect pad 384).
    """
    y = torch.as_tensor(np.asarray(waveform, dtype=np.float32))
    if y.ndim == 2:
        y = y[0]
    y = y.unsqueeze(0)
    n_fft, hop_size, win_size = 1024, 256, 1024
    padding = (n_fft - hop_size) // 2
    y = F.pad(y.unsqueeze(1), (padding, padding), mode="reflect").squeeze(1)
    hann_window = torch.hann_window(win_size)
    spec = torch.stft(
        y,
        n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=hann_window,
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    spec = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
    basis = torch.as_tensor(np.asarray(mel_fb, dtype=np.float32))
    mel_spec = torch.matmul(basis, spec)
    mel_spec = torch.log(torch.clamp(mel_spec, min=1e-5))
    return mel_spec.transpose(1, 2).contiguous()
