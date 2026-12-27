"""F5-TTS zero-shot synthesis pipeline: text -> pinyin/char tokens -> DiT flow -> Vocos.

Follows the official ``f5_tts.infer.utils_infer`` inference path:

1. reference audio: mono, RMS-normalised to 0.1 when quieter, resampled to 24 kHz,
   100-bin log-mel with hop 256; reference text is padded with sentence punctuation;
2. text frontend: jieba word segmentation + pypinyin TONE3 (tone sandhi) for Chinese,
   characters for the rest; long text is split into <= ``max_chars`` UTF-8 byte chunks;
3. generation: Euler flow sampling (32 steps, sway coefficient -1, CFG 2.0) over
   ``duration = ref_frames + int(ref_frames / ref_text_bytes * gen_text_bytes / speed)``
   frames, reference frames are kept and sliced off before vocoding;
4. waveform: Vocos decodes the generated mel (24 kHz); chunks are cross-faded by
   0.15 s; loudness is restored when the reference was normalised.
"""
from __future__ import annotations

import os
import re
import string
import unicodedata
from dataclasses import dataclass

import numpy as np
import torch

from ..models.f5_tts import F5TTSConfig, F5TTSModel
from ..models.vocos import VocosConfig, VocosModel
from ..utils.weights import iter_safetensors

SAMPLE_RATE = 24000

try:  # pragma: no cover - optional Rust segmentation (faster, matches upstream)
    import rjieba as _jieba

    def _cut(text: str) -> list[str]:
        return list(_jieba.cut(text))
except ImportError:  # pragma: no cover
    try:
        import jieba as _jieba

        def _cut(text: str) -> list[str]:
            return list(_jieba.cut(text))
    except ImportError:  # pragma: no cover
        def _cut(text: str) -> list[str]:
            return [text]


def _lazy_pinyin(text: str) -> list[str]:
    from pypinyin import Style, lazy_pinyin

    return lazy_pinyin(text, style=Style.TONE3, tone_sandhi=True)


_PINYIN_TRANSLATION = str.maketrans({";": ",", "“": '"', "”": '"', "‘": "'", "’": "'"})
_PINYIN_TRANSLATION.update({ord(c) + 0xFEE0: c for c in string.ascii_letters})


def convert_char_to_pinyin(text_list: list[str], polyphone: bool = True) -> list[list[str]]:
    """Port of ``f5_tts.model.utils.convert_char_to_pinyin`` (jieba + pypinyin TONE3)."""
    final_text_list: list[list[str]] = []

    def is_chinese(c: str) -> bool:
        return "\u3100" <= c <= "\u9fff"

    for text in text_list:
        char_list: list[str] = []
        text = text.translate(_PINYIN_TRANSLATION)
        prev_char = ""
        for seg in _cut(text):
            seg_byte_len = len(seg.encode("utf-8"))
            if seg_byte_len == len(seg):  # pure ASCII letters and symbols
                if (
                    seg_byte_len > 1
                    and seg[0].isalnum()
                    and prev_char.isalpha()
                    and not unicodedata.name(prev_char, "").startswith("LATIN ")
                ):
                    char_list.append(" ")
                char_list.extend(seg)
            elif polyphone and seg_byte_len == 3 * len(seg):  # pure CJK characters
                seg_pinyin = _lazy_pinyin(seg)
                for i, c in enumerate(seg):
                    if is_chinese(c):
                        char_list.append(" ")
                    char_list.append(seg_pinyin[i])
            else:  # mixed characters, letters and symbols
                for c in seg:
                    if ord(c) < 256:
                        char_list.append(c)
                    elif is_chinese(c):
                        char_list.append(" ")
                        char_list.extend(_lazy_pinyin(c))
                    else:
                        char_list.append(c)
            for c in reversed(seg):
                if not unicodedata.category(c).startswith("M"):
                    prev_char = c
                    break
        final_text_list.append(char_list)
    return final_text_list


def load_vocab(vocab_path: str) -> dict[str, int]:
    """Character/pinyin vocabulary (``char[:-1]`` -> index); index 0 is the space filler."""
    vocab: dict[str, int] = {}
    with open(vocab_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            vocab[line[:-1]] = i
    if vocab.get(" ") != 0:
        raise ValueError(f"invalid F5-TTS vocab {vocab_path}: space must be index 0")
    return vocab


def encode_text(text_list: list[list[str]], vocab: dict[str, int]) -> torch.Tensor:
    """``list[list[char]]`` -> ``(B, nt)`` int64 token ids (unknown chars map to 0)."""
    rows = [torch.tensor([vocab.get(c, 0) for c in chars], dtype=torch.long) for chars in text_list]
    return torch.stack(rows, dim=0)


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Split text at sentence punctuation into UTF-8 byte chunks ``<= max_chars``."""
    chunks: list[str] = []
    current = ""
    sentences = re.split(r"(?<=[;:,.!?])\s+|(?<=[；：，。！？])", text)
    for sentence in sentences:
        if not sentence:
            continue
        sep = " " if sentence and len(sentence[-1].encode("utf-8")) == 1 else ""
        if len(current.encode("utf-8")) + len(sentence.encode("utf-8")) <= max_chars:
            current += sentence + sep
        else:
            if current:
                chunks.append(current.strip())
            current = sentence + sep
    if current:
        chunks.append(current.strip())
    return chunks


def _cross_fade(waves: list[np.ndarray], fade_samples: int) -> np.ndarray:
    final = waves[0]
    for next_wave in waves[1:]:
        prev = final
        fade = min(fade_samples, len(prev), len(next_wave))
        if fade <= 0:
            final = np.concatenate([prev, next_wave])
            continue
        fade_out = np.linspace(1, 0, fade, dtype=np.float32)
        fade_in = np.linspace(0, 1, fade, dtype=np.float32)
        overlap = prev[-fade:] * fade_out + next_wave[:fade] * fade_in
        final = np.concatenate([prev[:-fade], overlap, next_wave[fade:]])
    return final


@dataclass
class _Voice:
    name: str
    audio: np.ndarray  # 24 kHz mono float32 (RMS-normalised)
    ref_text: str
    rms: float
    duration: float  # seconds of the original reference audio
    cond_mel: torch.Tensor | None = None  # (1, T_ref, mel_dim) log-mel


class F5TTSSynthesizer:
    """Load a converted F5-TTS checkpoint (+ Vocos) and synthesize 24 kHz speech."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        quantization: str | None = None,
        served_model_name: str | None = None,
        steps: int | None = None,
        cfg_strength: float | None = None,
        sway_sampling_coef: float | None = None,
        cross_fade_duration: float | None = None,
        seed: int | None = None,
        ref_audio: str | np.ndarray | None = None,
        ref_audio_rate: int = SAMPLE_RATE,
        ref_text: str | None = None,
    ) -> None:
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        self.model_path = model_path
        self.device = torch.device(device)
        self.dtype = dtype
        self.config = F5TTSConfig.from_pretrained(model_path)
        self.model = F5TTSModel(
            self.config, dtype=dtype, device=self.device, quantization=quantization
        )
        self.model.load_weights(iter_safetensors(model_path))
        self.model.quantize_weights()
        self.model.eval()

        self.vocos_config = VocosConfig.from_dict(self.config.vocos)
        self.vocos = VocosModel(
            self.vocos_config, dtype=torch.float32, device=self.device
        )
        vocos_dir = os.path.dirname(os.path.join(model_path, self.config.vocoder_file))
        self.vocos.load_weights(iter_safetensors(vocos_dir))
        self.vocos.eval()

        self.vocab = load_vocab(os.path.join(model_path, self.config.vocab_file))
        self.sample_rate = SAMPLE_RATE
        self.steps = self.config.nfe_step if steps is None else int(steps)
        self.cfg_strength = self.config.cfg_strength if cfg_strength is None else float(cfg_strength)
        self.sway_sampling_coef = (
            self.config.sway_sampling_coef
            if sway_sampling_coef is None
            else float(sway_sampling_coef)
        )
        self.cross_fade_duration = (
            self.config.cross_fade_duration
            if cross_fade_duration is None
            else float(cross_fade_duration)
        )
        self.seed = seed
        self.model_name = (
            served_model_name or os.path.basename(os.path.normpath(model_path)) or "f5-tts"
        )
        self._voices: dict[str, _Voice] = {}
        if ref_audio is not None and ref_text:
            self.register_voice("default", ref_audio, ref_text, sample_rate=ref_audio_rate)

    # ------------------------------------------------------------------ voices
    @property
    def voices(self) -> list[str]:
        return list(self._voices)

    def register_voice(
        self,
        name: str,
        audio: str | np.ndarray,
        ref_text: str,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        """Preprocess a reference voice (audio path or float32 mono array + transcript)."""
        from ..server.whisper_http import decode_wav_bytes, resample_audio

        if isinstance(audio, str):
            with open(audio, "rb") as f:
                wave, sample_rate = decode_wav_bytes(f.read(), target_rate=None)
        else:
            wave = np.asarray(audio, dtype=np.float32)
            if wave.ndim != 1:
                raise ValueError("reference audio must be mono float32")
        if wave.size == 0:
            raise ValueError("reference audio is empty")
        duration = float(wave.size) / sample_rate
        rms = float(np.sqrt(np.mean(np.square(wave))))
        target_rms = self.config.target_rms
        if rms < target_rms:
            wave = wave * (target_rms / rms)
        if sample_rate != SAMPLE_RATE:
            wave = resample_audio(wave, sample_rate, SAMPLE_RATE)
        ref_text = ref_text.strip()
        if not ref_text:
            raise ValueError("reference text must not be empty")
        if not ref_text.endswith(". ") and not ref_text.endswith("。"):
            ref_text = ref_text + " " if ref_text.endswith(".") else ref_text + ". "
        if len(ref_text[-1].encode("utf-8")) == 1:
            ref_text = ref_text + " "
        cond = self._compute_mel(wave)
        self._voices[name] = _Voice(
            name=name,
            audio=wave,
            ref_text=ref_text,
            rms=rms,
            duration=duration,
            cond_mel=cond,
        )

    def _compute_mel(self, wave: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32))[None].to(
            self.vocos.device
        )
        mel = self.vocos.mel_spectrogram(tensor)  # (1, n_mels, T)
        return mel.transpose(1, 2).contiguous()  # (1, T, n_mels)

    # ------------------------------------------------------------------ synthesis
    @torch.no_grad()
    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        seed: int | None = None,
        steps: int | None = None,
        cfg_strength: float | None = None,
        sway_sampling_coef: float | None = None,
    ) -> tuple[np.ndarray, int]:
        """Synthesize ``text`` with the given reference ``voice``; returns (float32 audio, 24 kHz)."""
        text = text.strip()
        if not text:
            raise ValueError("text must not be empty")
        if speed <= 0:
            raise ValueError("speed must be positive")
        if not self._voices:
            raise ValueError("no reference voice registered")
        name = voice or ("default" if "default" in self._voices else next(iter(self._voices)))
        if name not in self._voices:
            raise KeyError(f"unknown voice {name!r} (available: {', '.join(self._voices)})")
        v = self._voices[name]
        steps = self.steps if steps is None else int(steps)
        cfg_strength = self.cfg_strength if cfg_strength is None else float(cfg_strength)
        sway = self.sway_sampling_coef if sway_sampling_coef is None else float(sway_sampling_coef)
        seed = self.seed if seed is None else seed

        ref_text_len = len(v.ref_text.encode("utf-8"))
        ref_frames = v.audio.size // self.config.hop_length
        max_chars = int(ref_text_len / v.duration * (30.0 - v.duration) * speed)
        chunks = chunk_text(text, max_chars) or [text]

        waves: list[np.ndarray] = []
        for chunk in chunks:
            gen_len = len(chunk.encode("utf-8"))
            local_speed = speed * 0.3 if gen_len < 10 else speed
            tokens = encode_text(convert_char_to_pinyin([v.ref_text + chunk]), self.vocab)
            tokens = tokens.to(self.device)
            duration = ref_frames + int(ref_frames / ref_text_len * gen_len / local_speed)
            generated = self.model.sample(
                cond=v.cond_mel.to(self.dtype),
                text=tokens,
                duration=duration,
                steps=steps,
                cfg_strength=cfg_strength,
                sway_sampling_coef=sway,
                seed=seed,
            )
            mel = generated[:, ref_frames:, :].to(torch.float32).permute(0, 2, 1)
            wave = self.vocos.decode(mel).squeeze(0).cpu().numpy().astype(np.float32)
            if v.rms < self.config.target_rms:
                wave = wave * (v.rms / self.config.target_rms)
            waves.append(wave)

        if len(waves) == 1:
            audio = waves[0]
        else:
            fade = int(self.cross_fade_duration * SAMPLE_RATE)
            audio = _cross_fade(waves, fade)
        return np.ascontiguousarray(audio, dtype=np.float32), SAMPLE_RATE
