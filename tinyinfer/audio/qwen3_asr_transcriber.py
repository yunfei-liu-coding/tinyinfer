"""Qwen3-ASR transcription pipeline: log-mel frontend, prompt assembly and greedy decoding.

The audio is processed exactly like the official ``qwen_asr`` package:

1. ``WhisperFeatureExtractor`` (128-bin log-mel, 16 kHz) with ``padding=True``
   (single utterance: no padding beyond its own length);
2. the number of ``<|audio_pad|>`` placeholders is
   ``((((L % 100) - 1) // 2 + 1 - 1) // 2 + 1 - 1) // 2 + 1 + (L // 100) * 13``
   for ``L`` mel frames (13 tokens per 100-frame chunk);
3. prompt ``<|im_start|>system\\n{context}<|im_end|>\\n<|im_start|>user\\n
   <|audio_start|><|audio_pad|>...<|audio_end|><|im_end|>\\n<|im_start|>assistant\\n``
   plus ``language {Language}<asr_text>`` when a language is forced;
4. greedy decode until EOS (``<|endoftext|>`` / ``<|im_end|>``) and parse the
   ``language X<asr_text>text`` metadata.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from ..models.qwen3_asr import Qwen3ASRConfig, Qwen3ASRModel
from ..models.qwen3 import KVCache
from ..utils.weights import iter_safetensors
from .paraformer_transcriber import _resample, split_on_silence

SAMPLE_RATE = 16000
MAX_ASR_INPUT_SECONDS = 1200.0
MIN_ASR_INPUT_SECONDS = 0.5
_ASR_TEXT_TAG = "<asr_text>"
_LANG_PREFIX = "language "

SUPPORTED_LANGUAGES = [
    "Chinese",
    "English",
    "Cantonese",
    "Arabic",
    "German",
    "French",
    "Spanish",
    "Portuguese",
    "Indonesian",
    "Italian",
    "Korean",
    "Russian",
    "Thai",
    "Vietnamese",
    "Japanese",
    "Turkish",
    "Hindi",
    "Malay",
    "Dutch",
    "Swedish",
    "Danish",
    "Finnish",
    "Polish",
    "Czech",
    "Filipino",
    "Persian",
    "Greek",
    "Romanian",
    "Hungarian",
    "Macedonian",
]

_LANGUAGE_CODES = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "ar": "Arabic",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "ru": "Russian",
    "th": "Thai",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "fil": "Filipino",
    "fa": "Persian",
    "el": "Greek",
    "ro": "Romanian",
    "hu": "Hungarian",
    "mk": "Macedonian",
}


def _normalize_language_name(language: str) -> str:
    s = str(language).strip()
    if not s:
        raise ValueError("language is empty")
    if s.lower() in _LANGUAGE_CODES:
        return _LANGUAGE_CODES[s.lower()]
    return s[:1].upper() + s[1:].lower()


def _validate_language(language: str) -> None:
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"unsupported language: {language!r} (supported: {', '.join(SUPPORTED_LANGUAGES)})"
        )


def _get_feat_extract_output_lengths(mel_len: int) -> int:
    """Audio token count for ``mel_len`` mel frames (Python floor division)."""
    leave = mel_len % 100
    feat = (leave - 1) // 2 + 1
    return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (mel_len // 100) * 13


def _fix_char_repeats(s: str, threshold: int) -> str:
    res: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        count = 1
        while i + count < n and s[i + count] == s[i]:
            count += 1
        res.append(s[i] if count > threshold else s[i : i + count])
        i += count
    return "".join(res)


def _fix_pattern_repeats(s: str, threshold: int, max_len: int = 20) -> str:
    n = len(s)
    min_repeat_chars = threshold * 2
    if n < min_repeat_chars:
        return s
    i = 0
    result: list[str] = []
    found = False
    while i <= n - min_repeat_chars:
        for k in range(1, max_len + 1):
            if i + k * threshold > n:
                break
            pattern = s[i : i + k]
            if all(
                s[i + rep * k : i + (rep + 1) * k] == pattern
                for rep in range(1, threshold)
            ):
                end = i + threshold * k
                while end + k <= n and s[end : end + k] == pattern:
                    end += k
                result.append(pattern)
                result.append(_fix_pattern_repeats(s[end:], threshold, max_len))
                i = n
                found = True
                break
        if found:
            break
        result.append(s[i])
        i += 1
    if not found:
        result.append(s[i:])
    return "".join(result)


def detect_and_fix_repetitions(text: str, threshold: int = 20) -> str:
    """Collapse pathological char/pattern loops (same heuristic as qwen_asr)."""
    return _fix_pattern_repeats(_fix_char_repeats(text, threshold), threshold)


def parse_asr_output(raw: str, user_language: str | None = None) -> tuple[str, str]:
    """Parse ``language X<asr_text>text`` -> ``(language, text)``."""
    if raw is None:
        return "", ""
    s = str(raw).strip()
    if not s:
        return "", ""
    s = detect_and_fix_repetitions(s)
    if user_language:
        return user_language, s
    if _ASR_TEXT_TAG not in s:
        return "", s
    meta_part, text_part = s.split(_ASR_TEXT_TAG, 1)
    meta_lower = meta_part.lower()
    if "language none" in meta_lower:
        text = text_part.strip()
        return "", text
    lang = ""
    for line in meta_part.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith(_LANG_PREFIX):
            value = line[len(_LANG_PREFIX) :].strip()
            if value:
                lang = _normalize_language_name(value)
            break
    return lang, text_part.strip()


def _merge_languages(languages: list[str]) -> str:
    out: list[str] = []
    prev = None
    for lang in languages:
        lang = (lang or "").strip()
        if not lang or lang == prev:
            continue
        out.append(lang)
        prev = lang
    return ",".join(out)


class Qwen3ASRTranscriber:
    """Load a Qwen3-ASR checkpoint and transcribe mono audio."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        quantization: str | None = None,
        served_model_name: str | None = None,
        max_new_tokens: int = 512,
        max_chunk_seconds: float = MAX_ASR_INPUT_SECONDS,
    ) -> None:
        from transformers import AutoTokenizer, WhisperFeatureExtractor

        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        self.model_path = model_path
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_new_tokens = int(max_new_tokens)
        self.max_chunk_seconds = float(max_chunk_seconds)
        self.config = Qwen3ASRConfig.from_pretrained(model_path)
        self.model = Qwen3ASRModel(
            self.config, dtype=dtype, device=self.device, quantization=quantization
        )
        self.model.load_weights(iter_safetensors(model_path))
        self.model.quantize_weights()
        self.model.eval()
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model_name = (
            served_model_name or os.path.basename(os.path.normpath(model_path)) or "qwen3-asr"
        )

    # ---------------------------------------------------------------- public API
    @torch.no_grad()
    def transcribe(
        self,
        audio: np.ndarray | torch.Tensor,
        *,
        sample_rate: int = SAMPLE_RATE,
        language: str | None = None,
        context: str = "",
        max_new_tokens: int | None = None,
    ) -> dict:
        """Transcribe mono audio; returns ``text``, ``language``, ``task``, ``duration``, ``tokens``."""
        if isinstance(audio, torch.Tensor):
            waveform = audio.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
        else:
            waveform = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        if waveform.size == 0:
            raise ValueError("audio is empty")
        if int(sample_rate) != SAMPLE_RATE:
            waveform = _resample(waveform, int(sample_rate), SAMPLE_RATE)
        forced_language = None
        if language is not None:
            forced_language = _normalize_language_name(language)
            _validate_language(forced_language)
        duration = float(waveform.size) / SAMPLE_RATE

        chunks = split_on_silence(
            waveform, SAMPLE_RATE, max_chunk_seconds=self.max_chunk_seconds
        )
        if len(chunks) > 1:
            min_len = int(MIN_ASR_INPUT_SECONDS * SAMPLE_RATE)
            chunks = [
                np.pad(chunk, (0, min_len - chunk.size), mode="constant").astype(np.float32)
                if chunk.size < min_len
                else chunk
                for chunk in chunks
            ]
        texts: list[str] = []
        languages: list[str] = []
        all_tokens: list[int] = []
        for chunk in chunks:
            text, lang, tokens = self._transcribe_chunk(
                chunk,
                context=context,
                forced_language=forced_language,
                max_new_tokens=max_new_tokens,
            )
            texts.append(text)
            languages.append(lang)
            all_tokens.extend(tokens)
        return {
            "text": "".join(texts),
            "language": _merge_languages(languages),
            "task": "transcribe",
            "duration": duration,
            "tokens": all_tokens,
        }

    # ------------------------------------------------------------------ internals
    def _build_prompt(self, audio_tokens: int, context: str, forced_language: str | None) -> str:
        prompt = (
            f"<|im_start|>system\n{context or ''}<|im_end|>\n"
            "<|im_start|>user\n<|audio_start|>"
            + "<|audio_pad|>" * audio_tokens
            + "<|audio_end|><|im_end|>\n<|im_start|>assistant\n"
        )
        if forced_language:
            prompt += f"language {forced_language}<asr_text>"
        return prompt

    @torch.no_grad()
    def _transcribe_chunk(
        self,
        chunk: np.ndarray,
        *,
        context: str,
        forced_language: str | None,
        max_new_tokens: int | None,
    ) -> tuple[str, str, list[int]]:
        if chunk.size < 160:
            chunk = np.pad(chunk, (0, 160 - chunk.size), mode="constant").astype(np.float32)
        features = self.feature_extractor(
            chunk,
            sampling_rate=SAMPLE_RATE,
            padding=True,
            truncation=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_features = features.input_features[0].to(
            device=self.device, dtype=self.dtype
        )  # (128, T)
        mel_len = int(input_features.shape[-1])
        audio_tokens = _get_feat_extract_output_lengths(mel_len)
        prompt = self._build_prompt(audio_tokens, context, forced_language)
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        ids = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)
        audio_token_id = self.config.audio_token_id
        audio_mask = ids == audio_token_id
        if int(audio_mask.sum().item()) != audio_tokens:
            raise RuntimeError(
                f"prompt has {int(audio_mask.sum().item())} audio placeholders, expected {audio_tokens}"
            )
        embeds = self.model.embed_input_ids(ids)
        audio_embeds = self.model.encode_audio(input_features).to(embeds.dtype)
        embeds[audio_mask] = audio_embeds
        cache = KVCache(self.config.text_config.num_hidden_layers)
        hidden = self.model.forward_hidden(embeds, cache)
        logits = self.model.logits(hidden[-1]).float()
        budget = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        eos = set(self.config.eos_token_ids)
        tokens: list[int] = []
        for step in range(budget):
            next_id = int(logits.argmax().item())
            if next_id in eos:
                break
            tokens.append(next_id)
            if step + 1 >= budget:
                break
            step_ids = torch.tensor([next_id], dtype=torch.long, device=self.device)
            hidden = self.model.forward_hidden(self.model.embed_input_ids(step_ids), cache)
            logits = self.model.logits(hidden[-1]).float()
        raw = self.tokenizer.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        lang, text = parse_asr_output(raw, user_language=forced_language)
        return text, lang, tokens
