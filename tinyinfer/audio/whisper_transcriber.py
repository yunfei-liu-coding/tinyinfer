"""Whisper transcription pipeline: log-mel frontend, greedy decoding and text output.

Decoding follows HuggingFace's ``WhisperForConditionalGeneration.generate`` with
greedy search and ``return_timestamps=False``:

1. ``<|startoftranscript|>``; when no language is given, run one decoder step on
   that token and take the argmax over the language tokens;
2. append ``<|lang|>``, ``<|transcribe|>`` / ``<|translate|>`` and
   ``<|notimestamps|>``;
3. greedily decode up to ``max_length`` tokens, suppressing ``suppress_tokens``
   at every step, ``begin_suppress_tokens`` on the first generated token and all
   timestamp tokens (``>= no_timestamps_token_id + 1``).

Audio longer than the 30 s feature window is transcribed in 30 s chunks whose
texts are joined with a space (no timestamps).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import torch

from ..models.whisper import WhisperConfig, WhisperModel
from ..utils.weights import iter_safetensors

SAMPLE_RATE = 16000


@dataclass
class WhisperGenerationConfig:
    """Decoding metadata from ``generation_config.json``."""

    lang_to_id: dict[str, int]
    task_to_id: dict[str, int]
    eos_token_id: int
    decoder_start_token_id: int
    no_timestamps_token_id: int
    suppress_tokens: tuple[int, ...]
    begin_suppress_tokens: tuple[int, ...]
    max_length: int
    timestamp_begin: int

    @classmethod
    def from_pretrained(cls, model_path: str, config: WhisperConfig) -> WhisperGenerationConfig:
        path = os.path.join(model_path, "generation_config.json")
        raw: dict = {}
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        no_timestamps_token_id = int(raw.get("no_timestamps_token_id", config.vocab_size))
        return cls(
            lang_to_id={str(k): int(v) for k, v in (raw.get("lang_to_id") or {}).items()},
            task_to_id={str(k): int(v) for k, v in (raw.get("task_to_id") or {}).items()},
            eos_token_id=int(raw.get("eos_token_id", config.eos_token_id)),
            decoder_start_token_id=int(
                raw.get("decoder_start_token_id", config.decoder_start_token_id)
            ),
            no_timestamps_token_id=no_timestamps_token_id,
            suppress_tokens=tuple(int(t) for t in (raw.get("suppress_tokens") or ())),
            begin_suppress_tokens=tuple(
                int(t) for t in (raw.get("begin_suppress_tokens") or ())
            ),
            max_length=int(raw.get("max_length", config.max_target_positions)),
            timestamp_begin=no_timestamps_token_id + 1,
        )


class WhisperTranscriber:
    """Load a Whisper checkpoint and transcribe 16 kHz mono audio."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        quantization: str | None = None,
        served_model_name: str | None = None,
    ) -> None:
        from transformers import WhisperFeatureExtractor, WhisperTokenizerFast

        self.model_path = model_path
        self.device = torch.device(device)
        self.dtype = dtype
        self.config = WhisperConfig.from_pretrained(model_path)
        self.generation_config = WhisperGenerationConfig.from_pretrained(model_path, self.config)
        self.model = WhisperModel(
            self.config, dtype=dtype, device=self.device, quantization=quantization
        )
        self.model.load_weights(iter_safetensors(model_path))
        self.model.quantize_weights()
        self.model.eval()
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(model_path)
        self.tokenizer = WhisperTokenizerFast.from_pretrained(model_path)
        self.model_name = served_model_name or os.path.basename(os.path.normpath(model_path)) or "whisper"

        gen = self.generation_config
        suppress = set(gen.suppress_tokens)
        suppress.update(range(gen.timestamp_begin, self.config.vocab_size))
        self._suppress_ids = self._id_tensor(suppress)
        self._begin_suppress_ids = self._id_tensor(gen.begin_suppress_tokens)
        self._lang_ids = self._id_tensor(gen.lang_to_id.values())
        self._id_to_lang = {token_id: name[2:-2] for name, token_id in gen.lang_to_id.items()}

    def _id_tensor(self, ids) -> torch.Tensor:
        valid = sorted({int(i) for i in ids if 0 <= int(i) < self.config.vocab_size})
        return torch.tensor(valid, dtype=torch.long, device=self.device)

    # ---------------------------------------------------------------- public API
    @torch.no_grad()
    def transcribe(
        self,
        audio: np.ndarray | torch.Tensor,
        *,
        sample_rate: int = SAMPLE_RATE,
        language: str | None = None,
        task: str = "transcribe",
        max_new_tokens: int | None = None,
    ) -> dict:
        """Transcribe mono audio; returns ``text``, ``language``, ``task``, ``duration``, ``tokens``."""
        if sample_rate != SAMPLE_RATE:
            raise ValueError(
                f"Whisper expects {SAMPLE_RATE} Hz audio, got {sample_rate} Hz; resample first"
            )
        if task not in ("transcribe", "translate"):
            raise ValueError(f"unsupported task: {task!r} (supported: transcribe, translate)")
        if task not in self.generation_config.task_to_id:
            raise ValueError(f"checkpoint has no task token for {task!r}")
        audio_array = self._to_mono_float32(audio)
        if audio_array.size == 0:
            raise ValueError("audio is empty")
        if language is not None:
            language = self._normalize_language(language)
        duration = float(audio_array.size) / SAMPLE_RATE

        window = int(self.feature_extractor.n_samples)
        texts: list[str] = []
        tokens: list[int] = []
        detected = language
        for start in range(0, audio_array.size, window):
            chunk = audio_array[start : start + window]
            chunk_text, chunk_tokens, detected = self._transcribe_chunk(
                chunk,
                language=detected,
                task=task,
                max_new_tokens=max_new_tokens,
            )
            if chunk_text:
                texts.append(chunk_text)
            tokens.extend(chunk_tokens)
        return {
            "text": " ".join(texts),
            "language": detected,
            "task": task,
            "duration": duration,
            "tokens": tokens,
        }

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _to_mono_float32(audio: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(audio, torch.Tensor):
            array = audio.detach().to("cpu", torch.float32).numpy()
        else:
            array = np.asarray(audio, dtype=np.float32)
        if array.ndim == 2:
            if array.shape[0] == 1:
                array = array[0]
            elif array.shape[1] == 1:
                array = array[:, 0]
            else:
                raise ValueError("audio must be mono (1-D); downmix channels before calling")
        elif array.ndim != 1:
            raise ValueError(f"audio must be 1-D, got shape {tuple(array.shape)}")
        return np.ascontiguousarray(array, dtype=np.float32)

    def _normalize_language(self, language: str) -> str:
        code = language.strip().lower()
        if code.startswith("<|") and code.endswith("|>"):
            code = code[2:-2]
        if f"<|{code}|>" not in self.generation_config.lang_to_id:
            supported = ", ".join(sorted(self._id_to_lang.values()))
            raise ValueError(f"unsupported language {language!r} (supported: {supported})")
        return code

    @torch.no_grad()
    def _transcribe_chunk(
        self,
        chunk: np.ndarray,
        *,
        language: str | None,
        task: str,
        max_new_tokens: int | None,
    ) -> tuple[str, list[int], str]:
        features = self.feature_extractor(
            chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features.to(device=self.device, dtype=self.dtype)
        cross_kv = self.model.prepare_cross_kv(self.model.encode(features))
        if language is None:
            lang_id = self._detect_language(cross_kv)
            language = self._id_to_lang[lang_id]
        else:
            lang_id = self.generation_config.lang_to_id[f"<|{language}|>"]
        prompt_ids = [
            self.generation_config.decoder_start_token_id,
            lang_id,
            self.generation_config.task_to_id[task],
            self.generation_config.no_timestamps_token_id,
        ]
        tokens = self._greedy_decode(cross_kv, prompt_ids, max_new_tokens=max_new_tokens)
        text = self.tokenizer.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()
        return text, tokens, language

    @torch.no_grad()
    def _detect_language(self, cross_kv: list[tuple[torch.Tensor, torch.Tensor]]) -> int:
        if self._lang_ids.numel() == 0:
            raise ValueError("language detection needs lang_to_id in generation_config.json")
        start = torch.tensor(
            [[self.generation_config.decoder_start_token_id]], dtype=torch.long, device=self.device
        )
        logits, _ = self.model.decoder_forward(start, cross_kv)
        lang_logits = logits[0, -1].float()[self._lang_ids]
        return int(self._lang_ids[int(lang_logits.argmax())].item())

    @torch.no_grad()
    def _greedy_decode(
        self,
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]],
        prompt_ids: list[int],
        *,
        max_new_tokens: int | None = None,
    ) -> list[int]:
        gen = self.generation_config
        budget = min(gen.max_length, self.config.max_target_positions) - len(prompt_ids)
        if max_new_tokens is not None:
            budget = min(budget, max_new_tokens)
        if budget <= 0:
            return []
        prompt = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        logits, past_kv = self.model.decoder_forward(prompt, cross_kv)
        tokens: list[int] = []
        for step in range(budget):
            step_logits = logits[:, -1, :].clone()
            if self._suppress_ids.numel():
                step_logits[:, self._suppress_ids] = float("-inf")
            if step == 0 and self._begin_suppress_ids.numel():
                step_logits[:, self._begin_suppress_ids] = float("-inf")
            next_id = int(step_logits.argmax(dim=-1).item())
            if next_id == gen.eos_token_id:
                break
            tokens.append(next_id)
            if step + 1 >= budget:
                break
            next_input = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
            logits, past_kv = self.model.decoder_forward(next_input, cross_kv, past_kv)
        return tokens
