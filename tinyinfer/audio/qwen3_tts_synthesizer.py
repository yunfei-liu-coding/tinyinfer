"""Qwen3-TTS-12Hz-1.7B-Base voice-clone synthesis pipeline.

Mirrors the official ``qwen_tts`` voice-clone path (non-streaming, single
speaker):

1. reference voice: 24 kHz 128-bin slaney log-mel -> ECAPA-TDNN speaker
   embedding (2048-d); in ICL mode the reference waveform is also encoded by
   the Mimi speech-tokenizer encoder into 16 codebooks at 12.5 Hz;
2. prompt: ``<|im_start|>assistant\\n{text}<|im_end|>\\n<|im_start|>assistant\\n``
   (role prefix projected to the talker space, codec prefill
   ``[nothink, think_bos, think_eos]`` or language-specific ``[think,
   think_bos, lang, think_eos]`` + speaker embedding + ``[pad, bos]``);
3. talker: 28-layer Qwen3 sampling the first codebook (repetition penalty 1.05,
   top_k 50, temperature 0.9, suppress last 1024 ids except EOS); a 5-layer
   code predictor emits the 15 remaining codebooks per frame (top_k 50,
   temperature 0.9); each frame's 16 codebook embeddings + the next trailing
   text embedding form the next talker input;
4. decoder: 12Hz speech tokenizer decoder (chunked, 300 frames with 25-frame
   left context) -> 24 kHz waveform; ICL reference codes are prepended and the
   decoded reference prefix is cut proportionally.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch

from ..models.qwen3 import KVCache
from ..models.qwen3_tts import (
    Qwen3TTSConfig,
    Qwen3TTSModel,
    speaker_mel_spectrogram,
)
from ..models.qwen3_tts_tokenizer import (
    encode_audio_codes,
    load_mimi_encoder,
    load_qwen3_tts_tokenizer_decoder,
)
from ..models.s3tokenizer import slaney_mel_fb
from ..utils.weights import iter_safetensors

SAMPLE_RATE = 24000


@dataclass
class _Voice:
    name: str
    spk_embedding: torch.Tensor  # (enc_dim,) model dtype, on device
    ref_code: torch.Tensor | None  # (T_ref, 16) int64 on CPU (ICL mode only)
    ref_content_ids: list[int] | None  # ref text ids without role/eos tokens
    icl_mode: bool


def _sample_token(
    logits: torch.Tensor,
    *,
    do_sample: bool,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float = 1.0,
    generated: list[int] | None = None,
    suppress: list[int] | None = None,
    force_suppress_eos: int | None = None,
) -> int:
    scores = logits.float().clone()
    if force_suppress_eos is not None:
        scores[force_suppress_eos] = float("-inf")
    if repetition_penalty != 1.0 and generated:
        for token_id in set(generated):
            if scores[token_id] > 0:
                scores[token_id] /= repetition_penalty
            else:
                scores[token_id] *= repetition_penalty
    if suppress:
        scores[torch.tensor(suppress, dtype=torch.long, device=scores.device)] = float("-inf")
    if not do_sample:
        return int(scores.argmax().item())
    if temperature != 1.0:
        scores = scores / temperature
    if top_k is not None and 0 < top_k < scores.numel():
        kth = torch.topk(scores, top_k).values[-1]
        scores = torch.where(scores < kth, torch.full_like(scores, float("-inf")), scores)
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scores, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove = cumulative > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        scores[sorted_indices[remove]] = float("-inf")
    probs = torch.softmax(scores, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


class Qwen3TTSSynthesizer:
    """Load a Qwen3-TTS-12Hz-1.7B checkpoint and synthesize 24 kHz speech."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        quantization: str | None = None,
        served_model_name: str | None = None,
        seed: int | None = None,
        ref_audio: str | np.ndarray | None = None,
        ref_audio_rate: int = SAMPLE_RATE,
        ref_text: str | None = None,
        x_vector_only_mode: bool = False,
        language: str = "Auto",
        max_new_tokens: int = 2048,
        do_sample: bool = True,
        top_k: int = 50,
        top_p: float = 1.0,
        temperature: float = 0.9,
        subtalker_dosample: bool = True,
        subtalker_top_k: int = 50,
        subtalker_top_p: float = 1.0,
        subtalker_temperature: float = 0.9,
        repetition_penalty: float = 1.05,
        non_streaming_mode: bool = False,
    ) -> None:
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        self.model_path = model_path
        self.device = torch.device(device)
        self.dtype = dtype
        self.config = Qwen3TTSConfig.from_pretrained(model_path)
        self.talker_config = self.config.talker
        self.model = Qwen3TTSModel(
            self.config, dtype=dtype, device=self.device, quantization=quantization
        )
        self.model.load_weights(iter_safetensors(model_path))
        self.model.quantize_weights()
        self.model.eval()

        self.speech_tokenizer_dir = os.path.join(model_path, "speech_tokenizer")
        self.decoder, self.tokenizer_config = load_qwen3_tts_tokenizer_decoder(
            self.speech_tokenizer_dir, dtype=dtype, device=self.device
        )
        self._mimi = None

        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._mel_fb = slaney_mel_fb(SAMPLE_RATE, 1024, 128, 0.0, 12000.0)
        self.sample_rate = SAMPLE_RATE
        self.seed = seed
        self.language = language
        self.max_new_tokens = int(max_new_tokens)
        self.do_sample = bool(do_sample)
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        self.temperature = float(temperature)
        self.subtalker_dosample = bool(subtalker_dosample)
        self.subtalker_top_k = int(subtalker_top_k)
        self.subtalker_top_p = float(subtalker_top_p)
        self.subtalker_temperature = float(subtalker_temperature)
        self.repetition_penalty = float(repetition_penalty)
        self.non_streaming_mode = bool(non_streaming_mode)
        self.model_name = (
            served_model_name or os.path.basename(os.path.normpath(model_path)) or "qwen3-tts"
        )
        self._voices: dict[str, _Voice] = {}
        if ref_audio is not None:
            self.register_voice(
                "default",
                ref_audio,
                ref_text,
                sample_rate=ref_audio_rate,
                x_vector_only_mode=x_vector_only_mode,
            )

    # ------------------------------------------------------------------ voices
    @property
    def voices(self) -> list[str]:
        return list(self._voices)

    @torch.no_grad()
    def register_voice(
        self,
        name: str,
        audio: str | np.ndarray,
        ref_text: str | None = None,
        *,
        sample_rate: int = SAMPLE_RATE,
        x_vector_only_mode: bool = False,
    ) -> None:
        """Preprocess a reference voice (path or float32 mono array).

        Without ``ref_text`` (or with ``x_vector_only_mode=True``) only the
        speaker embedding is used; with ``ref_text`` the reference is encoded
        into 16 speech codes for ICL voice cloning.
        """
        from ..server.whisper_http import decode_wav_bytes, resample_audio

        if isinstance(audio, str):
            with open(audio, "rb") as f:
                wave, sample_rate = decode_wav_bytes(f.read(), target_rate=None)
        else:
            wave = np.asarray(audio, dtype=np.float32)
            if wave.ndim != 1:
                raise ValueError("reference audio must be mono float32")
        wave = np.ascontiguousarray(wave, dtype=np.float32)
        if wave.size == 0:
            raise ValueError("reference audio is empty")
        if int(sample_rate) != SAMPLE_RATE:
            wave = resample_audio(wave, int(sample_rate), SAMPLE_RATE)
        icl_mode = ref_text is not None and not x_vector_only_mode
        if ref_text is not None and not ref_text.strip():
            raise ValueError("reference text must not be empty")
        if icl_mode and ref_text is None:
            raise ValueError("ref_text is required for ICL voice cloning")

        mels = speaker_mel_spectrogram(wave, self._mel_fb).to(
            device=self.device, dtype=self.dtype
        )
        spk_embedding = self.model.speaker_encoder(mels)[0]

        ref_code = None
        ref_content_ids = None
        if icl_mode:
            if self._mimi is None:
                self._mimi = load_mimi_encoder(
                    self.speech_tokenizer_dir, dtype=self.dtype, device=self.device
                )
            ref_code = encode_audio_codes(
                self._mimi, torch.from_numpy(wave).float(), num_quantizers=16
            ).cpu()
            ref_ids = self._tokenize_ref_text(ref_text)
            if len(ref_ids) <= 5:
                raise ValueError("reference text is too short")
            ref_content_ids = ref_ids[3:-2]
        self._voices[name] = _Voice(
            name=name,
            spk_embedding=spk_embedding.detach(),
            ref_code=ref_code,
            ref_content_ids=ref_content_ids,
            icl_mode=icl_mode,
        )

    # ------------------------------------------------------------------ prompt
    def _tokenize_assistant(self, text: str) -> list[int]:
        prompt = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        return self.tokenizer(prompt, add_special_tokens=False)["input_ids"]

    def _tokenize_ref_text(self, text: str) -> list[int]:
        prompt = f"<|im_start|>assistant\n{text}<|im_end|>\n"
        return self.tokenizer(prompt, add_special_tokens=False)["input_ids"]

    def _language_id(self, language: str) -> int | None:
        if language is None or language.strip().lower() == "auto":
            return None
        key = language.strip().lower()
        lang_map = self.talker_config.codec_language_id
        if key not in lang_map:
            raise NotImplementedError(
                f"language {language!r} not supported "
                f"(available: {', '.join(sorted(lang_map))}, or 'Auto')"
            )
        return int(lang_map[key])

    def _build_prompt(
        self,
        text_ids: list[int],
        voice: _Voice,
        language_id: int | None,
        non_streaming: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(talker_input_embeds (L, 2048), trailing_text_hidden (T, 2048))``."""
        model = self.model
        talker = model.talker
        cfg = self.talker_config
        device = self.device
        ids = torch.tensor(text_ids, dtype=torch.long, device=device)
        special = torch.tensor(
            [cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id],
            dtype=torch.long,
            device=device,
        )
        tts_bos_embed, tts_eos_embed, tts_pad_embed = model.embed_text(special).chunk(3, dim=0)

        if language_id is None:
            codec_prefill = [
                cfg.codec_nothink_id,
                cfg.codec_think_bos_id,
                cfg.codec_think_eos_id,
            ]
        else:
            codec_prefill = [
                cfg.codec_think_id,
                cfg.codec_think_bos_id,
                language_id,
                cfg.codec_think_eos_id,
            ]
        codec_prefill_embed = model.embed_codec(
            torch.tensor(codec_prefill, dtype=torch.long, device=device)
        )
        codec_pad_bos_embed = model.embed_codec(
            torch.tensor([cfg.codec_pad_id, cfg.codec_bos_id], dtype=torch.long, device=device)
        )
        codec_input = torch.cat(
            [codec_prefill_embed, voice.spk_embedding.to(device=device, dtype=self.dtype).view(1, -1), codec_pad_bos_embed],
            dim=0,
        )
        role_embed = model.embed_text(ids[:3])
        talker_input_embed = torch.cat(
            [
                role_embed,
                torch.cat(
                    [tts_pad_embed.repeat(codec_input.shape[0] - 2, 1), tts_bos_embed], dim=0
                )
                + codec_input[:-1],
            ],
            dim=0,
        )

        if voice.icl_mode and voice.ref_code is not None:
            text_id = ids[3:-5]
            ref_id = torch.tensor(voice.ref_content_ids, dtype=torch.long, device=device)
            text_embed = model.embed_text(torch.cat([ref_id, text_id], dim=0))
            text_embed = torch.cat([text_embed, tts_eos_embed], dim=0)
            ref_code = voice.ref_code.to(device)
            codec_embed = model.embed_codec(ref_code[:, 0].contiguous())
            for i in range(1, cfg.num_code_groups):
                table = talker.code_predictor.codec_embedding[i - 1]
                codec_embed = codec_embed + table(ref_code[:, i].contiguous())
            codec_bos_embed = model.embed_codec(
                torch.tensor([cfg.codec_bos_id], dtype=torch.long, device=device)
            )
            codec_embed = torch.cat([codec_bos_embed, codec_embed], dim=0)
            text_lens = text_embed.shape[0]
            codec_lens = codec_embed.shape[0]
            if non_streaming:
                pad_embed = model.embed_codec(
                    torch.full((text_lens,), cfg.codec_pad_id, dtype=torch.long, device=device)
                )
                icl_input_embed = torch.cat(
                    [text_embed + pad_embed, codec_embed + tts_pad_embed], dim=0
                )
                trailing = tts_pad_embed
            elif text_lens > codec_lens:
                icl_input_embed = text_embed[:codec_lens] + codec_embed
                trailing = text_embed[codec_lens:]
            else:
                pad = tts_pad_embed.repeat(codec_lens - text_lens, 1)
                text_embed = torch.cat([text_embed, pad], dim=0)
                icl_input_embed = text_embed + codec_embed
                trailing = tts_pad_embed
            talker_input_embed = torch.cat([talker_input_embed, icl_input_embed], dim=0)
        else:
            talker_input_embed = torch.cat(
                [
                    talker_input_embed,
                    model.embed_text(ids[3:4]) + codec_input[-1:],
                ],
                dim=0,
            )
            if non_streaming:
                talker_input_embed = talker_input_embed[:-1]
                text_all = ids[3:-5]
                text_embed = model.embed_text(text_all)
                text_embed = torch.cat([text_embed, tts_eos_embed], dim=0)
                pad_embed = model.embed_codec(
                    torch.full(
                        (text_all.shape[0] + 1,), cfg.codec_pad_id, dtype=torch.long, device=device
                    )
                )
                codec_bos_embed = model.embed_codec(
                    torch.tensor([cfg.codec_bos_id], dtype=torch.long, device=device)
                )
                talker_input_embed = torch.cat(
                    [
                        talker_input_embed,
                        text_embed + pad_embed,
                        tts_pad_embed + codec_bos_embed,
                    ],
                    dim=0,
                )
                trailing = tts_pad_embed
            else:
                rest = ids[4:-5]
                if rest.numel() > 0:
                    trailing = torch.cat([model.embed_text(rest), tts_eos_embed], dim=0)
                else:
                    trailing = tts_eos_embed
        return talker_input_embed, trailing

    # --------------------------------------------------------------- sampling
    def _predict_codes(
        self,
        past_hidden: torch.Tensor,
        token0: int,
    ) -> list[int]:
        """Run the 5-layer code predictor -> 15 acoustic codebook tokens."""
        talker = self.model.talker
        pred = talker.code_predictor
        device = self.device
        token_t = torch.tensor([token0], dtype=torch.long, device=device)
        embeds = torch.cat([past_hidden, talker.embed_codec(token_t)], dim=0)  # (2, 2048)
        cache = KVCache(pred.config.num_hidden_layers)
        hidden = pred.model(pred.project(embeds), cache)  # (2, 1024)
        logits = pred.lm_head[0](hidden[-1])
        tokens: list[int] = [
            _sample_token(
                logits,
                do_sample=self.subtalker_dosample,
                temperature=self.subtalker_temperature,
                top_k=self.subtalker_top_k,
                top_p=self.subtalker_top_p,
            )
        ]
        for i in range(1, pred.num_tables):
            prev = torch.tensor([tokens[-1]], dtype=torch.long, device=device)
            embed = pred.codec_embedding[i - 1](prev)  # (1, 2048)
            hidden = pred.model(pred.project(embed), cache)  # (1, 1024)
            logits = pred.lm_head[i](hidden[-1])
            tokens.append(
                _sample_token(
                    logits,
                    do_sample=self.subtalker_dosample,
                    temperature=self.subtalker_temperature,
                    top_k=self.subtalker_top_k,
                    top_p=self.subtalker_top_p,
                )
            )
        return tokens

    @torch.no_grad()
    def _generate_codes(
        self,
        talker_input_embed: torch.Tensor,
        trailing: torch.Tensor,
        tts_pad_embed: torch.Tensor,
        max_new_tokens: int,
    ) -> torch.Tensor:
        """Sample ``(T, 16)`` codec frames until EOS (exclusive)."""
        model = self.model
        talker = model.talker
        cfg = self.talker_config
        device = self.device
        eos_id = cfg.codec_eos_token_id
        suppress = [
            i
            for i in range(cfg.vocab_size - 1024, cfg.vocab_size)
            if i != eos_id
        ]
        cache = KVCache(self.talker_config.qwen.num_hidden_layers)
        hidden = model.forward_hidden(talker_input_embed, cache)
        past_hidden = hidden[-1:]
        logits = model.logits(hidden[-1])
        frames: list[list[int]] = []
        for step in range(max_new_tokens):
            token0 = _sample_token(
                logits,
                do_sample=self.do_sample,
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                repetition_penalty=self.repetition_penalty,
                generated=[frame[0] for frame in frames],
                suppress=suppress,
                force_suppress_eos=eos_id if step < 2 else None,
            )
            if token0 == eos_id:
                break
            pred_tokens = self._predict_codes(past_hidden, token0)
            frames.append([token0] + pred_tokens)
            token_t = torch.tensor([token0], dtype=torch.long, device=device)
            step_embed = talker.embed_codec(token_t)
            for i, tok in enumerate(pred_tokens):
                table = talker.code_predictor.codec_embedding[i]
                step_embed = step_embed + table(
                    torch.tensor([tok], dtype=torch.long, device=device)
                )
            if step < trailing.shape[0]:
                step_embed = step_embed + trailing[step : step + 1]
            else:
                step_embed = step_embed + tts_pad_embed
            hidden = model.forward_hidden(step_embed, cache)
            past_hidden = hidden
            logits = model.logits(hidden[-1])
        if not frames:
            raise RuntimeError("speech code generation produced no frames")
        return torch.tensor(frames, dtype=torch.long, device=device)

    # -------------------------------------------------------------- synthesis
    @torch.no_grad()
    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        seed: int | None = None,
        language: str | None = None,
        non_streaming_mode: bool | None = None,
        max_new_tokens: int | None = None,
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
        seed = self.seed if seed is None else seed
        if seed is not None:
            torch.manual_seed(int(seed))
        language = self.language if language is None else language
        language_id = self._language_id(language)
        non_streaming = self.non_streaming_mode if non_streaming_mode is None else bool(non_streaming_mode)
        max_new_tokens = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)

        text_ids = self._tokenize_assistant(text)
        talker_input_embed, trailing = self._build_prompt(
            text_ids, v, language_id, non_streaming
        )
        tts_pad_embed = self.model.embed_text(
            torch.tensor([self.talker_config.tts_pad_token_id], dtype=torch.long, device=self.device)
        )
        codes = self._generate_codes(
            talker_input_embed, trailing, tts_pad_embed, max_new_tokens
        )  # (T, 16)

        if v.icl_mode and v.ref_code is not None:
            ref_code = v.ref_code.to(self.device)
            codes_for_decode = torch.cat([ref_code, codes], dim=0)
            wav = self.decoder.chunked_decode(codes_for_decode.transpose(0, 1).unsqueeze(0))
            wav = wav[0, 0].float().cpu().numpy()
            ref_len = int(ref_code.shape[0])
            total_len = int(codes_for_decode.shape[0])
            cut = int(ref_len / max(total_len, 1) * wav.shape[0])
            wav = wav[cut:]
        else:
            wav = self.decoder.chunked_decode(codes.transpose(0, 1).unsqueeze(0))
            wav = wav[0, 0].float().cpu().numpy()
        wav = np.ascontiguousarray(wav, dtype=np.float32)
        if speed != 1.0:
            n_out = max(1, int(round(wav.shape[0] / speed)))
            wav = np.interp(
                np.linspace(0, wav.shape[0] - 1, n_out),
                np.arange(wav.shape[0]),
                wav,
            ).astype(np.float32)
        return wav, self.sample_rate
