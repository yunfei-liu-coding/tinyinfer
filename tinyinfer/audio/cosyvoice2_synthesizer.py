"""CosyVoice2 zero-shot synthesis pipeline.

Follows the official CosyVoice2 inference path (non-streaming, no text
normalisation tools):

1. reference voice: 16 kHz speech tokens (SpeechTokenizerV2), 24 kHz 80-bin
   log-mel (matcha frontend, hop 480) and 192-dim CAM++ speaker embedding;
   ``token_len = min(mel_frames // 2, token_count)`` keeps 2 mel frames per
   speech token;
2. text frontend: Qwen2 tokenizer (+ CosyVoice2 special tokens), Chinese
   punctuation clean-up and paragraph splitting (<= 80 tokens per chunk);
3. LLM: Qwen2.5-0.5B conditioned on ``[sos, prompt_text, text, task_id,
   prompt_speech_tokens]``, RAS nucleus sampling (top_p 0.8 / top_k 25);
4. flow: tokens + prompt tokens -> 50 Hz mel via the causal conformer encoder
   and 10-step CFG Euler solver;
5. HiFTNet vocoder: mel -> f0 -> harmonic source -> 24 kHz waveform;
6. ``speed != 1.0`` linearly rescales the mel before vocoding.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..models.campplus import CAMPPlus, CAMPPlusConfig
from ..models.cosyvoice2_flow import CosyVoice2Flow, CosyVoice2FlowConfig
from ..models.hift import HiFTConfig, HiFTGenerator
from ..models.qwen2 import CosyVoice2LM, Qwen2Config
from ..models.s3tokenizer import (
    SpeechTokenizerV2,
    SpeechTokenizerV2Config,
    slaney_mel_fb,
)
from ..utils.weights import iter_safetensors

SAMPLE_RATE = 24000
MEL_N_FFT = 1920
MEL_HOP = 480
MEL_N_MELS = 80
MEL_FMIN = 0.0
MEL_FMAX = 8000.0

_CHINESE_PATTERN = re.compile(r"[\u4e00-\u9fff]+")
_PUNCTUATION = "。？！；：、.?!;:"

# Special tokens registered by CosyVoice2Tokenizer (order matters: new tokens
# are appended to the 151936-entry Qwen2 vocabulary in this order).
_SPECIAL_TOKENS = {
    "eos_token": "<|endoftext|>",
    "pad_token": "<|endoftext|>",
    "additional_special_tokens": [
        "<|im_start|>", "<|im_end|>", "<|endofprompt|>",
        "[breath]", "<strong>", "</strong>", "[noise]",
        "[laughter]", "[cough]", "[clucking]", "[accent]",
        "[quick_breath]",
        "<laughter>", "</laughter>",
        "[hissing]", "[sigh]", "[vocalized-noise]",
        "[lipsmack]", "[mn]",
    ],
}


# ------------------------------------------------------------------ text utils
def contains_chinese(text: str) -> bool:
    return bool(_CHINESE_PATTERN.search(text))


def replace_blank(text: str) -> str:
    """Remove spaces adjacent to Chinese characters, keep spaces between ASCII words."""
    out: list[str] = []
    for i, c in enumerate(text):
        if c == " ":
            if (
                0 < i < len(text) - 1
                and text[i + 1].isascii()
                and text[i + 1] != " "
                and text[i - 1].isascii()
                and text[i - 1] != " "
            ):
                out.append(c)
        else:
            out.append(c)
    return "".join(out)


def replace_corner_mark(text: str) -> str:
    return text.replace("²", "平方").replace("³", "立方")


def remove_bracket(text: str) -> str:
    for ch in "（）【】`":
        text = text.replace(ch, "")
    return text.replace("——", " ")


def is_only_punctuation(text: str) -> bool:
    """True when ``text`` consists only of punctuation / symbol characters."""
    return all(unicodedata.category(c)[0] in ("P", "S") for c in text)


_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = [None, None, "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _spell_int(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        out = f"{_ONES[hundreds]} hundred"
        return out + (f" and {_spell_int(rest)}" if rest else "")
    for scale, name in ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= scale:
            head, rest = divmod(n, scale)
            out = f"{_spell_int(head)} {name}"
            if rest:
                tail = _spell_int(rest)
                out += (", " if rest < 100 else " ") + tail
            return out
    return str(n)


def spell_out_number(text: str) -> str:
    """Spell out ASCII digit runs (English zero-shot prompt normalisation)."""
    def repl(match: re.Match[str]) -> str:
        return _spell_int(int(match.group(0)))

    return re.sub(r"\d+", repl, text)


def split_paragraph(
    text: str,
    tokenize,
    lang: str = "zh",
    token_max_n: int = 80,
    token_min_n: int = 60,
    merge_len: int = 20,
    comma_split: bool = False,
) -> list[str]:
    """Port of ``cosyvoice.utils.frontend_utils.split_paragraph``."""

    def calc_utt_length(_text: str) -> int:
        return len(_text) if lang == "zh" else len(tokenize(_text))

    def should_merge(_text: str) -> bool:
        return len(_text) < merge_len if lang == "zh" else len(tokenize(_text)) < merge_len

    punctuation = list(_PUNCTUATION if lang == "zh" else ".?!;:")
    if comma_split:
        punctuation.extend(["，", ","])
    if not text:
        return []
    if text[-1] not in punctuation:
        text += "。" if lang == "zh" else "."

    st = 0
    utts: list[str] = []
    for i, c in enumerate(text):
        if c in punctuation:
            if len(text[st:i]) > 0:
                utts.append(text[st:i] + c)
            if i + 1 < len(text) and text[i + 1] in ['"', "”"]:
                tmp = utts.pop(-1)
                utts.append(tmp + text[i + 1])
                st = i + 2
            else:
                st = i + 1

    final_utts: list[str] = []
    cur_utt = ""
    for utt in utts:
        if calc_utt_length(cur_utt + utt) > token_max_n and calc_utt_length(cur_utt) > token_min_n:
            final_utts.append(cur_utt)
            cur_utt = ""
        cur_utt += utt
    if len(cur_utt) > 0:
        if should_merge(cur_utt) and len(final_utts) != 0:
            final_utts[-1] = final_utts[-1] + cur_utt
        else:
            final_utts.append(cur_utt)
    return final_utts


class Qwen2TextTokenizer:
    """Qwen2 byte-level BPE tokenizer with CosyVoice2's extra special tokens."""

    def __init__(self, tokenizer_dir: str) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
        self.tokenizer.add_special_tokens(_SPECIAL_TOKENS)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer([text], return_tensors="pt")["input_ids"][0].tolist()


def normalize_text(
    text: str, tokenize, split: bool = True, text_frontend: bool = True
) -> list[str] | str:
    """Port of ``CosyVoiceFrontEnd.text_normalize`` (without ttsfrd / wetext)."""
    if text_frontend is False or text == "":
        return [text] if split is True else text
    text = text.strip()
    if contains_chinese(text):
        text = text.replace("\n", "")
        text = replace_blank(text)
        text = replace_corner_mark(text)
        text = text.replace(".", "。")
        text = text.replace(" - ", "，")
        text = remove_bracket(text)
        text = re.sub(r"[，,、]+$", "。", text)
        texts = split_paragraph(
            text, tokenize, "zh", token_max_n=80, token_min_n=60, merge_len=20, comma_split=False
        )
    else:
        text = spell_out_number(text)
        texts = split_paragraph(
            text, tokenize, "en", token_max_n=80, token_min_n=60, merge_len=20, comma_split=False
        )
    texts = [i for i in texts if not is_only_punctuation(i)]
    return texts if split is True else text


@dataclass
class _Voice:
    name: str
    prompt_text: str
    prompt_text_ids: list[int]
    speech_token: np.ndarray  # 25 Hz speech tokens, length == mel frames // 2
    prompt_feat: torch.Tensor  # (1, 2 * token_len, 80) float32 log-mel
    embedding: torch.Tensor  # (1, 192) float32 CAM++ speaker embedding


class CosyVoice2Synthesizer:
    """Load a converted CosyVoice2-0.5B checkpoint and synthesize 24 kHz speech."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        quantization: str | None = None,
        served_model_name: str | None = None,
        seed: int | None = None,
        n_timesteps: int | None = None,
        cfg_rate: float | None = None,
        max_token_text_ratio: float = 20.0,
        min_token_text_ratio: float = 2.0,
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
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            self.config = json.load(f)

        llm_config = Qwen2Config.from_dict(self.config["llm"])
        self.flow_config = CosyVoice2FlowConfig.from_pretrained(model_path)
        self.hift_config = HiFTConfig.from_pretrained(model_path)

        self.llm = CosyVoice2LM(
            llm_config,
            speech_token_size=int(self.config.get("speech_token_size", 6561)),
            dtype=dtype,
            device=self.device,
            quantization=quantization,
        )
        llm_file = os.path.join(model_path, self.config.get("llm_file", "llm/model.safetensors"))
        self.llm.load_weights(iter_safetensors(os.path.dirname(llm_file)))
        self.llm.quantize_weights()
        self.llm.eval()

        self.flow = CosyVoice2Flow(self.flow_config, dtype=dtype, device=self.device)
        flow_file = os.path.join(model_path, self.config.get("flow_file", "flow/model.safetensors"))
        self.flow.load_weights(iter_safetensors(os.path.dirname(flow_file)))
        self.flow.eval()

        self.hift = HiFTGenerator(self.hift_config, device=self.device)
        hift_file = os.path.join(model_path, self.config.get("hift_file", "hift/model.safetensors"))
        self.hift.load_weights(iter_safetensors(os.path.dirname(hift_file)))
        self.hift.eval()

        self.speech_tokenizer = SpeechTokenizerV2(
            SpeechTokenizerV2Config(), dtype=torch.float32, device=self.device
        )
        tokenizer_file = os.path.join(
            model_path, self.config.get("speech_tokenizer_file", "speech_tokenizer/model.safetensors")
        )
        self.speech_tokenizer.load_weights(iter_safetensors(os.path.dirname(tokenizer_file)))
        self.speech_tokenizer.eval()

        self.campplus = CAMPPlus(CAMPPlusConfig(), dtype=torch.float32, device=self.device)
        campplus_file = os.path.join(
            model_path, self.config.get("campplus_file", "campplus/model.safetensors")
        )
        self.campplus.load_weights(iter_safetensors(os.path.dirname(campplus_file)))
        self.campplus.eval()

        tokenizer_dir = os.path.join(model_path, self.config.get("tokenizer_dir", "tokenizer"))
        self.tokenizer = Qwen2TextTokenizer(tokenizer_dir)

        self.sample_rate = int(self.config.get("sample_rate", SAMPLE_RATE))
        self.speech_token_size = int(self.config.get("speech_token_size", 6561))
        self.n_timesteps = self.flow_config.n_timesteps if n_timesteps is None else int(n_timesteps)
        self.cfg_rate = self.flow_config.inference_cfg_rate if cfg_rate is None else float(cfg_rate)
        self.max_token_text_ratio = float(max_token_text_ratio)
        self.min_token_text_ratio = float(min_token_text_ratio)
        self.seed = seed
        self.model_name = (
            served_model_name or os.path.basename(os.path.normpath(model_path)) or "cosyvoice2"
        )
        mel_fb = slaney_mel_fb(SAMPLE_RATE, MEL_N_FFT, MEL_N_MELS, MEL_FMIN, MEL_FMAX)
        self._mel_fb = torch.from_numpy(mel_fb.astype(np.float32)).to(self.device)
        self._mel_window = torch.hann_window(MEL_N_FFT, dtype=torch.float32, device=self.device)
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
        wave = np.ascontiguousarray(wave, dtype=np.float32)
        if wave.size == 0:
            raise ValueError("reference audio is empty")
        if wave.size / sample_rate > 30.0:
            raise ValueError("reference audio longer than 30 s is not supported")
        prompt_text = normalize_text(ref_text, self.tokenizer.encode, split=False)
        if not prompt_text:
            raise ValueError("reference text must not be empty")

        wave16 = wave if sample_rate == 16000 else resample_audio(wave, sample_rate, 16000)
        wave24 = wave if sample_rate == SAMPLE_RATE else resample_audio(wave, sample_rate, SAMPLE_RATE)

        with torch.no_grad():
            speech_token = self.speech_tokenizer.tokenize(wave16, sample_rate=16000)
            prompt_feat = self._mel_spectrogram(wave24)  # (T, 80)
            embedding = self.campplus.embed(torch.from_numpy(wave16)).to("cpu")
        token_len = min(prompt_feat.shape[0] // 2, int(speech_token.shape[0]))
        if token_len <= 0:
            raise ValueError("reference audio too short")
        speech_token = speech_token[:token_len].astype(np.int64)
        prompt_feat = prompt_feat[: 2 * token_len].contiguous()
        prompt_text_ids = self.tokenizer.encode(prompt_text)
        self._voices[name] = _Voice(
            name=name,
            prompt_text=prompt_text,
            prompt_text_ids=prompt_text_ids,
            speech_token=speech_token,
            prompt_feat=prompt_feat[None],
            embedding=embedding,
        )

    def _mel_spectrogram(self, wave: np.ndarray) -> torch.Tensor:
        """matcha ``mel_spectrogram`` (24 kHz, 80 mels, hop 480, center=False) -> (T, 80)."""
        y = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32)).to(self.device)
        pad = (MEL_N_FFT - MEL_HOP) // 2
        y = F.pad(y[None, None], (pad, pad), mode="reflect")[0]
        spec = torch.stft(
            y,
            MEL_N_FFT,
            hop_length=MEL_HOP,
            win_length=MEL_N_FFT,
            window=self._mel_window,
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        magnitude = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
        mel = self._mel_fb @ magnitude[0]
        mel = torch.log(torch.clamp(mel, min=1e-5))
        return mel.transpose(0, 1).contiguous()  # (T, 80)

    # ------------------------------------------------------------------ synthesis
    @torch.no_grad()
    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        seed: int | None = None,
        n_timesteps: int | None = None,
        cfg_rate: float | None = None,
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
        n_timesteps = self.n_timesteps if n_timesteps is None else int(n_timesteps)
        cfg_rate = self.cfg_rate if cfg_rate is None else float(cfg_rate)
        seed = self.seed if seed is None else seed
        if seed is not None:
            torch.manual_seed(seed)

        chunks = normalize_text(text, self.tokenizer.encode, split=True)
        chunks = [c for c in chunks if c]
        if not chunks:
            raise ValueError("text contains no speakable content")

        prompt_text_ids = torch.tensor([v.prompt_text_ids], dtype=torch.long, device=self.device)
        prompt_token = torch.from_numpy(v.speech_token).unsqueeze(0).to(self.device)
        prompt_feat = v.prompt_feat.to(device=self.device, dtype=self.flow.dtype)
        embedding = v.embedding.to(device=self.device)

        waves: list[np.ndarray] = []
        for chunk in chunks:
            gen_ids = torch.tensor([self.tokenizer.encode(chunk)], dtype=torch.long, device=self.device)
            text_ids = torch.cat((prompt_text_ids, gen_ids), dim=1)
            tokens = self.llm.generate(
                text_ids,
                prompt_text_ids.shape[1],
                prompt_token,
                sampling=25,
                max_token_text_ratio=self.max_token_text_ratio,
                min_token_text_ratio=self.min_token_text_ratio,
            )
            if not tokens:
                continue
            token_tensor = torch.tensor([tokens], dtype=torch.long, device=self.device)
            mel = self.flow.inference(
                token_tensor,
                prompt_token,
                prompt_feat,
                embedding,
                n_timesteps=n_timesteps,
                cfg_rate=cfg_rate,
            )
            if speed != 1.0:
                mel = F.interpolate(mel, size=int(mel.shape[2] / speed), mode="linear")
            speech = self.hift.inference(mel)
            waves.append(speech.reshape(-1).float().cpu().numpy().astype(np.float32))
        if not waves:
            raise RuntimeError("speech token generation produced no tokens")
        audio = waves[0] if len(waves) == 1 else np.concatenate(waves)
        return np.ascontiguousarray(audio, dtype=np.float32), self.sample_rate
