"""pi0.5 observation preprocessing, action postprocessing and inference API.

Mirrors openpi's inference pipeline for the RUABench ``pi05_rbench_panda``
recipe: LiberoInputs -> Normalize (quantile) -> ResizeImages(224) ->
TokenizePrompt(discrete state) -> model.sample_actions -> Unnormalize ->
AbsoluteActions -> first 8 action dims.
"""
from __future__ import annotations

import json
import os
import time
from collections import OrderedDict

import numpy as np
import sentencepiece
import torch
from PIL import Image

from ..models.pi05 import Pi05Config, Pi05Model
from ..utils.weights import iter_safetensors


def load_norm_stats(path: str) -> dict[str, dict[str, np.ndarray]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)["norm_stats"]
    return {
        key: {name: np.asarray(values, dtype=np.float32) for name, values in fields.items()}
        for key, fields in raw.items()
    }


def normalize_quantile(x: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    """openpi ``Normalize(use_quantiles=True)``: map ``[q01, q99]`` to ``[-1, 1]``."""
    x = np.asarray(x, dtype=np.float32)
    q01 = stats["q01"][..., : x.shape[-1]]
    q99 = stats["q99"][..., : x.shape[-1]]
    return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


def unnormalize_quantile(x: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    """openpi ``Unnormalize(use_quantiles=True)``; trailing dims beyond the stats pass through."""
    x = np.asarray(x, dtype=np.float32)
    q01, q99 = stats["q01"], stats["q99"]
    dim = q01.shape[-1]
    if dim < x.shape[-1]:
        return np.concatenate(
            [(x[..., :dim] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, x[..., dim:]], axis=-1
        )
    return (x + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


def resize_with_pad(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize ``HxWx3`` uint8 without distortion and pad with black.

    Matches ``openpi_client.image_tools.resize_with_pad`` (PIL bilinear), which
    is what openpi's ``ResizeImages`` transform uses at inference time.
    """
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"image must be HxWx3 uint8, got {image.dtype} {image.shape}")
    if image.shape[:2] == (height, width):
        return image
    cur_h, cur_w = image.shape[:2]
    ratio = max(cur_w / width, cur_h / height)
    resized_h = int(cur_h / ratio)
    resized_w = int(cur_w / ratio)
    resized = Image.fromarray(image).resize((resized_w, resized_h), resample=Image.BILINEAR)
    canvas = Image.new(resized.mode, (width, height), 0)
    pad_h = max(0, int((height - resized_h) / 2))
    pad_w = max(0, int((width - resized_w) / 2))
    canvas.paste(resized, (pad_w, pad_h))
    return np.asarray(canvas, dtype=np.uint8)


class Pi05Tokenizer:
    """PaliGemma sentencepiece tokenizer with pi0.5's discrete-state prompt format."""

    def __init__(self, model_path: str, max_len: int = 200) -> None:
        with open(model_path, "rb") as f:
            self._processor = sentencepiece.SentencePieceProcessor(model_proto=f.read())
        self.max_len = max_len

    def tokenize(
        self, prompt: str, state: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        cleaned_text = prompt.strip().replace("_", " ").replace("\n", " ")
        if state is not None:
            discretized = np.digitize(np.asarray(state, dtype=np.float32), bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
            state_str = " ".join(map(str, discretized))
            full_prompt = f"Task: {cleaned_text}, State: {state_str};\nAction: "
            tokens = self._processor.encode(full_prompt, add_bos=True)
        else:
            tokens = self._processor.encode(cleaned_text, add_bos=True) + self._processor.encode("\n")
        tokens_len = len(tokens)
        if tokens_len < self.max_len:
            mask = [True] * tokens_len + [False] * (self.max_len - tokens_len)
            tokens = tokens + [0] * (self.max_len - tokens_len)
        else:
            tokens = tokens[: self.max_len]
            mask = [True] * self.max_len
        return np.asarray(tokens, dtype=np.int64), np.asarray(mask, dtype=bool)


class Pi05StreamRng:
    """Per-stream noise generator so resumed episodes keep their sampling sequence.

    Mirrors RUABench's ``EpisodeRNG`` for openpi: a new stream/episode starts
    from a fixed seed and each ``infer`` advances and stores the state.
    """

    def __init__(self, action_horizon: int = 50, action_dim: int = 32, max_streams: int = 64) -> None:
        self._states: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._action_horizon = action_horizon
        self._action_dim = action_dim
        self._max_streams = max_streams

    def _resolve(self, obs: dict) -> tuple[tuple, bool]:
        episode = obs.get("episode_id")
        if "stream" in obs or "first" in obs:
            stream = obs.get("stream")
            first = obs.get("first")
            if not isinstance(stream, str) or not stream or not isinstance(first, (bool, np.bool_)):
                raise ValueError("expected a nonempty RNG stream and boolean first")
            return (stream, episode), bool(first)
        stream = (obs.get("env_id"), episode)
        first = obs.get("request_id", 0) == 0 or stream not in self._states
        return stream, first

    def noise(self, obs: dict) -> np.ndarray:
        stream, first = self._resolve(obs)
        if first:
            bitgen = np.random.PCG64(0)
        else:
            if stream not in self._states:
                raise ValueError("unknown or expired episode RNG stream")
            bitgen = np.random.PCG64()
            bitgen.state = self._states[stream]
        rng = np.random.Generator(bitgen)
        noise = rng.standard_normal((self._action_horizon, self._action_dim)).astype(np.float32)
        self._states[stream] = bitgen.state
        self._states.move_to_end(stream)
        if len(self._states) > self._max_streams:
            self._states.popitem(last=False)
        return noise


class Pi05Policy:
    """pi0.5 policy: observation dict -> action chunk ``(50, 8)`` float32."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype | None = None,
        num_steps: int | None = None,
    ) -> None:
        self.config = Pi05Config.from_pretrained(model_path)
        if num_steps is not None:
            self.config.num_steps = num_steps
        self.dtype = dtype if dtype is not None else getattr(torch, self.config.dtype)
        self.device = torch.device(device)
        self.model = Pi05Model(self.config, dtype=self.dtype, device=self.device)
        self.model.load_weights(iter_safetensors(model_path))
        self.model.eval()
        self.tokenizer = Pi05Tokenizer(
            os.path.join(model_path, "paligemma_tokenizer.model"), self.config.max_token_len
        )
        self.norm_stats = load_norm_stats(os.path.join(model_path, "norm_stats.json"))
        self.image_size = self.config.vision_image_size
        self.action_dim = 8  # native Panda state / action width

    def _prepare_image(self, image: np.ndarray) -> torch.Tensor:
        resized = resize_with_pad(image, self.image_size, self.image_size)
        x = resized.astype(np.float32) / 255.0 * 2.0 - 1.0
        return torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def infer(self, observation: dict, noise: np.ndarray | None = None) -> dict:
        """Run one prediction.

        ``observation`` keys: ``main_rgb`` and ``wrist_rgb`` (HxWx3 uint8, wrist
        optional -> zeros), ``state`` (8 finite floats), ``prompt`` (str).
        ``noise`` optionally fixes the flow-matching initial noise ``(50, 32)``.
        """
        main = np.asarray(observation["main_rgb"])
        wrist = observation.get("wrist_rgb")
        wrist = np.zeros_like(main) if wrist is None else np.asarray(wrist)
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.shape != (self.action_dim,) or not np.isfinite(state).all():
            raise ValueError(f"state must contain {self.action_dim} finite values")
        prompt = observation["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")

        started = time.perf_counter()
        state_norm = normalize_quantile(state, self.norm_stats["state"])
        tokens, mask = self.tokenizer.tokenize(prompt, state_norm)
        valid_tokens = torch.from_numpy(tokens[mask]).to(self.device)

        image_embeds = [
            self.model.vision(self._prepare_image(main))[0],
            self.model.vision(self._prepare_image(wrist))[0],
        ]
        if noise is None:
            noise = np.random.default_rng().standard_normal(
                (self.config.action_horizon, self.config.action_dim)
            ).astype(np.float32)
        noise_tensor = torch.from_numpy(np.asarray(noise, dtype=np.float32)).to(self.device)
        actions_norm = self.model.sample_actions(image_embeds, valid_tokens, noise_tensor)
        elapsed = time.perf_counter() - started

        actions = unnormalize_quantile(actions_norm.cpu().numpy(), self.norm_stats["actions"])
        state_out = unnormalize_quantile(state_norm, self.norm_stats["state"])
        # AbsoluteActions with mask (True * 7, False): joints are delta, gripper absolute.
        actions = actions.copy()
        actions[..., : self.action_dim - 1] += state_out[: self.action_dim - 1]
        return {
            "actions": actions[..., : self.action_dim].astype(np.float32),
            "state": state_norm,
            "model_inference_s": elapsed,
        }
