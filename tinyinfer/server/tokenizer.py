"""Tokenizer wrapper, incremental detokenizer and stop-string filter."""
from __future__ import annotations

from collections.abc import Mapping, Sequence


class Tokenizer:
    """Thin wrapper around the HF tokenizer with chat-template support."""

    def __init__(self, model_path: str) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_path)

    @property
    def eos_token_ids(self) -> list[int]:
        eos = self._tokenizer.eos_token_id
        if eos is None:
            return []
        if isinstance(eos, (list, tuple)):
            return [int(token_id) for token_id in eos]
        return [int(eos)]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [int(token_id) for token_id in self._tokenizer.encode(text, add_special_tokens=add_special_tokens)]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self._tokenizer.decode(
            [int(token_id) for token_id in token_ids],
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        add_generation_prompt: bool = True,
        **kwargs,
    ) -> list[int]:
        result = self._tokenizer.apply_chat_template(
            [dict(message) for message in messages],
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            **kwargs,
        )
        if isinstance(result, Mapping):
            result = result["input_ids"]
        if len(result) > 0 and isinstance(result[0], (list, tuple)):
            result = result[0]
        return [int(token_id) for token_id in result]

    def new_detokenizer(self, skip_special_tokens: bool = True) -> IncrementalDetokenizer:
        return IncrementalDetokenizer(self, skip_special_tokens=skip_special_tokens)


class IncrementalDetokenizer:
    """Decodes a growing token list, holding back incomplete UTF-8 tails."""

    def __init__(self, tokenizer: Tokenizer, skip_special_tokens: bool = True) -> None:
        self._tokenizer = tokenizer
        self._skip_special_tokens = skip_special_tokens
        self._token_ids: list[int] = []
        self._text = ""

    @property
    def text(self) -> str:
        return self._text

    @property
    def token_ids(self) -> list[int]:
        return list(self._token_ids)

    def add_token(self, token_id: int) -> str:
        self._token_ids.append(int(token_id))
        decoded = self._tokenizer.decode(self._token_ids, skip_special_tokens=self._skip_special_tokens)
        # A trailing replacement char means an incomplete multi-byte UTF-8 sequence.
        stable = decoded.rstrip("\ufffd")
        if not stable.startswith(self._text):
            return ""
        delta = stable[len(self._text) :]
        self._text = stable
        return delta


class StopStringFilter:
    """Holds back enough text to detect stop strings across token boundaries.

    Callers feed the full decoded text decoded so far into :meth:`push`; the
    returned delta is safe to emit.  Once a stop string is seen, ``stopped`` is
    set and no further text is emitted.
    """

    def __init__(self, stop_strings: Sequence[str] = ()) -> None:
        self.stop_strings = [str(stop) for stop in stop_strings if str(stop)]
        max_len = max((len(stop) for stop in self.stop_strings), default=0)
        self._holdback = max(max_len - 1, 0)
        self._emitted = 0
        self.stopped = False

    @property
    def emitted_length(self) -> int:
        return self._emitted

    def push(self, text: str) -> str:
        if self.stopped:
            return ""
        stop_pos: int | None = None
        for stop in self.stop_strings:
            pos = text.find(stop)
            if pos != -1 and (stop_pos is None or pos < stop_pos):
                stop_pos = pos
        if stop_pos is not None:
            self.stopped = True
            delta = text[self._emitted : stop_pos]
            self._emitted = stop_pos
            return delta
        safe_end = len(text) - self._holdback
        if safe_end > self._emitted:
            delta = text[self._emitted : safe_end]
            self._emitted = safe_end
            return delta
        return ""

    def finish(self, text: str) -> str:
        if self.stopped:
            return ""
        delta = text[self._emitted :]
        self._emitted = len(text)
        return delta
