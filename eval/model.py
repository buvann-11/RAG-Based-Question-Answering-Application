"""Runs a local GGUF model one prompt at a time, with thinking switched off.

Every answer is saved next to the results, so a stopped run carries on where it was.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Jinja2ChatFormatter

CONTEXT_SIZE = 4096
STOP_TOKENS = {"<|im_end|>", "<|end|>", "<|endoftext|>", "<end_of_turn>", "<turn|>"}


class LocalModel:
    def __init__(self, path: Path, saved: Path) -> None:
        self.name = path.name
        self.saved = saved
        self.answers: dict[str, str] = {}
        if saved.exists():
            self.answers = dict(json.loads(line) for line in saved.read_text().splitlines())
        self.llama = Llama(str(path), n_ctx=CONTEXT_SIZE, n_batch=1024, n_threads=os.cpu_count(), verbose=False)
        bos, eos = self.llama.token_bos(), self.llama.token_eos()
        self.format = Jinja2ChatFormatter(
            self.llama.metadata["tokenizer.chat_template"],
            bos_token=self._text(bos) if bos >= 0 else "",
            eos_token=self._text(eos),
        )
        self.word_tokens = {
            word: [
                tokens[0]
                for text in (word, word.capitalize(), " " + word, " " + word.capitalize())
                if len(tokens := self.llama.tokenize(text.encode(), add_bos=False)) == 1
            ]
            for word in ("yes", "no")
        }

    def _text(self, token: int) -> str:
        return self.llama.detokenize([token], special=True).decode("utf-8", "ignore")

    def _logits(self) -> np.ndarray:
        return np.ctypeslib.as_array(self.llama._ctx.get_logits_ith(-1), shape=(self.llama.n_vocab(),))

    def _read(self, prompt: str) -> None:
        text = self.format(messages=[{"role": "user", "content": prompt}], enable_thinking=False).prompt
        self.llama.reset()
        self.llama._ctx.kv_cache_clear()
        self.llama.eval(self.llama.tokenize(text.encode("utf-8"), add_bos=False, special=True))

    def _remember(self, kind: str, prompt: str, compute) -> str:
        key = hashlib.sha256(json.dumps([self.name, kind, prompt]).encode()).hexdigest()
        if key not in self.answers:
            self.answers[key] = compute()
            with self.saved.open("a") as file:
                file.write(json.dumps([key, self.answers[key]]) + "\n")
        return self.answers[key]

    def yes_or_no(self, prompt: str) -> str:
        return self._remember("yes_or_no", prompt, lambda: self._choose(prompt))

    def write(self, prompt: str, max_tokens: int) -> str:
        return self._remember(f"write {max_tokens}", prompt, lambda: self._generate(prompt, max_tokens))

    def _choose(self, prompt: str) -> str:
        """Compares how likely the model finds 'yes' and 'no' as its next word."""
        self._read(prompt)
        best = {word: self._logits()[ids].max() for word, ids in self.word_tokens.items()}
        return "no" if best["no"] > best["yes"] else "yes"

    def _generate(self, prompt: str, max_tokens: int) -> str:
        """Always takes the most likely next word, so runs can be repeated exactly."""
        self._read(prompt)
        tokens: list[int] = []
        for _ in range(max_tokens):
            token = int(self._logits().argmax())
            if token == self.llama.token_eos() or self._text(token) in STOP_TOKENS:
                break
            tokens.append(token)
            self.llama.eval([token])
        return self.llama.detokenize(tokens).decode("utf-8", "ignore")
