"""
tokenizer.py — a character-level tokenizer.

The simplest possible tokenizer: every distinct character in the training text
becomes one token. No BPE, no vocab files to download. `vocab_size` is just the
number of unique characters, which for English text is usually 60-90.
"""
import numpy as np


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    def encode(self, s):
        return np.array([self.stoi[c] for c in s], dtype=np.int64)

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)
