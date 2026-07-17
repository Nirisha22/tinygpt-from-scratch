"""
model.py — the GPT itself.

Architecture (decoder-only transformer, the GPT-2 recipe in miniature):

    tokens ─▶ token embedding + positional embedding
           ─▶ N × Transformer Block
                 │  x = x + Attention(LayerNorm(x))     (causal self-attention)
                 │  x = x + MLP(LayerNorm(x))            (2-layer feed-forward)
           ─▶ final LayerNorm
           ─▶ Linear head ─▶ logits over the vocabulary

Everything differentiates automatically because every op comes from engine.py.
"""
import json
import math

import numpy as np

from .engine import Tensor, softmax, cross_entropy
from . import nn
from .nn import Module, Linear, Embedding, LayerNorm, gelu, dropout


class CausalSelfAttention(Module):
    """Multi-head self-attention with a causal mask (a token may only attend to
    itself and earlier tokens — that's what makes it a language *generator*)."""

    def __init__(self, n_embd, n_head, block_size):
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = Linear(n_embd, 3 * n_embd)   # query, key, value in one matmul
        self.proj = Linear(n_embd, n_embd)      # output projection
        # additive mask: 0 where attention is allowed, -1e9 above the diagonal
        mask = np.triu(np.ones((block_size, block_size)), k=1) * -1e9
        self.mask = mask.astype(np.float32)

    def forward(self, x):
        B, T, C = x.shape
        nh, hd = self.n_head, self.head_dim

        qkv = self.qkv(x)                          # (B, T, 3C)
        q = qkv[:, :, 0:C]
        k = qkv[:, :, C:2 * C]
        v = qkv[:, :, 2 * C:3 * C]

        # split heads: (B, T, C) -> (B, nh, T, hd)
        q = q.reshape(B, T, nh, hd).swapaxes(1, 2)
        k = k.reshape(B, T, nh, hd).swapaxes(1, 2)
        v = v.reshape(B, T, nh, hd).swapaxes(1, 2)

        # scaled dot-product attention scores: (B, nh, T, T)
        att = (q @ k.swapaxes(-1, -2)) * (1.0 / math.sqrt(hd))
        att = att + Tensor(self.mask[:T, :T], requires_grad=False)
        att = softmax(att, axis=-1)

        y = att @ v                                # (B, nh, T, hd)
        y = y.swapaxes(1, 2).reshape(B, T, C)      # re-merge heads
        return self.proj(y)

    def parameters(self):
        return self.qkv.parameters() + self.proj.parameters()


class MLP(Module):
    """Position-wise feed-forward network: expand ×4, GELU, project back."""

    def __init__(self, n_embd):
        self.fc = Linear(n_embd, 4 * n_embd)
        self.proj = Linear(4 * n_embd, n_embd)

    def forward(self, x):
        return self.proj(gelu(self.fc(x)))

    def parameters(self):
        return self.fc.parameters() + self.proj.parameters()


class Block(Module):
    """One transformer block: pre-norm attention + pre-norm MLP, both residual.
    Dropout is applied to each sub-layer's output before it is added back."""

    def __init__(self, n_embd, n_head, block_size, dropout_p=0.0):
        self.ln1 = LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
        self.ln2 = LayerNorm(n_embd)
        self.mlp = MLP(n_embd)
        self.p = dropout_p

    def forward(self, x):
        x = x + dropout(self.attn(self.ln1(x)), self.p)
        x = x + dropout(self.mlp(self.ln2(x)), self.p)
        return x

    def parameters(self):
        return (self.ln1.parameters() + self.attn.parameters()
                + self.ln2.parameters() + self.mlp.parameters())


class GPT(Module):
    def __init__(self, vocab_size, n_embd=64, n_head=4, n_layer=3,
                 block_size=64, dropout=0.0):
        self.config = dict(vocab_size=vocab_size, n_embd=n_embd, n_head=n_head,
                           n_layer=n_layer, block_size=block_size,
                           dropout=dropout)
        self.block_size = block_size
        self.dropout_p = dropout
        self.tok_emb = Embedding(vocab_size, n_embd)
        self.pos_emb = Embedding(block_size, n_embd)
        self.blocks = [Block(n_embd, n_head, block_size, dropout)
                       for _ in range(n_layer)]
        self.ln_f = LayerNorm(n_embd)
        self.head = Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx):
        """idx: numpy int array (B, T). Returns logits Tensor (B, T, vocab)."""
        B, T = idx.shape
        assert T <= self.block_size, "sequence longer than block_size"
        tok = self.tok_emb(idx)                       # (B, T, C)
        pos = self.pos_emb(np.arange(T))              # (T, C)
        x = dropout(tok + pos, self.dropout_p)        # embedding dropout
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)                           # (B, T, vocab)

    def train(self):
        nn.set_training(True)

    def eval(self):
        nn.set_training(False)

    def loss(self, idx, targets):
        """Mean cross-entropy of predicting `targets` (B, T) from `idx` (B, T)."""
        logits = self.forward(idx)
        B, T, V = logits.shape
        return cross_entropy(logits.reshape(B * T, V), targets.reshape(-1))

    def parameters(self):
        ps = self.tok_emb.parameters() + self.pos_emb.parameters()
        for block in self.blocks:
            ps += block.parameters()
        ps += self.ln_f.parameters() + self.head.parameters()
        return ps

    # -- text generation -----------------------------------------------------
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None,
                 rng=None):
        """Autoregressively extend `idx` (a 1-D numpy int array of context)."""
        rng = rng or np.random.default_rng()
        idx = np.asarray(idx, dtype=np.int64).reshape(1, -1)
        was_training = nn.TRAINING
        self.eval()                                          # dropout off
        try:
            for _ in range(max_new_tokens):
                ctx = idx[:, -self.block_size:]              # crop to block_size
                logits = self.forward(ctx).data[0, -1]       # last-step logits
                logits = logits / max(temperature, 1e-8)
                if top_k is not None:
                    k = min(int(top_k), logits.shape[-1])    # k can't exceed vocab
                    if k > 0:
                        kth = np.sort(logits)[-k]
                        logits = np.where(logits < kth, -np.inf, logits)
                logits -= logits.max()
                probs = np.exp(logits)
                probs /= probs.sum()
                nxt = rng.choice(len(probs), p=probs)
                idx = np.concatenate([idx, [[nxt]]], axis=1)
        finally:
            nn.set_training(was_training)
        return idx[0]

    # -- checkpointing -------------------------------------------------------
    def save(self, path, tokenizer):
        arrays = {f"p{i}": p.data for i, p in enumerate(self.parameters())}
        meta = dict(config=self.config, chars=tokenizer.chars)
        arrays["meta"] = np.array(json.dumps(meta))
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path):
        from .tokenizer import CharTokenizer
        data = np.load(path, allow_pickle=True)
        meta = json.loads(str(data["meta"]))
        model = cls(**meta["config"])
        for i, p in enumerate(model.parameters()):
            p.data = data[f"p{i}"].astype(np.float32)
        tok = CharTokenizer(meta["chars"])
        return model, tok
