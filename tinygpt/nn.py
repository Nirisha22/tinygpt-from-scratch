"""
nn.py — neural-network building blocks and the Adam optimizer, all built on
top of the autograd `Tensor` from engine.py.

Nothing here knows anything about GPTs specifically. These are the generic
Lego bricks: Linear, Embedding, LayerNorm, GELU, and an optimizer.
"""
import math
import numpy as np

from .engine import Tensor, embedding


class Module:
    """Base class. Subclasses list their trainable tensors in parameters()."""

    def parameters(self):
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def __call__(self, *args):
        return self.forward(*args)


class Linear(Module):
    """y = x @ W (+ b). Weights use Kaiming-ish 1/sqrt(fan_in) scaling."""

    def __init__(self, fan_in, fan_out, bias=True):
        self.w = Tensor(np.random.randn(fan_in, fan_out) / math.sqrt(fan_in))
        self.b = Tensor(np.zeros(fan_out)) if bias else None

    def forward(self, x):
        out = x @ self.w
        if self.b is not None:
            out = out + self.b
        return out

    def parameters(self):
        return [self.w] + ([self.b] if self.b is not None else [])


class Embedding(Module):
    """A lookup table of shape (num_embeddings, dim)."""

    def __init__(self, num_embeddings, dim):
        self.weight = Tensor(np.random.randn(num_embeddings, dim) * 0.02)

    def forward(self, idx):          # idx: numpy int array
        return embedding(self.weight, idx)

    def parameters(self):
        return [self.weight]


class LayerNorm(Module):
    """Normalize the last dimension to zero mean / unit variance, then scale
    and shift. Written out of primitive ops so you can see it is nothing
    magical — the autograd engine differentiates straight through it."""

    def __init__(self, dim, eps=1e-5):
        self.gamma = Tensor(np.ones(dim))
        self.beta = Tensor(np.zeros(dim))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(axis=-1, keepdims=True)
        xc = x - mu
        var = (xc * xc).mean(axis=-1, keepdims=True)
        inv_std = (var + self.eps) ** -0.5
        return xc * inv_std * self.gamma + self.beta

    def parameters(self):
        return [self.gamma, self.beta]


def gelu(x):
    """GELU activation (tanh approximation), built from autograd ops."""
    c = math.sqrt(2.0 / math.pi)
    inner = (x + (x * x * x) * 0.044715) * c
    return x * (inner.tanh() + 1.0) * 0.5


# Global train/eval switch. Dropout is only active while TRAINING is True; the
# model flips it off during generation and validation. (A module-level flag
# keeps the model code simple - no need to thread a `training` arg everywhere.)
TRAINING = True


def set_training(flag):
    global TRAINING
    TRAINING = flag


def dropout(x, p):
    """Inverted dropout: zero each element with prob p and scale the survivors
    by 1/(1-p) so the expected value is unchanged. A no-op outside training or
    when p == 0, which keeps it invisible to the gradient check."""
    if not TRAINING or p <= 0.0:
        return x
    keep = 1.0 - p
    mask = (np.random.random(x.data.shape) < keep).astype(np.float32) / keep
    return x * Tensor(mask, requires_grad=False)   # mul op handles the backward


class Adam:
    """Adam optimizer with optional decoupled weight decay (AdamW)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8,
                 weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        self.t += 1
        bias1 = 1.0 - self.b1 ** self.t
        bias2 = 1.0 - self.b2 ** self.t
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            # Decoupled weight decay (AdamW): shrink weights directly, kept out
            # of the moment estimates so its strength doesn't get rescaled by
            # the adaptive 1/sqrt(v) term.
            if self.wd:
                p.data -= self.lr * self.wd * p.data
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            m_hat = self.m[i] / bias1
            v_hat = self.v[i] / bias2
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
