"""
engine.py — a tiny reverse-mode autograd engine (a mini-PyTorch in ~250 lines).

Everything in this GPT is built on the `Tensor` class below. A Tensor wraps a
numpy array and remembers how it was produced, so that calling `.backward()` on
a scalar walks the computation graph in reverse and fills in every `.grad`.

This is the piece people usually hand-wave as "and then the framework does
backprop for you". Here there is no framework — it's all right here.
"""
import numpy as np

# Global dtype. float32 is fast enough for training on CPU; the gradient-check
# script flips this to float64 so finite-difference checks are accurate.
DTYPE = np.float32

# Shared sentinels used to tear a graph down after backward() (see below).
_NOOP = lambda: None          # noqa: E731
_EMPTY = frozenset()


def _as_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x, requires_grad=False)


def _unbroadcast(grad, shape):
    """Sum `grad` back down to `shape`, undoing numpy broadcasting.

    When a (C,) bias is added to a (B, T, C) activation, the forward pass
    broadcasts the bias across B and T. The gradient therefore has shape
    (B, T, C) and must be summed back to (C,) before it lands on the bias.
    """
    # 1) collapse any extra leading dimensions the broadcast added
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # 2) collapse dimensions that were size-1 in the original operand
    for i, s in enumerate(shape):
        if s == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    """An n-dimensional array that tracks gradients."""

    def __init__(self, data, _children=(), _op="", requires_grad=True):
        self.data = np.asarray(data, dtype=DTYPE)
        self.grad = None                     # filled in by backward()
        self.requires_grad = requires_grad
        self._backward = lambda: None        # closure: push grad to children
        self._prev = set(_children)          # nodes that produced this one
        self._op = _op                       # debug label

    # -- gradient bookkeeping ------------------------------------------------
    def _accumulate(self, g):
        """Add gradient `g` to this tensor, undoing any broadcasting first.

        We never mutate a `.grad` array in place (accumulation always rebinds
        to a fresh sum, and the optimizer only reads grads), so it is safe to
        alias rather than copy on the first write — a real speedup.
        """
        if not self.requires_grad:
            return
        g = _unbroadcast(g, self.data.shape)
        self.grad = g if self.grad is None else self.grad + g

    # -- core ops ------------------------------------------------------------
    def __add__(self, other):
        other = _as_tensor(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _backward():
            self._accumulate(out.grad)
            other._accumulate(out.grad)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = _as_tensor(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward():
            self._accumulate(out.grad * other.data)
            other._accumulate(out.grad * self.data)

        out._backward = _backward
        return out

    def __matmul__(self, other):
        other = _as_tensor(other)
        out = Tensor(self.data @ other.data, (self, other), "@")

        def _backward():
            # d(A@B)/dA = grad @ B^T ; d(A@B)/dB = A^T @ grad
            self._accumulate(out.grad @ np.swapaxes(other.data, -1, -2))
            other._accumulate(np.swapaxes(self.data, -1, -2) @ out.grad)

        out._backward = _backward
        return out

    def __pow__(self, p):
        assert isinstance(p, (int, float)), "only scalar powers supported"
        out = Tensor(self.data ** p, (self,), f"**{p}")

        def _backward():
            self._accumulate(out.grad * (p * self.data ** (p - 1)))

        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._accumulate(np.broadcast_to(g, self.data.shape))

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        if axis is None:
            n = self.data.size
        else:
            axes = axis if isinstance(axis, tuple) else (axis,)
            n = int(np.prod([self.data.shape[a] for a in axes]))
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, (self,), "tanh")

        def _backward():
            self._accumulate(out.grad * (1.0 - t * t))

        out._backward = _backward
        return out

    def swapaxes(self, a, b):
        out = Tensor(np.swapaxes(self.data, a, b), (self,), "swapaxes")

        def _backward():
            self._accumulate(np.swapaxes(out.grad, a, b))

        out._backward = _backward
        return out

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), (self,), "reshape")

        def _backward():
            self._accumulate(out.grad.reshape(self.data.shape))

        out._backward = _backward
        return out

    def __getitem__(self, idx):
        out = Tensor(self.data[idx], (self,), "getitem")
        # Basic indexing (slices/ints) never repeats an element, so a plain
        # in-place add is correct and far faster than np.add.at. Only fall back
        # to add.at for fancy indexing, where indices may repeat.
        key = idx if isinstance(idx, tuple) else (idx,)
        basic = all(isinstance(k, (slice, int)) or k is Ellipsis or k is None
                    for k in key)

        def _backward():
            g = np.zeros_like(self.data)
            if basic:
                g[idx] += out.grad
            else:
                np.add.at(g, idx, out.grad)
            self._accumulate(g)

        out._backward = _backward
        return out

    # -- convenience wrappers ------------------------------------------------
    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-_as_tensor(other))

    def __rsub__(self, other):
        return _as_tensor(other) + (-self)

    def __truediv__(self, other):
        other = _as_tensor(other)
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return _as_tensor(other) * (self ** -1)

    __radd__ = __add__
    __rmul__ = __mul__

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, op={self._op!r})"

    # -- the one that does the magic ----------------------------------------
    def backward(self, free_graph=True):
        """Reverse-mode autodiff. Call on a scalar loss.

        Each op stores its local gradient rule as a closure on the output node,
        and that closure captures the output node itself (it reads `out.grad`).
        That is an `out <-> closure` reference cycle, so the graph can only be
        reclaimed by Python's cyclic garbage collector, not by refcounting —
        and across thousands of training steps the uncollected graphs pile up
        into gigabytes. After the backward pass we no longer need those
        closures, so we drop them, which breaks the cycles and lets each step's
        graph free the instant `loss` goes out of scope. Set free_graph=False
        if you need to call backward() on the same graph twice.
        """
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)
        self.grad = np.ones_like(self.data)   # d(loss)/d(loss) = 1
        for node in reversed(topo):
            node._backward()

        if free_graph:
            for node in topo:
                node._backward = _NOOP
                node._prev = _EMPTY


# ---------------------------------------------------------------------------
# Functional ops that are cleaner (and more numerically stable) written as
# single fused primitives than composed from the pieces above.
# ---------------------------------------------------------------------------
def softmax(x, axis=-1):
    """Numerically stable softmax with an exact analytic backward."""
    shifted = x.data - x.data.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    p = e / e.sum(axis=axis, keepdims=True)
    out = Tensor(p, (x,), "softmax")

    def _backward():
        # Jacobian-vector product for softmax:  dx = p * (g - sum(g*p))
        dot = (out.grad * p).sum(axis=axis, keepdims=True)
        x._accumulate(p * (out.grad - dot))

    out._backward = _backward
    return out


def cross_entropy(logits, targets):
    """Mean cross-entropy over a batch.

    logits : Tensor of shape (N, V)
    targets: numpy int array of shape (N,)
    Returns a scalar Tensor. The gradient (softmax - onehot)/N is the classic
    result and is folded in directly, which is both simpler and stabler than
    routing log/exp through the autograd graph.
    """
    x = logits.data
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    Z = e.sum(axis=-1, keepdims=True)
    logp = x - np.log(Z)
    N = targets.shape[0]
    loss = -logp[np.arange(N), targets].mean()
    out = Tensor(loss, (logits,), "cross_entropy")

    def _backward():
        probs = e / Z
        probs[np.arange(N), targets] -= 1.0
        logits._accumulate(probs / N * out.grad)

    out._backward = _backward
    return out


def embedding(weight, idx):
    """Row lookup: weight[idx]. `idx` is a plain numpy int array (no grad)."""
    out = Tensor(weight.data[idx], (weight,), "embedding")

    def _backward():
        g = np.zeros_like(weight.data)
        np.add.at(g, idx, out.grad)      # scatter-add for repeated tokens
        weight._accumulate(g)

    out._backward = _backward
    return out
