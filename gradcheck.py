"""
gradcheck.py — verify the autograd engine by comparing every analytic gradient
against a finite-difference estimate. If this passes, backprop is correct.

Run:  python gradcheck.py
"""
import numpy as np

import tinygpt.engine as engine
engine.DTYPE = np.float64          # finite differences need double precision

from tinygpt.engine import Tensor, softmax, cross_entropy, embedding  # noqa: E402
from tinygpt.model import GPT                                          # noqa: E402

rng = np.random.default_rng(0)


def numeric_grad(f, x, eps=1e-6):
    """Central-difference gradient of scalar f w.r.t. numpy array x."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f()
        x[i] = old - eps
        fm = f()
        x[i] = old
        grad[i] = (fp - fm) / (2 * eps)
        it.iternext()
    return grad


def check(name, build):
    """build() returns (loss_tensor, [tensors to check]). Compares grads."""
    loss, tensors = build()
    for t in tensors:
        t.grad = None
    loss.backward()
    analytic = [t.grad.copy() for t in tensors]

    max_err = 0.0
    for t, a in zip(tensors, analytic):
        def f():
            return float(build()[0].data)
        n = numeric_grad(f, t.data)
        denom = np.maximum(1e-8, np.abs(a) + np.abs(n))
        err = np.max(np.abs(a - n) / denom)
        max_err = max(max_err, err)
    status = "ok " if max_err < 1e-4 else "FAIL"
    print(f"  [{status}] {name:22s}  max rel err = {max_err:.2e}")
    return max_err < 1e-4


def scalar(x):
    """Collapse a tensor to a scalar loss so backward() has something to chew."""
    return (x * x).sum()


print("gradient checks (analytic vs finite-difference):")
ok = True

# --- individual ops --------------------------------------------------------
a0 = rng.standard_normal((3, 4))
b0 = rng.standard_normal((3, 4))
ok &= check("add", lambda: (lambda A, B: (scalar(A + B), [A, B]))(
    Tensor(a0), Tensor(b0)))
ok &= check("mul", lambda: (lambda A, B: (scalar(A * B), [A, B]))(
    Tensor(a0), Tensor(b0)))

# broadcasting add (bias)
m0 = rng.standard_normal((2, 5, 4))
bias0 = rng.standard_normal((4,))
ok &= check("add-broadcast", lambda: (lambda M, B: (scalar(M + B), [M, B]))(
    Tensor(m0), Tensor(bias0)))

# matmul, batched, with a 2-D weight
x0 = rng.standard_normal((2, 5, 4))
w0 = rng.standard_normal((4, 6))
ok &= check("matmul", lambda: (lambda X, W: (scalar(X @ W), [X, W]))(
    Tensor(x0), Tensor(w0)))

# batched matmul, both 4-D (like attention scores)
q0 = rng.standard_normal((2, 3, 5, 4))
k0 = rng.standard_normal((2, 3, 5, 4))
ok &= check("matmul-4d", lambda: (lambda Q, K: (
    scalar(Q @ K.swapaxes(-1, -2)), [Q, K]))(Tensor(q0), Tensor(k0)))

pos0 = np.abs(a0) + 0.5   # shared array so finite-difference perturbations stick
ok &= check("pow", lambda: (lambda X: (((X ** 3).sum()), [X]))(Tensor(pos0)))
ok &= check("sum-axis", lambda: (lambda X: (
    scalar(X.sum(axis=-1, keepdims=True)), [X]))(Tensor(a0)))
ok &= check("mean-axis", lambda: (lambda X: (
    scalar(X.mean(axis=-1, keepdims=True)), [X]))(Tensor(a0)))
ok &= check("tanh", lambda: (lambda X: (scalar(X.tanh()), [X]))(Tensor(a0)))
ok &= check("softmax", lambda: (lambda X: (
    scalar(softmax(X, axis=-1)), [X]))(Tensor(a0)))
ok &= check("getitem", lambda: (lambda X: (
    scalar(X[:, 1:3]), [X]))(Tensor(a0)))

# embedding
emb_w = rng.standard_normal((7, 4))
emb_idx = np.array([[0, 3, 3], [6, 1, 0]])
ok &= check("embedding", lambda: (lambda W: (
    scalar(embedding(W, emb_idx)), [W]))(Tensor(emb_w)))

# cross-entropy
logits0 = rng.standard_normal((6, 5))
targets0 = rng.integers(0, 5, size=6)
ok &= check("cross_entropy", lambda: (lambda L: (
    cross_entropy(L, targets0), [L]))(Tensor(logits0)))

# --- the whole model end-to-end -------------------------------------------
print("\nfull-model gradient check (tiny GPT):")
gpt = GPT(vocab_size=11, n_embd=8, n_head=2, n_layer=2, block_size=6)
idx = rng.integers(0, 11, size=(2, 6))
tgt = rng.integers(0, 11, size=(2, 6))
params = gpt.parameters()
sub = params[:2] + [params[len(params) // 2], params[-1]]  # spot-check a few
ok &= check("GPT.loss", lambda: (gpt.loss(idx, tgt), sub))

print("\nRESULT:", "ALL GRADIENTS CORRECT" if ok else "SOMETHING IS WRONG")
raise SystemExit(0 if ok else 1)
