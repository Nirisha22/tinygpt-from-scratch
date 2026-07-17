"""
selftest.py - one command that verifies the whole project works end to end.

    python selftest.py

Runs: the gradient check (backprop correctness), a learning test (can it
actually reduce loss?), a save/load round-trip, text generation, dropout
behavior, and regression checks for the edge cases fixed during review.
Exits 0 if everything passes.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

from tinygpt import GPT, CharTokenizer
from tinygpt import nn
from tinygpt.nn import Adam, dropout
from tinygpt.engine import Tensor

passed = failed = 0


def check(name, cond, info=""):
    global passed, failed
    ok = bool(cond)
    passed += ok
    failed += (not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   {info}" if info else ""))


def batch(ids, rng, T=16, B=8):
    ix = rng.integers(0, len(ids) - T - 1, size=B)
    return (np.stack([ids[i:i + T] for i in ix]),
            np.stack([ids[i + 1:i + 1 + T] for i in ix]))


print("tinygpt self-test\n" + "-" * 50)

# 1. backprop correctness (run the dedicated gradient checker) --------------
here = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, os.path.join(here, "gradcheck.py")],
                   capture_output=True, text=True)
check("gradient check (analytic == numerical)",
      r.returncode == 0 and "ALL GRADIENTS CORRECT" in r.stdout)

# 2. it can actually learn (overfit a repetitive corpus) --------------------
text = "the quick brown fox jumps over the lazy dog. " * 30
tok = CharTokenizer.from_text(text)
ids = tok.encode(text)
rng = np.random.default_rng(0)
m = GPT(tok.vocab_size, n_embd=32, n_head=2, n_layer=2, block_size=16)
opt = Adam(m.parameters(), lr=3e-3)
l0 = float(m.loss(*batch(ids, rng)).data)
for _ in range(150):
    xb, yb = batch(ids, rng)
    loss = m.loss(xb, yb)
    opt.zero_grad(); loss.backward(); opt.step()
l1 = float(m.loss(*batch(ids, rng)).data)
check("model learns (loss falls sharply)", l1 < 0.5 * l0, f"{l0:.2f} -> {l1:.2f}")

# 3. save / load round-trip -------------------------------------------------
path = os.path.join(tempfile.gettempdir(), "tinygpt_selftest.npz")
m.save(path, tok)
m2, tok2 = GPT.load(path)
xb, _ = batch(ids, rng)
check("save/load reproduces logits exactly",
      np.allclose(m.forward(xb).data, m2.forward(xb).data, atol=1e-6))
check("save/load restores the vocabulary", tok2.chars == tok.chars)

# 4. generation -------------------------------------------------------------
out = m.generate(tok.encode("the "), max_new_tokens=40, top_k=10,
                 rng=np.random.default_rng(1))
check("generation returns the right length & valid tokens",
      len(out) == 44 and all(0 <= int(i) < tok.vocab_size for i in out))

# 5. dropout behaves (on in training, off in eval) --------------------------
nn.set_training(True)
x = Tensor(np.ones((400,)))
frac0 = float(np.mean(dropout(x, 0.5).data == 0))
check("dropout zeros ~half of units while training", 0.35 < frac0 < 0.65,
      f"{frac0:.2f} zeroed")
nn.set_training(False)
check("dropout is a no-op in eval mode",
      np.array_equal(dropout(x, 0.5).data, x.data))
nn.set_training(True)

# 6. regressions for the edge cases fixed during review ---------------------
try:
    m.generate(tok.encode("the"), 3, top_k=9999, rng=np.random.default_rng(0))
    check("top_k larger than vocab does not crash", True)
except Exception as e:
    check("top_k larger than vocab does not crash", False, repr(e))

tok_nl = CharTokenizer.from_text("abcabcabcabc")           # no newline in vocab
seed = "\n" if "\n" in tok_nl.stoi else tok_nl.chars[0]
try:
    GPT(tok_nl.vocab_size, n_embd=16, n_head=2, n_layer=1, block_size=8) \
        .generate(tok_nl.encode(seed), 4, top_k=5, rng=np.random.default_rng(0))
    check("generation works on a newline-free corpus", True)
except Exception as e:
    check("generation works on a newline-free corpus", False, repr(e))

print("-" * 50)
print(f"{passed} passed, {failed} failed")
sys.exit(0 if failed == 0 else 1)
