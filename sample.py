"""
sample.py — generate text from a trained checkpoint.

Usage:
    python sample.py                              # 500 chars, prompt = newline
    python sample.py --prompt "Curiosity is"
    python sample.py --tokens 800 --temperature 0.7 --top-k 20
"""
import argparse
import sys

import numpy as np

from tinygpt.model import GPT

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.npz")
    ap.add_argument("--prompt", default="\n")
    ap.add_argument("--tokens", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    model, tok = GPT.load(args.model)
    rng = np.random.default_rng(args.seed)

    # keep only characters the model actually knows; if nothing survives (e.g.
    # the default "\n" prompt on a newline-free vocab), fall back to a real
    # vocab char so encode() can't KeyError.
    prompt = "".join(c for c in args.prompt if c in tok.stoi) or tok.chars[0]
    ctx = tok.encode(prompt)
    out = model.generate(ctx, max_new_tokens=args.tokens,
                         temperature=args.temperature,
                         top_k=args.top_k, rng=rng)
    print(tok.decode(out))


if __name__ == "__main__":
    main()
