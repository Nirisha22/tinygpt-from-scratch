"""
train.py — train the from-scratch GPT on a text file.

Usage:
    python train.py                       # sensible defaults on data/input.txt
    python train.py --iters 6000 --lr 3e-3
    python train.py --data path/to/your.txt

Everything runs on CPU with numpy. Defaults are tuned to train in a few minutes
and produce recognizable English on the bundled corpus.
"""
import argparse
import math
import sys
import time

import numpy as np

from tinygpt.tokenizer import CharTokenizer
from tinygpt.model import GPT
from tinygpt.nn import Adam

# Windows consoles default to cp1252; make sure model output can print.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def get_batch(data, block_size, batch_size, rng):
    """Grab `batch_size` random windows of length block_size (+1 for targets)."""
    ix = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[i:i + block_size] for i in ix])
    y = np.stack([data[i + 1:i + 1 + block_size] for i in ix])
    return x, y


def lr_schedule(it, total, base_lr, warmup=100, min_frac=0.1):
    """Linear warmup then cosine decay to `min_frac` of the base rate."""
    if it < warmup:
        return base_lr * it / warmup
    progress = (it - warmup) / max(1, total - warmup)
    min_lr = base_lr * min_frac
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/input.txt")
    ap.add_argument("--out", default="model.npz")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--n-embd", type=int, default=64)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-layer", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="dropout rate; try 0.1-0.2 on larger corpora")
    ap.add_argument("--save-best", action="store_true",
                    help="save the lowest-validation-loss checkpoint instead "
                         "of the final one (better on bigger corpora)")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)

    # ---- data ----
    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()
    tok = CharTokenizer.from_text(text)
    ids = tok.encode(text)
    n = int(0.9 * len(ids))
    train_data, val_data = ids[:n], ids[n:]
    print(f"corpus: {len(ids):,} chars | vocab: {tok.vocab_size} | "
          f"train/val: {len(train_data):,}/{len(val_data):,}")

    # A window needs block_size+1 chars, and we sample windows from BOTH the
    # train and (smaller) val split. Clamp block_size so tiny corpora still run
    # instead of crashing later inside get_batch's rng.integers(0, <=0).
    max_block = min(len(train_data), len(val_data)) - 2
    if max_block < 1:
        sys.exit(f"corpus too small: need more text (each split must exceed "
                 f"block_size+1). Give a larger --data file.")
    if args.block_size > max_block:
        print(f"  note: --block-size {args.block_size} is too large for this "
              f"corpus; clamping to {max_block}")
        args.block_size = max_block

    # ---- model ----
    model = GPT(tok.vocab_size, n_embd=args.n_embd, n_head=args.n_head,
                n_layer=args.n_layer, block_size=args.block_size,
                dropout=args.dropout)
    n_params = sum(p.data.size for p in model.parameters())
    print(f"model: {n_params:,} parameters "
          f"({args.n_layer} layers, {args.n_head} heads, {args.n_embd} dims)")

    opt = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    @np.errstate(all="ignore")
    def estimate_val_loss(batches=10):
        model.eval()                       # dropout off for a clean estimate
        losses = []
        for _ in range(batches):
            xb, yb = get_batch(val_data, args.block_size, args.batch_size, rng)
            losses.append(float(model.loss(xb, yb).data))
        model.train()
        return float(np.mean(losses))

    # ---- training loop ----
    print("\ntraining...")
    t0 = time.time()
    best_val = float("inf")
    for it in range(1, args.iters + 1):
        opt.lr = lr_schedule(it, args.iters, args.lr)
        xb, yb = get_batch(train_data, args.block_size, args.batch_size, rng)
        loss = model.loss(xb, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if it % args.eval_every == 0 or it == 1:
            val = estimate_val_loss()
            dt = time.time() - t0
            star = ""
            if args.save_best and val < best_val:
                best_val = val
                model.save(args.out, tok)          # keep the best-so-far
                star = "  <- saved (best)"
            print(f"  iter {it:5d}/{args.iters} | train {float(loss.data):.3f} "
                  f"| val {val:.3f} | {dt:5.1f}s{star}")

    # ---- save + a sample ----
    if args.save_best:
        # the best checkpoint is already on disk; reload it so the sample below
        # reflects what was actually saved, not the final (more overfit) weights
        print(f"\nbest val {best_val:.3f} checkpoint saved -> {args.out}")
        model, tok = GPT.load(args.out)
    else:
        model.save(args.out, tok)
        print(f"\nsaved -> {args.out}")

    print("\n--- sample from the trained model ---")
    # Seed with a newline if the corpus has one (nice "start of a line"), else
    # fall back to the first vocab char so a newline-free corpus still samples.
    seed = "\n" if "\n" in tok.stoi else tok.chars[0]
    start = tok.encode(seed)
    out = model.generate(start, max_new_tokens=400, temperature=0.8,
                         top_k=20, rng=rng)
    print(tok.decode(out))


if __name__ == "__main__":
    main()
