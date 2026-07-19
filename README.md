# tinygpt — a GPT built from scratch, in pure Python + NumPy
# 🧠 TinyGPT From Scratch

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python"/>
  <img src="https://img.shields.io/badge/NumPy-Neural%20Networks-013243?style=for-the-badge&logo=numpy"/>
  <img src="https://img.shields.io/badge/Transformer-GPT-purple?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Status-Completed-success?style=for-the-badge"/>
</p>

---

## 📖 Overview

TinyGPT is a lightweight implementation of a GPT-style Transformer language model built completely from scratch using **Python** and **NumPy**.

The purpose of this project is to understand the internal working of modern Large Language Models by implementing every major component manually instead of relying on frameworks such as PyTorch or TensorFlow.

This project demonstrates the complete workflow of training and generating text using a custom-built Transformer architecture.

---

# ✨ Features

- 🧠 GPT-style Transformer Architecture
- 🔤 Character-level Tokenizer
- ⚡ Multi-Head Self Attention
- 📚 Transformer Blocks
- 🎯 Feed Forward Neural Networks
- 🔄 Layer Normalization
- 📈 Adam Optimizer
- 📝 Model Training Pipeline
- 💬 Text Generation
- ✅ Gradient Checking
- 💾 Model Saving & Loading

---

# 🛠 Tech Stack

- Python
- NumPy
- Transformer Architecture
- Deep Learning Fundamentals

---

# 📂 Project Structure

```text
tinygpt/
│
├── assets/                 # Images & documentation
├── data/                   # Training dataset
├── tinygpt/
│   ├── engine.py
│   ├── model.py
│   ├── nn.py
│   ├── tokenizer.py
│   └── __init__.py
│
├── train.py                # Model training
├── sample.py               # Text generation
├── gradcheck.py            # Gradient verification
├── selftest.py             # Project tests
├── requirements.txt
├── model.npz               # Saved model
└── README.md
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/Nirisha22/tinygpt_from_scratch.git
```

Go into the project

```bash
cd tinygpt_from_scratch
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# 🚀 Train the Model

```bash
python train.py
```

The model will begin training on the provided dataset and save the learned parameters after training.

---

# 💬 Generate Text

```bash
python sample.py
```

Example prompt

```
Artificial Intelligence
```

Example generated output

```
Artificial Intelligence is transforming the way humans interact with technology...
```

---

# 🧠 Learning Objectives

This project was built to gain a deeper understanding of:

- Transformer Architecture
- Self Attention Mechanism
- Tokenization
- Neural Networks
- Gradient Backpropagation
- Optimizers
- Language Modeling
- Text Generation

---

# 📌 Future Improvements

- Byte Pair Encoding (BPE) Tokenizer
- Larger Dataset Support
- GPU Acceleration
- Better Sampling Strategies
- Hugging Face Model Export
- Web Interface using Streamlit
- Fine-Tuning Support

---

# 🎯 Skills Demonstrated

- Python Programming
- Machine Learning Fundamentals
- Deep Learning Concepts
- Transformer Models
- Large Language Models
- Software Engineering
- Problem Solving

---

# 👩‍💻 Author

**Nirisha Chowdary**

- GitHub: https://github.com/Nirisha22
- Portfolio: https://nirisha-portfolio.netlify.app
- LinkedIn: https://www.linkedin.com/in/nirisha-chowdary-368335248/

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub.

It motivates me to build and share more AI projects.

---

<p align="center">
Built with ❤️ by Nirisha Chowdary
</p>
A complete, working **GPT language model** with **no deep-learning framework** —
no PyTorch, no TensorFlow, no autograd library. The only dependency is NumPy, and
even the automatic differentiation (backpropagation) is written by hand, from
scratch, in ~250 readable lines.

This is a learning project: the goal is to be able to read *every* line and
understand exactly how a transformer trains and generates text. It trains on a
laptop CPU in a few minutes.

> 📄 A full illustrated write-up is included: **[tinygpt-from-scratch.pdf](tinygpt-from-scratch.pdf)**.

---

## It learns

Trained on a tiny bundled essay (~7 KB), the loss falls from "random guessing"
to fluent recall of the text:

![Training loss curve](assets/loss_curve.png)

The purple line (training loss) keeps falling; the pink line (validation loss)
bottoms out and turns back up — with so little text the model starts *memorizing*
rather than *generalizing*. That's overfitting, and watching it happen is part of
the lesson.

## It generates

Text written character-by-character by the trained model, continuing a prompt:

```
$ python sample.py --prompt "Every large thing " --temperature 0.5

Every large thing was once a small thing that someone refused to abandon. The
first line of code you write will look nothing like the program it becomes, and
that is not a failure, it is the shape of all honest work. You begin in
confusion and you end in clarity, and the road between them is made of small
questions...
```

---

## Quick start

```bash
pip install numpy          # the one and only dependency

python selftest.py         # verify the whole thing works (9 checks)
python train.py            # train on the bundled essay (a few minutes)
python sample.py --prompt "Curiosity is "     # generate text
```

### Prefer clicking to typing?

Double-click launchers are included for Windows (no terminal needed):

- **`train-the-model.bat`** — trains the model and saves it.
- **`generate-text.bat`** — asks you for a phrase and writes text from it, on a loop.
- **`publish-to-github.bat`** — pushes this project to your GitHub account.

## Publishing to GitHub

To put this project on GitHub, double-click **`publish-to-github.bat`** and
answer two questions, or follow **[PUBLISHING.md](PUBLISHING.md)** for the
manual steps.

---

## What's inside

```
tinygpt/
  engine.py      the autograd engine — a tiny "Tensor" that tracks gradients   ← the heart
  nn.py          Linear, Embedding, LayerNorm, GELU, dropout, and Adam
  model.py       the GPT: attention, MLP, transformer blocks, generation
  tokenizer.py   character-level tokenizer
train.py         the training loop (with cosine LR schedule)
sample.py        generate text from a saved checkpoint
gradcheck.py     verifies every gradient against finite differences
selftest.py      one command to check everything works
data/input.txt   the training corpus (swap in any .txt you like)
```

### The three ideas, in order

1. **`engine.py` — automatic differentiation.** A `Tensor` wraps a NumPy array
   and remembers the operation that produced it. Building an expression builds a
   graph; calling `.backward()` on the final scalar walks that graph in reverse
   and fills in every `.grad`. This is the whole trick behind every deep-learning
   framework, laid bare.
2. **`nn.py` + `model.py` — the transformer.** A standard GPT-2-style decoder:
   token + positional embeddings → N transformer blocks (causal multi-head
   self-attention + a feed-forward MLP, each with a residual connection and
   pre-LayerNorm) → a linear head producing a probability for the next character.
3. **`train.py` — learning.** Predict the next character, measure cross-entropy
   loss, call `.backward()`, let Adam nudge the weights. Repeat.

## Is the math actually right?

Yes — and you can check it yourself. `python gradcheck.py` compares every
analytic gradient against a numerical estimate, for every operation and for the
full model. They match to ~1e-8:

```
[ok] matmul          max rel err = 1.8e-08
[ok] softmax         max rel err = 1.3e-09
[ok] cross_entropy   max rel err = 2.4e-08
[ok] GPT.loss        max rel err = 1.9e-06
RESULT: ALL GRADIENTS CORRECT
```

---

## Training on your own text

Point it at any UTF-8 text file — a book, song lyrics, code, your own writing:

```bash
python train.py --data path/to/your.txt --iters 6000
```

For a **larger** corpus (the single biggest lever for coherent output), turn on
regularization so the model generalizes instead of memorizing:

```bash
python train.py --data big.txt --dropout 0.15 --save-best
```

- `--dropout 0.1-0.2` randomly drops units during training to reduce overfitting.
- `--save-best` keeps the checkpoint with the lowest validation loss, not the
  final (most overfit) one.

### Useful knobs

`train.py`: `--iters`, `--block-size` (context length), `--n-embd`, `--n-head`,
`--n-layer`, `--lr`, `--dropout`, `--save-best`.

`sample.py`: `--prompt`, `--tokens` (how much to write), `--temperature`
(low = safe/repetitive, high = surprising), `--top-k`.

## What to expect

This is a *tiny* model. On a small corpus it clearly learns English — real words,
plausible word shapes, punctuation, capitals after periods, the rhythm of the
text — but it isn't fluent prose. Watching gibberish resolve into words as the
loss falls is the whole point. For genuinely coherent output, feed it a lot more
text (and use `--dropout`/`--save-best`).
