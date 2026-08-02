# Transformer from Scratch (Python, NumPy only)

A decoder-only Transformer, the architecture behind GPT-style language
models, implemented entirely from scratch in Python using only NumPy. No
PyTorch, TensorFlow, JAX, or any autodiff or ML framework. Every forward
pass, every backward pass, and every gradient is written by hand and
verified with numerical gradient checking.

This is an independent portfolio project. It is
the companion to `java-deep-learning-from-scratch`, a from-scratch MLP and
CNN in Java, gradient-checked, trained on MNIST: the same philosophy,
understanding a modern architecture well enough to implement and verify it
by hand rather than call a library, applied to a harder architecture.

The end result will be a small but real language model, trained on an
actual text corpus, that generates text, with every component individually
tested and every backward pass numerically gradient-checked.

## Project structure

```
python-transformer-from-scratch/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── pytest.ini
├── src/
│   └── transformer/
│       ├── __init__.py
│       ├── tokenizer.py          Character-level tokenizer
│       ├── embeddings.py         Token embeddings and sinusoidal positional encoding
│       ├── attention.py          Scaled dot-product attention (planned)
│       ├── multi_head_attention.py   (planned)
│       ├── layer_norm.py         (planned)
│       ├── feed_forward.py       (planned)
│       ├── transformer_block.py  (planned)
│       ├── model.py              (planned)
│       ├── optimizer.py          (planned)
│       ├── trainer.py            (planned)
│       └── generate.py           (planned)
├── tests/
│   ├── test_tokenizer.py
│   ├── test_embeddings.py
│   └── (more test files added per milestone)
├── data/                         Text corpus, added at the training milestone
├── scripts/                      train.py and generate.py, added later
└── training_logs/                Saved output from real training runs
```

## How to run the tests

From the repository root:

```
pip install -r requirements.txt
pytest tests/ -v
```

`pytest.ini` points pytest at `src/` so the tests can import the
`transformer` package directly without an install step.

## The math, briefly

**Character tokenizer.** The vocabulary is the set of unique characters in
the training text, sorted for a deterministic id assignment. Encoding maps
each character to its id; decoding is the inverse lookup. No subword
merging, no special tokens yet; the smallest possible tokenizer that still
lets the rest of the pipeline be tested end to end.

**Token embeddings.** A learnable matrix of shape `(vocab_size, d_model)`.
Looking up a token id is a row selection from this matrix. The values start
as small random draws (`N(0, 0.02)`) so early dot products in attention
do not saturate the softmax before training begins.

**Sinusoidal positional encoding.** Since attention has no built in notion
of sequence order, a fixed, non learnable vector is added to each token
embedding to inject position information:

```
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

Even dimensions get a sine, odd dimensions get a cosine, at wavelengths
that grow geometrically across the embedding dimension. Because it has no
parameters, it needs no backward pass; it is simply added to the token
embedding before the first transformer block.

## Development history

**Milestone 1: tokenizer and embeddings** (`feature/tokenizer-and-embeddings`)

Built the character level tokenizer with round trip encode and decode,
the learnable token embedding lookup table, and the sinusoidal positional
encoding from the original Transformer paper. Tests cover round trip
tokenization, deterministic vocabulary construction, correct embedding
output shapes, and the expected structure of the positional encoding
(bounded values, distinct across positions, known values at position
zero).

## Why from scratch

Frameworks hide the exact mechanics of backpropagation through attention,
layer normalization, and residual connections behind automatic
differentiation. Implementing and gradient checking every piece by hand is
the difference between having used a Transformer and understanding how one
actually computes and learns.

## License

MIT, see `LICENSE`.
