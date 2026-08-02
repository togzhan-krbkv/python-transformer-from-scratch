# Transformer from Scratch (Python, NumPy only)

A decoder-only Transformer, the architecture behind GPT-style language
models, implemented entirely from scratch in Python using only NumPy. No
PyTorch, TensorFlow, JAX, or any autodiff or ML framework. Every forward
pass, every backward pass, and every gradient is written by hand and
verified with numerical gradient checking.

This is an independent portfolio project. It is the companion to
`java-deep-learning-from-scratch`, a from-scratch MLP and CNN in Java,
gradient-checked, trained on MNIST: the same philosophy, understanding a
modern architecture well enough to implement and verify it by hand rather
than call a library, applied to a harder architecture.

The end result will be a small but real language model, trained on an
actual text corpus, that generates text, with every component individually
tested and every backward pass numerically gradient-checked.

## Project status

In progress. Milestone 3 of 8 complete: multi-head attention.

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
│       ├── attention.py          Scaled dot-product attention (forward, backward, causal mask)
│       ├── linear.py             Shared dense layer (forward, backward); not in the original file list, added because multi-head attention's four projections need it and feed-forward will too
│       ├── multi_head_attention.py   Multi-head attention (forward, backward, causal mask)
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
│   ├── test_attention.py
│   ├── test_linear.py
│   ├── test_multi_head_attention.py
│   ├── gradient_check_utils.py   Shared finite-difference gradient check helper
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

**Scaled dot-product attention.** For queries `Q`, keys `K`, and values `V`:

```
Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + mask) V
```

The dot product `Q K^T` scores how well each query matches each key; the
`1 / sqrt(d_k)` scaling keeps those scores from growing too large as the
key dimension grows, which would otherwise push softmax into a region
with vanishing gradients. The optional additive mask lets a position be
excluded from attention entirely by setting its score to negative
infinity before the softmax, so its weight becomes exactly zero.

For the decoder, a causal mask sets every future position (`j > i` for
query position `i`) to negative infinity, so a token can only attend to
itself and the tokens before it. This is what makes autoregressive
generation well defined: at generation time, position `i` has no way to
see information from positions it has not generated yet.

The backward pass differentiates through the softmax explicitly. For a
softmax row `w = softmax(x)`, the Jacobian-vector product for an upstream
gradient `dw` is `dx = w * (dw - sum(dw * w))`, which follows directly
from `d(softmax_i)/d(x_j) = softmax_i * (1[i=j] - softmax_j)`. Everything
downstream of that (the `1/sqrt(d_k)` scale and the `Q K^T` matmul) is
ordinary matrix calculus. All three input gradients (`dQ`, `dK`, `dV`)
are checked numerically with finite differences, with and without the
causal mask, before being trusted.

**Multi-head attention.** Instead of running attention once on the full
`d_model`-dimensional queries, keys, and values, the input is projected
into `h` smaller sets (heads), each of dimension `d_head = d_model / h`,
via learned matrices `W_Q`, `W_K`, `W_V`:

```
head_i = Attention(x W_Q_i, x W_K_i, x W_V_i)
MultiHead(x) = Concat(head_1, ..., head_h) W_O
```

Each head can learn to attend to a different kind of relationship between
positions (e.g. one head tracking nearby tokens, another tracking longer
range dependencies) since each has its own projection weights. The
per-head outputs are concatenated back to `d_model` and passed through a
final output projection `W_O`.

The four projections (`W_Q`, `W_K`, `W_V`, `W_O`) are a shared `Linear`
building block (`y = x W + b`), reused rather than reimplemented, since
the upcoming feed-forward network needs the same forward and backward
mechanics. Splitting into heads and merging back is a pure reshape and
transpose, so it carries no gradient of its own; the backward pass through
it is just the same reshape and transpose applied to the incoming
gradient before handing it to each projection's backward pass. Since the
input `x` feeds three separate projections, `dx` is the sum of the three
paths back through `W_Q`, `W_K`, and `W_V`, by the multivariate chain
rule. Every projection's weight gradient, and the gradient with respect
to the block's input, is checked numerically.

## Development history

**Milestone 1: tokenizer and embeddings** (`feature/tokenizer-and-embeddings`)

Built the character level tokenizer with round trip encode and decode,
the learnable token embedding lookup table, and the sinusoidal positional
encoding from the original Transformer paper. Tests cover round trip
tokenization, deterministic vocabulary construction, correct embedding
output shapes, and the expected structure of the positional encoding
(bounded values, distinct across positions, known values at position
zero).

**Milestone 2: scaled dot-product attention** (`feature/attention`)

Implemented the core attention mechanism operating directly on given
queries, keys, and values (the per-head projections come in the next
milestone). Built a numerically stable softmax, the additive causal mask,
the forward pass, and the backward pass derived by hand through the
softmax Jacobian. Every input gradient, `dQ`, `dK`, and `dV`, is checked
against a numerical finite-difference gradient, both with and without the
causal mask, using a random downstream loss rather than a plain sum so
the check cannot pass by accidental cancellation. Also tested: softmax
numerical stability on large inputs, attention weights summing to one,
and masked positions receiving exactly zero attention weight. Added a
shared `gradient_check_utils.py` helper so later milestones (multi-head
attention, layer norm, feed-forward) reuse the same finite-difference
machinery instead of duplicating it.

**Milestone 3: multi-head attention** (`feature/multi-head-attention`)

Added a shared `Linear` layer (forward, backward, gradient-checked on its
input, weight, and bias) as a building block not in the original file
list, needed here for the four projections and again by the upcoming
feed-forward network. Built `MultiHeadAttention`: splits queries, keys,
and values into heads via reshape and transpose, runs the milestone 2
attention independently per head, merges the heads back, and applies the
output projection. Gradient-checked the full path: the input gradient and
all four projection weight gradients (`W_Q`, `W_K`, `W_V`, `W_O`) against
finite differences. Also tested that `d_model` not divisible by
`num_heads` raises an error, and that causal masking holds through the
full multi-head path by perturbing the last position's input and
confirming every earlier position's output is unaffected.

## Why from scratch

Frameworks hide the exact mechanics of backpropagation through attention,
layer normalization, and residual connections behind automatic
differentiation. Implementing and gradient checking every piece by hand is
the difference between having used a Transformer and understanding how one
actually computes and learns.

## License

MIT, see `LICENSE`.
