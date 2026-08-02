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

The end result is a small but real language model, trained on an actual
text corpus (a Shakespeare excerpt), that generates text, with every
component individually tested and every backward pass numerically
gradient-checked.

## Project status

Complete. All 8 milestones finished: tokenizer and embeddings, attention,
multi-head attention, layer norm and feed-forward, the full transformer
block, a stacked trainable model, text generation, and training on a
real corpus with real results below.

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
│       ├── layer_norm.py         Layer normalization (forward, backward)
│       ├── feed_forward.py       Position-wise feed-forward network (forward, backward)
│       ├── transformer_block.py  Full decoder block: attention, residuals, layer norm, FFN
│       ├── model.py              Stacked blocks, output projection to vocab logits
│       ├── optimizer.py          Adam
│       ├── trainer.py            Softmax cross-entropy loss and the mini-batch training loop
│       └── generate.py           Greedy decoding, temperature sampling, top-k sampling
├── tests/
│   ├── test_tokenizer.py
│   ├── test_embeddings.py
│   ├── test_attention.py
│   ├── test_linear.py
│   ├── test_multi_head_attention.py
│   ├── test_layer_norm.py
│   ├── test_feed_forward.py
│   ├── test_transformer_block.py
│   ├── test_optimizer.py
│   ├── test_model.py
│   ├── test_gradient_checking.py     Full model plus loss pipeline, gradient-checked end to end
│   ├── test_model_end_to_end.py      Small synthetic task the model must learn to solve
│   ├── test_generate.py
│   ├── gradient_check_utils.py   Shared finite-difference gradient check helper
│   └── (more test files added per milestone)
├── data/
│   ├── input.txt                 Tiny Shakespeare corpus (public domain), 1.1M characters
│   └── trained_weights.npz       Weights saved by scripts/train.py
├── scripts/
│   ├── train.py                  Trains on data/input.txt, saves weights and a loss curve
│   └── generate.py               Loads the trained weights, samples with all three strategies
└── training_logs/
    ├── milestone-6-synthetic-overfit.txt
    ├── milestone-8-real-training.txt
    └── loss_curve.png
```

## How to run the tests

From the repository root:

```
pip install -r requirements.txt
pytest tests/ -v
```

`pytest.ini` points pytest at `src/` so the tests can import the
`transformer` package directly without an install step.

## How to train and generate text

From the repository root, with dependencies installed:

```
python scripts/train.py
python scripts/generate.py
```

`train.py` trains on `data/input.txt`, prints per-epoch loss, and saves
the trained weights to `data/trained_weights.npz` and a loss curve to
`training_logs/loss_curve.png`. `generate.py` loads those weights and
prints a sample from each of the three generation strategies. To keep a
permanent record of a run, redirect `train.py`'s output to a file under
`training_logs/`, the same convention used for the milestone 6
verification run:

```
python scripts/train.py > training_logs/my-run.txt
```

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

**Layer normalization.** For each position independently, over the
`d_model` features:

```
x_hat = (x - mean(x)) / sqrt(var(x) + eps)
y = gamma * x_hat + beta
```

`mean` and `var` are computed per position, over the feature dimension
only, not across the batch or across other sequence positions, which is
what distinguishes it from batch normalization. `gamma` and `beta` are
learned per feature and let the network undo the normalization if that
turns out to help. The backward pass has to account for `mean` and `var`
themselves depending on every element of `x`, which is why `dx` is not
simply `d_output * gamma / std`; the closed form used here (derived from
the same chain rule as batch norm's backward, with the reduction axis
moved from the batch to the feature dimension) is:

```
dx = (1/n) * std_inv * (n * dxhat - sum(dxhat) - x_hat * sum(dxhat * x_hat))
```

where `dxhat = d_output * gamma` and the sums are per position, over the
feature axis.

**Position-wise feed-forward network.**

```
FFN(x) = ReLU(x W1 + b1) W2 + b2
```

Two linear layers with a ReLU in between, applied identically and
independently at every sequence position (no mixing across positions;
that is attention's job). The inner dimension `d_ff` is conventionally
larger than `d_model` (4x in the original paper), giving the network more
capacity to transform each position's representation before projecting
back down. ReLU's backward pass is a boolean mask: the gradient passes
through unchanged where the pre-activation was positive, and is zeroed
where it was not.

**Transformer block.** One decoder block wires the pieces above together
with two residual connections, following the original paper's post-norm
layout:

```
out1 = LayerNorm(x + MultiHeadAttention(x))
out2 = LayerNorm(out1 + FeedForward(out1))
```

Each residual connection (the `x +` and `out1 +` terms) gives the
gradient a direct path back to the block's input that skips the sublayer
entirely. During backpropagation, a sum `y = a + b` sends the incoming
gradient unchanged to both `a` and `b`, since each has a local derivative
of 1; this is what keeps gradients from shrinking to nothing as more
blocks are stacked, the same problem residual connections solve in deep
CNNs. Backward through the block therefore has to sum two paths at each
residual: the path straight through the identity, and the path back
through the sublayer.

**Stacked model.** `num_layers` transformer blocks are chained in
sequence on top of token embeddings plus positional encoding, and a
final `Linear` projects back from `d_model` to `vocab_size`, producing
logits at every position:

```
x = TokenEmbedding(ids) + PositionalEncoding[:seq_len]
for block in blocks: x = block(x, causal_mask)
logits = OutputProjection(x)
```

Every parameter-holding component, the token embedding table, every
projection inside every block, both layer norms per block, and the
output projection, exposes a `parameters()` method returning
`(param, grad)` pairs; `Model.parameters()` walks the whole structure
and flattens them into one list for the optimizer, so adding or removing
a block does not require touching the optimizer at all.

**Softmax cross-entropy loss.** The training loss combines softmax and
cross-entropy into one step rather than composing them as two separate
backward passes:

```
loss = -mean(log(softmax(logits)[correct class]))
d_logits = (softmax(logits) - one_hot(targets)) / n
```

This combined gradient is a standard simplification: differentiating
cross-entropy loss with respect to the softmax probabilities and then
the softmax Jacobian with respect to the logits, multiplying the two
Jacobians together, collapses to `probs - one_hot(targets)`. Deriving
and coding that cancellation by hand, rather than trusting it, is
exactly the kind of step gradient checking exists to catch a mistake in.

**Adam optimizer.** Adam keeps running estimates of each parameter
gradient's first moment (`m`, an exponential moving average of the
gradient itself) and second moment (`v`, an exponential moving average
of the squared gradient), bias-corrects both to counteract their
zero initialization, and scales the learning rate per parameter by the
inverse square root of `v`:

```
m = beta1 * m + (1 - beta1) * grad
v = beta2 * v + (1 - beta2) * grad^2
m_hat = m / (1 - beta1^t)
v_hat = v / (1 - beta2^t)
param -= lr * m_hat / (sqrt(v_hat) + eps)
```

Parameters with consistently large gradients get their effective step
size shrunk, and parameters with small or noisy gradients get it grown,
which is why Adam tends to train faster than plain gradient descent with
a fixed learning rate.

**Text generation.** Generating text is autoregressive: feed the model
the sequence so far, look only at the logits for the last position, turn
those into a next token, append it, and repeat. Three ways to turn
logits into a token are implemented:

```
greedy:      argmax(logits)
temperature: sample from softmax(logits / T)
top-k:       zero out every logit except the k largest, then sample
             from softmax of what remains
```

Greedy decoding is deterministic and always picks the single most likely
token, which tends to produce repetitive text. Temperature controls how
sharply the distribution concentrates on the most likely tokens: `T < 1`
sharpens it toward greedy, `T > 1` flattens it toward uniform random
sampling. Top-k sits between the two: it keeps some randomness while
refusing to ever sample a token outside the k most plausible ones,
which avoids the low-probability, often incoherent tokens that plain
temperature sampling can still occasionally pick. Since the model has no
positional encoding beyond `max_seq_len`, generation only ever feeds
back the most recent `max_seq_len` tokens as context, sliding the window
forward as the sequence grows longer than that.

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

**Milestone 4: layer normalization and feed-forward network** (`feature/layer-norm-and-feedforward`)

Built `LayerNorm` (forward, backward, gradient-checked on the input,
`gamma`, and `beta`) and `FeedForward` (two `Linear` layers with a ReLU
in between, gradient-checked on the input and on both layers' weights).
Verified functionally, not just via gradient checking, that layer norm's
intermediate `x_hat` actually has zero mean and unit variance per row
before the learned scale and shift are applied, and that the
feed-forward network processes each sequence position independently (
perturbing one position's input leaves every other position's output
unchanged). Both modules are now available for the next milestone, which
wires multi-head attention, layer norm, and the feed-forward network
together into a full transformer block with residual connections.

**Milestone 5: the full transformer block** (`feature/transformer-block`)

Assembled `TransformerBlock`, wiring multi-head attention, two residual
connections, both layer norms, and the feed-forward network from the
last two milestones into one decoder block, following the post-norm
layout from the original paper. The interesting part of this milestone
is not new math, it is the wiring: gradient-checking the block as a
whole, not just its parts in isolation, to catch mistakes in how the
pieces connect, since each sublayer already passed its own gradient
check in an earlier milestone. Checked `dx` with and without a causal
mask, and reached through the full wiring to gradient-check parameters
several layers deep on both residual branches: the attention output
projection, both feed-forward weight matrices, and both layer norms'
`gamma`. Also kept the causal-masking functional test from milestone 3
at the block level, confirming masking still holds after composition.

**Milestone 6: stacked model and training** (`feature/stacked-model-and-training`)

Stacked `num_layers` transformer blocks behind token embeddings and
positional encoding into `Model`, added the output projection to
vocabulary logits, and gave every parameter-holding component a
`parameters()` method so `Model.parameters()` can flatten the whole
structure into one list without the optimizer needing to know the
architecture. Added the combined softmax cross-entropy loss (forward and
the simplified `probs - one_hot(targets)` backward), `Adam`, and
`Trainer`, a mini-batch training loop with reshuffling between epochs.
Also went back and gave `TokenEmbedding` a backward pass, a scatter-add
rather than a plain assignment so that a token id repeated within a
batch accumulates its gradient instead of losing all but the last
occurrence; this was not needed for milestone 1, since nothing had
consumed the embedding gradient yet.

Gradient-checked the wiring one level deeper than any previous
milestone: not a single block, but `Model.forward` composed with the
loss and `Model.backward`, reaching into the token embedding table, a
projection inside the first block's attention, a feed-forward weight, a
layer norm's `gamma`, and the output projection, all through the same
end-to-end path a real training step takes.

Verified real end-to-end behavior, not just unit tests: trained the
stacked model on a small synthetic task (predicting the next token in a
repeating four-symbol cycle, this milestone's equivalent of the Java
project's XOR test) for 300 epochs. Loss fell from 1.75 to 0.0006, and
the trained model's next-token predictions matched the target sequence
with 100% accuracy. Real run output saved to
`training_logs/milestone-6-synthetic-overfit.txt`.

**Milestone 7: text generation** (`feature/text-generation`)

Built `greedy_decode`, `temperature_sample`, and `top_k_sample`, each
operating on a batch of logits for one position, and `generate`, the
autoregressive loop that repeatedly calls the model, samples a next
token with whichever strategy was chosen, and appends it, sliding the
context window to the most recent `max_seq_len` tokens once the
generated sequence grows past it. Tested each sampling strategy in
isolation (greedy is deterministic and matches a plain argmax; low
temperature concentrates samples on the top logit; top-k never samples
outside the k highest logits, checked over many draws) as well as the
full generation loop (correct output shape, determinism under greedy
decoding, no error when the sequence outgrows `max_seq_len`, and both
error cases: an unknown strategy and `top_k` without a `k`). The
strongest test reuses milestone 6's trained model on the repeating
four-symbol cycle and checks that greedy generation actually continues
the learned pattern correctly, not just that it produces
correctly-shaped output.

**Milestone 8: training on real data** (`feature/train-on-real-data`)

Chose the tiny Shakespeare corpus (`data/input.txt`, 1.1M characters,
public domain, the same dataset used by Karpathy's char-rnn and nanoGPT
for exactly this kind of from-scratch demonstration) as the real text
corpus. Wrote `scripts/train.py` and `scripts/generate.py` as the first
code in the project meant to be run directly rather than imported: the
former builds a character-level dataset from a slice of the corpus,
trains the stacked model, saves the trained weights, and plots a loss
curve; the latter loads those weights and samples from all three
generation strategies. Added `Model.save_weights` and `Model.load_weights`
(a single `.npz` file, in the same parameter order `parameters()` already
established) so the two scripts do not have to share a Python process.

Trained on the first 150,000 characters (a CPU, pure NumPy
implementation makes the full 1.1M characters impractically slow for
this milestone's purpose) for 25 epochs. Real results, real generated
text, and the loss curve are in the Results section below.

## Results

**Corpus.** `data/input.txt`, the tiny Shakespeare dataset: 1.1M
characters, 65 unique characters after building the tokenizer's
vocabulary from the full file. Training used the first 150,000
characters, split into 2,343 non-overlapping windows of 64 characters
each.

**Model.** 2 transformer blocks, `d_model=64`, 4 attention heads,
`d_ff=256`, trained for 25 epochs with Adam at a learning rate of
`3e-3`, batch size 32.

**Loss.** Fell from 3.3450 (epoch 0) to 1.4606 (epoch 24), well below
the 4.1744 a uniform random guess over 65 characters would score.

![Training loss curve](training_logs/loss_curve.png)

**Generated text.** All three strategies below start from the prompt
`ROMEO:` and generate 300 characters, using the weights saved by the
run above (`training_logs/milestone-8-real-training.txt`).

Greedy decoding, as expected for a model this size, falls into a
repetitive loop:

```
ROMEO:
I have shall here had the people, and the people,
The his be the be the be the be the be the be the noble the people,
The would the people, and the people, and the people,
The would the people, the noble the people,
```

Temperature sampling (`T=0.8`) breaks the loop and produces varied,
Shakespeare-shaped text, including character names in the play's own
format:

```
ROMEO:
I anot out the upon enought.

First Servingman:
What is thand the we our me;' light too tow trued.

First Serven:
To the will have theep, here is thid be such noture to hunds.

VOLUMNIA:
The news triben, such hield this, adve erep.

CORIOLANUS:
Our haxt nobling him, i's blown you, judas against
```

Top-k sampling (`k=10`, `T=0.8`) is similar, staying closer to
plausible short words while still avoiding greedy's repetition:

```
ROMEO:
I anot stranching o' the would both your of whence the nobe
Before.

MENENIUS:
Therefore, yet; by you the wash
The was nough the pirplings! much as tan this
new suggert own with to bear, one thus true shield the
their to being the polictives.
```

None of this is grammatical English. It does not need to be, to make
the point: the model has clearly learned the surface structure of the
training text (character names in capitals followed by a colon and a
line break, the play's actual character names such as `VOLUMNIA`,
`CORIOLANUS`, and `MENENIUS`, roughly English word lengths, plausible
letter adjacency, blank lines between speeches) from 150,000 characters
and 25 epochs on a pure NumPy, CPU-only implementation. A larger model,
more of the corpus, and more epochs would close the gap toward
coherent English; that tradeoff is a compute budget question, not a
correctness question, and every component involved has already been
gradient-checked against finite differences.

## Why from scratch

Frameworks hide the exact mechanics of backpropagation through attention,
layer normalization, and residual connections behind automatic
differentiation. Implementing and gradient checking every piece by hand is
the difference between having used a Transformer and understanding how one
actually computes and learns. The generated text above is not
impressive on its own; what it demonstrates is that a hand-written
softmax Jacobian, a hand-derived layer norm backward, and a from-scratch
Adam implementation, none of them borrowed from a framework, compose
into a system that trains and actually learns from real data, the same
end-to-end standard `java-deep-learning-from-scratch` set for a simpler
architecture.

## License

MIT, see `LICENSE`.
