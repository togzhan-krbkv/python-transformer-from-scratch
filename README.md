# Transformer from Scratch (Python, NumPy only)

Decoder-only Transformer (GPT-style architecture), built entirely from
scratch in NumPy. Every forward pass, backward pass, and gradient is
hand-derived and verified against finite differences. No PyTorch,
TensorFlow, JAX, or autodiff.

Companion project to `java-deep-learning-from-scratch` (MLP + CNN in
Java, same gradient-checking approach, simpler architecture).

**Status:** complete, all 8 planned milestones (one feature branch
each, PR per milestone).

## What's implemented

- Character-level tokenizer
- Token embeddings and sinusoidal positional encoding
- Scaled dot-product attention with causal masking
- Multi-head attention
- Layer normalization
- Position-wise feed-forward network
- Full decoder block (residual connections, post-norm)
- Stacked model, Adam optimizer, cross-entropy training loop
- Text generation: greedy, temperature, and top-k sampling
- Trained end to end on a real corpus

89 tests, every backward pass gradient-checked to a relative error
under 1e-4 (`tests/`).

## Notable details

- **Softmax backward derived and coded by hand:** the Jacobian-vector
  product `w * (dw - sum(dw * w))`, not a library call. Full derivation
  in [`docs/mathematical-notes.md`](docs/mathematical-notes.md).
- **Embedding backward is a scatter-add, not an assignment.** A
  repeated token id within a batch needs its gradient summed across
  every occurrence (`np.add.at`); a naive implementation silently
  drops all but the last occurrence.
- **Gradient checking goes past individual modules.** Every component
  passes its own check, then the full transformer block, then the full
  model composed with the training loss, get checked again end to end,
  reaching into parameters several layers deep. That is what actually
  catches wiring mistakes between components, not just bugs within one.
- **Adam collects `(param, grad)` pairs fresh every step**, not once at
  construction. Every module's backward pass reassigns its gradient
  array to a new object each call; caching the old reference at
  optimizer-construction time would silently train on stale (or
  `None`) gradients.
- **Every parameter-holding module exposes `parameters()`.**
  `Model.parameters()` just walks the object graph, so stacking more
  blocks or changing head count never touches the optimizer.
- **Causal masking is checked functionally, not just by value.**
  Perturb a future token, assert every earlier position's output is
  unchanged. Catches masking bugs a "the mask array looks right" test
  would miss.
- **An XOR-equivalent sanity check before real data.** The model has to
  overfit a tiny repeating-cycle sequence task (loss to about 0, 100%
  next-token accuracy) before being trusted on real text.

## Results

Trained on the [tiny Shakespeare corpus](data/input.txt) (1.1M
characters, public domain: the same dataset Karpathy's char-rnn and
nanoGPT use for this kind of demo).

| | |
|---|---|
| Model | 2 blocks, d_model=64, 4 heads, d_ff=256 |
| Training | 150K characters, 2343 windows of 64, batch 32, Adam lr=3e-3, 25 epochs |
| Loss | 3.3450 to 1.4606 (random-guess baseline: 4.1744) |

![Training loss curve](training_logs/loss_curve.png)

Prompt `ROMEO:`, 300 characters generated. Greedy loops, as expected at
this model size:

```
ROMEO:
I have shall here had the people, and the people,
The his be the be the be the be the be the be the noble the people,
The would the people, and the people, and the people,
The would the people, the noble the people,
```

Temperature (T=0.8) and top-k (k=10, T=0.8) break the loop and pick up
the play's actual structure: character names in caps followed by a
colon, including real characters from the source text (`VOLUMNIA`,
`CORIOLANUS`, `MENENIUS`):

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

Not grammatical English yet, that needs a bigger model, more data, and
more epochs (a compute-budget question, not a correctness one). What it
does show: 150K characters and 25 epochs on pure NumPy is enough to
learn the training text's surface structure. Full script output:
[`training_logs/milestone-8-real-training.txt`](training_logs/milestone-8-real-training.txt).

## Math

Short version; full derivations of softmax backward, layer norm
backward, and attention backward are in
[`docs/mathematical-notes.md`](docs/mathematical-notes.md).

```
Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + mask) V

LayerNorm(x) = gamma * (x - mean(x)) / sqrt(var(x) + eps) + beta

FFN(x) = ReLU(x W1 + b1) W2 + b2

PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

loss     = -mean(log(softmax(logits)[target]))
d_logits = (softmax(logits) - one_hot(target)) / n

Adam: m = beta1*m + (1-beta1)*g,  v = beta2*v + (1-beta2)*g^2
      param -= lr * m_hat / (sqrt(v_hat) + eps)
```

## Project structure

```
python-transformer-from-scratch/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── pytest.ini
├── docs/
│   └── mathematical-notes.md     Full derivations: softmax, layer norm, attention backward
├── src/
│   └── transformer/
│       ├── __init__.py
│       ├── tokenizer.py          Character-level tokenizer
│       ├── embeddings.py         Token embeddings, sinusoidal positional encoding
│       ├── attention.py          Scaled dot-product attention, causal mask
│       ├── linear.py             Shared dense layer
│       ├── multi_head_attention.py
│       ├── layer_norm.py
│       ├── feed_forward.py
│       ├── transformer_block.py  Full decoder block
│       ├── model.py              Stacked blocks, output projection, save/load weights
│       ├── optimizer.py          Adam
│       ├── trainer.py            Cross-entropy loss, mini-batch training loop
│       └── generate.py           Greedy, temperature, top-k sampling
├── tests/                        89 tests, one file per module plus:
│   ├── test_gradient_checking.py     full model + loss, gradient-checked end to end
│   ├── test_model_end_to_end.py      synthetic overfit task
│   └── gradient_check_utils.py       shared finite-difference helper
├── data/
│   ├── input.txt                 Tiny Shakespeare corpus (public domain)
│   └── trained_weights.npz       Weights saved by scripts/train.py
├── scripts/
│   ├── train.py                  Trains on data/input.txt, saves weights and a loss curve
│   └── generate.py               Loads the trained weights, samples with all three strategies
└── training_logs/
    ├── milestone-6-synthetic-overfit.txt
    ├── milestone-8-real-training.txt
    └── loss_curve.png
```

## How to run

```
pip install -r requirements.txt
pytest tests/ -v
```

`pytest.ini` points pytest at `src/` so tests import `transformer`
directly, no install step needed.

Train and generate:

```
python scripts/train.py
python scripts/generate.py
```

`train.py` saves weights to `data/trained_weights.npz` and a loss curve
to `training_logs/loss_curve.png`. To keep a run's log, redirect
stdout: `python scripts/train.py > training_logs/my-run.txt`.

## License

MIT, see `LICENSE`.
