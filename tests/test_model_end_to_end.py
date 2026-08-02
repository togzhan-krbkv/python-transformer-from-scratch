"""End-to-end proof that the full pipeline (forward, backward, loss,
optimizer) actually learns something, before trusting it on real data.
This is the Transformer equivalent of the XOR test used for the MLP in
the companion Java project: a small, perfectly learnable synthetic task
that a correctly wired implementation should be able to overfit.
"""

import numpy as np

from transformer.model import Model
from transformer.trainer import Trainer


def _build_repeating_cycle_dataset(vocab_size, seq_len, num_repeats):
    """Next-token windows over a repeating 0..vocab_size-1 cycle.

    Predicting the next token is a deterministic function of position in
    the cycle, so this is learnable from a short window of context, the
    same role the XOR task plays for a from-scratch MLP.
    """
    pattern = np.tile(np.arange(vocab_size), num_repeats)
    inputs, targets = [], []
    for i in range(len(pattern) - seq_len - 1):
        inputs.append(pattern[i:i + seq_len])
        targets.append(pattern[i + 1:i + seq_len + 1])
    return np.array(inputs), np.array(targets)


def test_model_overfits_a_repeating_cycle():
    vocab_size = 4
    seq_len = 6
    inputs, targets = _build_repeating_cycle_dataset(vocab_size, seq_len, num_repeats=10)

    model = Model(
        vocab_size=vocab_size,
        d_model=16,
        num_heads=2,
        d_ff=32,
        num_layers=2,
        max_seq_len=seq_len,
        seed=0,
    )
    trainer = Trainer(model, lr=5e-3, seed=0)

    losses = trainer.train(inputs, targets, epochs=300)

    assert losses[-1] < 0.05
    assert losses[-1] < losses[0] * 0.05


def test_trained_model_predicts_the_next_token_correctly():
    vocab_size = 4
    seq_len = 6
    inputs, targets = _build_repeating_cycle_dataset(vocab_size, seq_len, num_repeats=10)

    model = Model(
        vocab_size=vocab_size,
        d_model=16,
        num_heads=2,
        d_ff=32,
        num_layers=2,
        max_seq_len=seq_len,
        seed=1,
    )
    trainer = Trainer(model, lr=5e-3, seed=1)
    trainer.train(inputs, targets, epochs=300)

    logits = model.forward(inputs)
    predictions = np.argmax(logits, axis=-1)
    accuracy = np.mean(predictions == targets)
    assert accuracy > 0.95
