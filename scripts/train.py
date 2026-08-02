"""Trains the transformer model on a real text corpus and saves the
trained weights.

Run from the repository root:
    python scripts/train.py

To keep a permanent record of a real run, redirect stdout to a file
under training_logs/, the same convention used for every earlier
milestone's verification runs:
    python scripts/train.py > training_logs/milestone-8-real-training.txt
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from transformer.model import Model
from transformer.tokenizer import CharTokenizer
from transformer.trainer import Trainer

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "input.txt")
WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "trained_weights.npz")
LOSS_CURVE_PATH = os.path.join(os.path.dirname(__file__), "..", "training_logs", "loss_curve.png")

# The full corpus is about 1.1 million characters; training on all of it
# with a pure NumPy, CPU-only implementation would take far longer than
# this milestone needs to make its point. This slice keeps a real run
# short while still being large enough to show clear, non-trivial
# learning.
TRAIN_CHARS = 150_000
SEQ_LEN = 64
D_MODEL = 64
NUM_HEADS = 4
D_FF = 256
NUM_LAYERS = 2
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 3e-3
SEED = 42


def build_dataset(ids, seq_len):
    """Non-overlapping (input, target) windows over a token id sequence.

    Each window's target is the same window shifted one position to the
    right, the standard next-token setup for a decoder-only model.
    """
    inputs, targets = [], []
    for start in range(0, len(ids) - seq_len - 1, seq_len):
        inputs.append(ids[start:start + seq_len])
        targets.append(ids[start + 1:start + seq_len + 1])
    return np.array(inputs), np.array(targets)


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    print(f"corpus length: {len(text)} characters, vocab size: {tokenizer.vocab_size}")

    train_text = text[:TRAIN_CHARS]
    ids = np.array(tokenizer.encode(train_text))
    inputs, targets = build_dataset(ids, SEQ_LEN)
    print(f"training on {len(train_text)} characters, {inputs.shape[0]} examples of length {SEQ_LEN}")

    model = Model(
        vocab_size=tokenizer.vocab_size,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        num_layers=NUM_LAYERS,
        max_seq_len=SEQ_LEN,
        seed=SEED,
    )
    trainer = Trainer(model, lr=LEARNING_RATE, seed=SEED)

    print(f"model: d_model={D_MODEL}, num_heads={NUM_HEADS}, d_ff={D_FF}, num_layers={NUM_LAYERS}")
    print(f"training: batch_size={BATCH_SIZE}, epochs={EPOCHS}, learning_rate={LEARNING_RATE}")
    print(f"random guess baseline loss: {np.log(tokenizer.vocab_size):.4f}")
    print()

    trainer.train(inputs, targets, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=True)

    model.save_weights(WEIGHTS_PATH)
    print()
    print(f"saved trained weights to {WEIGHTS_PATH}")

    steps_per_epoch = len(trainer.loss_history) // EPOCHS
    epoch_losses = np.array(trainer.loss_history[:steps_per_epoch * EPOCHS]).reshape(EPOCHS, steps_per_epoch).mean(axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(range(EPOCHS), epoch_losses)
    plt.xlabel("epoch")
    plt.ylabel("mean cross-entropy loss")
    plt.title("Training loss, tiny Shakespeare character-level model")
    plt.tight_layout()
    plt.savefig(LOSS_CURVE_PATH)
    print(f"saved loss curve to {LOSS_CURVE_PATH}")


if __name__ == "__main__":
    main()
