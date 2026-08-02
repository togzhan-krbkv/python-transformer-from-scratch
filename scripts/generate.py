"""Generates sample text from the model trained by scripts/train.py.

Run from the repository root, after scripts/train.py has produced
data/trained_weights.npz:
    python scripts/generate.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from transformer.generate import generate
from transformer.model import Model
from transformer.tokenizer import CharTokenizer

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "input.txt")
WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "trained_weights.npz")

# Must match the architecture scripts/train.py trained with; only the
# weight values are saved, not the architecture itself.
SEQ_LEN = 64
D_MODEL = 64
NUM_HEADS = 4
D_FF = 256
NUM_LAYERS = 2

PROMPT = "ROMEO:"
MAX_NEW_TOKENS = 300


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        text = f.read()
    tokenizer = CharTokenizer(text)

    model = Model(
        vocab_size=tokenizer.vocab_size,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        num_layers=NUM_LAYERS,
        max_seq_len=SEQ_LEN,
        seed=0,
    )
    model.load_weights(WEIGHTS_PATH)

    start_ids = np.array([tokenizer.encode(PROMPT)])

    strategies = [
        ("greedy", {}),
        ("temperature", {"temperature": 0.8, "seed": 0}),
        ("top_k", {"top_k": 10, "temperature": 0.8, "seed": 0}),
    ]

    for strategy, kwargs in strategies:
        result = generate(model, start_ids, max_new_tokens=MAX_NEW_TOKENS, strategy=strategy, **kwargs)
        generated_text = tokenizer.decode(result[0])
        print(f"strategy: {strategy}")
        print(generated_text)
        print()


if __name__ == "__main__":
    main()
