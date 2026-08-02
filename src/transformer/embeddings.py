"""Token embeddings and the fixed sinusoidal positional encoding."""

import numpy as np


class TokenEmbedding:
    """Learnable lookup table mapping token ids to dense vectors."""

    def __init__(self, vocab_size, d_model, seed=None):
        rng = np.random.default_rng(seed)
        # Small std keeps early dot products, and therefore early softmax
        # inputs downstream, from saturating before training starts.
        self.weight = rng.normal(0.0, 0.02, size=(vocab_size, d_model))

    def forward(self, ids):
        """Look up embeddings for a batch of token id sequences.

        Args:
            ids: integer array of shape (batch, seq_len).

        Returns:
            Array of shape (batch, seq_len, d_model).
        """
        return self.weight[ids]


def sinusoidal_positional_encoding(seq_len, d_model):
    """Build the fixed sinusoidal positional encoding from Vaswani et al. (2017).

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    Returns an array of shape (seq_len, d_model). This encoding has no
    learnable parameters, so it needs no backward pass; it is added
    elementwise to the token embeddings before the first transformer block.
    """
    position = np.arange(seq_len)[:, None]
    dim = np.arange(d_model)[None, :]
    angle_rates = 1.0 / np.power(10000, (2 * (dim // 2)) / np.float64(d_model))
    angles = position * angle_rates

    encoding = np.zeros((seq_len, d_model))
    encoding[:, 0::2] = np.sin(angles[:, 0::2])
    encoding[:, 1::2] = np.cos(angles[:, 1::2])
    return encoding
