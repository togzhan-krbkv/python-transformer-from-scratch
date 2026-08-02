"""Stacked decoder-only transformer: token embeddings plus positional
encoding, a stack of transformer blocks, and an output projection to
vocabulary logits.
"""

import numpy as np

from transformer.attention import causal_mask
from transformer.embeddings import TokenEmbedding, sinusoidal_positional_encoding
from transformer.linear import Linear
from transformer.transformer_block import TransformerBlock


class Model:
    """Decoder-only transformer language model.

    forward(ids) returns logits over the vocabulary at every position;
    it does not apply softmax itself, since the training loss combines
    softmax and cross-entropy for a simpler, more numerically stable
    backward pass (see trainer.py).
    """

    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_seq_len, seed=None):
        rng = np.random.default_rng(seed)
        seeds = rng.integers(0, 1_000_000, size=num_layers + 2)

        self.token_embedding = TokenEmbedding(vocab_size, d_model, seed=int(seeds[0]))
        self.positional_encoding = sinusoidal_positional_encoding(max_seq_len, d_model)
        self.blocks = [
            TransformerBlock(d_model, num_heads, d_ff, seed=int(seeds[i + 1]))
            for i in range(num_layers)
        ]
        self.output_proj = Linear(d_model, vocab_size, seed=int(seeds[-1]))

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

    def forward(self, ids):
        """Forward pass.

        Args:
            ids: integer array of shape (batch, seq_len), with
                seq_len <= max_seq_len

        Returns:
            logits: array of shape (batch, seq_len, vocab_size)
        """
        _, seq_len = ids.shape
        x = self.token_embedding.forward(ids) + self.positional_encoding[:seq_len]
        mask = causal_mask(seq_len)

        for block in self.blocks:
            x = block.forward(x, mask=mask)

        return self.output_proj.forward(x)

    def backward(self, d_logits):
        """Backward pass through the output projection, every block in
        reverse, and finally the token embedding table.

        Args:
            d_logits: gradient of the loss w.r.t. the logits, shape
                (batch, seq_len, vocab_size)
        """
        d_x = self.output_proj.backward(d_logits)
        for block in reversed(self.blocks):
            d_x = block.backward(d_x)
        # The positional encoding has no parameters, so its share of d_x
        # is not split out separately; it simply is not collected by
        # parameters() below. Only the embedding table needs the
        # remaining gradient.
        self.token_embedding.backward(d_x)

    def parameters(self):
        """List of (param, grad) pairs across every learnable component."""
        params = list(self.token_embedding.parameters())
        for block in self.blocks:
            params += block.parameters()
        params += self.output_proj.parameters()
        return params

    def save_weights(self, path):
        """Save every parameter to a single .npz file, in parameters() order.

        Only the weight values are saved, not the architecture (d_model,
        num_heads, and so on); loading requires constructing a Model with
        the same architecture first.
        """
        arrays = {f"param_{i}": param for i, (param, _) in enumerate(self.parameters())}
        np.savez(path, **arrays)

    def load_weights(self, path):
        """Load parameters saved by save_weights, in the same order.

        Each parameter array is updated in place, the same convention
        the optimizer uses, so every module that already holds a
        reference to its weight keeps seeing the same object.
        """
        data = np.load(path)
        for i, (param, _) in enumerate(self.parameters()):
            param[:] = data[f"param_{i}"]
