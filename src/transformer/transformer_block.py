"""One decoder transformer block: multi-head attention, residual connection,
layer norm, feed-forward, residual connection, layer norm.
"""

import numpy as np

from transformer.feed_forward import FeedForward
from transformer.layer_norm import LayerNorm
from transformer.multi_head_attention import MultiHeadAttention


class TransformerBlock:
    """One decoder block, following the original Transformer paper's post-norm layout.

    out1 = LayerNorm(x + MultiHeadAttention(x))
    out2 = LayerNorm(out1 + FeedForward(out1))

    Each residual connection adds a sublayer's output back to its input
    before normalizing, which is what lets gradients skip past the
    sublayer entirely during backpropagation instead of only flowing
    through it.
    """

    def __init__(self, d_model, num_heads, d_ff, seed=None):
        rng = np.random.default_rng(seed)
        seeds = rng.integers(0, 1_000_000, size=2)
        self.attention = MultiHeadAttention(d_model, num_heads, seed=int(seeds[0]))
        self.norm1 = LayerNorm(d_model)
        self.feed_forward = FeedForward(d_model, d_ff, seed=int(seeds[1]))
        self.norm2 = LayerNorm(d_model)

    def forward(self, x, mask=None):
        """Forward pass.

        Args:
            x: input, shape (batch, seq_len, d_model)
            mask: optional additive mask passed through to the attention
                sublayer, e.g. a causal mask for autoregressive decoding

        Returns:
            Array of shape (batch, seq_len, d_model)
        """
        attn_out = self.attention.forward(x, mask=mask)
        out1 = self.norm1.forward(x + attn_out)

        ff_out = self.feed_forward.forward(out1)
        out2 = self.norm2.forward(out1 + ff_out)

        return out2

    def backward(self, d_output):
        """Backward pass through both sublayers and both residual connections.

        A residual connection y = a + b sends the incoming gradient
        unchanged to both branches (d_a = d_output, d_b = d_output),
        since each has a local derivative of 1. Each branch's gradient is
        then propagated further back through that branch's sublayer, and
        the two results are summed where the branches rejoin.

        Args:
            d_output: gradient of the loss w.r.t. the block output, shape
                (batch, seq_len, d_model)

        Returns:
            dx: gradient w.r.t. the block's input, same shape as x
        """
        d_residual2 = self.norm2.backward(d_output)
        d_ff_out = d_residual2
        d_out1_from_ff = self.feed_forward.backward(d_ff_out)
        d_out1 = d_residual2 + d_out1_from_ff

        d_residual1 = self.norm1.backward(d_out1)
        d_attn_out = d_residual1
        d_x_from_attn = self.attention.backward(d_attn_out)
        dx = d_residual1 + d_x_from_attn

        return dx

    def parameters(self):
        """List of (param, grad) pairs across both sublayers and both norms."""
        return (
            self.attention.parameters()
            + self.norm1.parameters()
            + self.feed_forward.parameters()
            + self.norm2.parameters()
        )
