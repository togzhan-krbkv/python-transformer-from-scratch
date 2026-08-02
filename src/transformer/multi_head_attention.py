"""Multi-head attention: split into heads, attend per head, concatenate, project."""

import numpy as np

from transformer.attention import (
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
)
from transformer.linear import Linear


class MultiHeadAttention:
    """Multi-head scaled dot-product attention.

    Projects the input into num_heads sets of queries, keys, and values,
    runs scaled dot-product attention independently within each head,
    concatenates the per-head outputs along the feature dimension, and
    applies a final output projection back to d_model.
    """

    def __init__(self, d_model, num_heads, seed=None):
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        rng = np.random.default_rng(seed)
        proj_seeds = rng.integers(0, 1_000_000, size=4)
        self.w_q = Linear(d_model, d_model, seed=int(proj_seeds[0]))
        self.w_k = Linear(d_model, d_model, seed=int(proj_seeds[1]))
        self.w_v = Linear(d_model, d_model, seed=int(proj_seeds[2]))
        self.w_o = Linear(d_model, d_model, seed=int(proj_seeds[3]))

    def _split_heads(self, x):
        """(batch, seq_len, d_model) to (batch, num_heads, seq_len, d_head)."""
        batch, seq_len, _ = x.shape
        x = x.reshape(batch, seq_len, self.num_heads, self.d_head)
        return np.transpose(x, (0, 2, 1, 3))

    def _merge_heads(self, x):
        """(batch, num_heads, seq_len, d_head) back to (batch, seq_len, d_model)."""
        batch, num_heads, seq_len, d_head = x.shape
        x = np.transpose(x, (0, 2, 1, 3))
        return x.reshape(batch, seq_len, num_heads * d_head)

    def forward(self, x, mask=None):
        """Forward pass.

        Args:
            x: input, shape (batch, seq_len, d_model)
            mask: optional additive mask, broadcastable to
                (seq_len, seq_len) or (batch, num_heads, seq_len, seq_len)

        Returns:
            output: shape (batch, seq_len, d_model)
        """
        q = self._split_heads(self.w_q.forward(x))
        k = self._split_heads(self.w_k.forward(x))
        v = self._split_heads(self.w_v.forward(x))

        attn_output, attn_cache = scaled_dot_product_attention_forward(q, k, v, mask=mask)
        self._attn_cache = attn_cache

        merged = self._merge_heads(attn_output)
        return self.w_o.forward(merged)

    def backward(self, d_output):
        """Backward pass.

        Args:
            d_output: gradient of the loss with respect to the forward
                output, shape (batch, seq_len, d_model)

        Returns:
            dx: gradient with respect to the input, shape (batch, seq_len, d_model)

        Weight and bias gradients for w_q, w_k, w_v, w_o are set as a side
        effect on those Linear instances, for an optimizer to consume
        later. Since x feeds three separate projections (q, k, v), its
        gradient is the sum of the three paths, by the multivariate chain
        rule.
        """
        d_merged = self.w_o.backward(d_output)
        d_attn_output = self._split_heads(d_merged)

        dq, dk, dv = scaled_dot_product_attention_backward(d_attn_output, self._attn_cache)

        dx_q = self.w_q.backward(self._merge_heads(dq))
        dx_k = self.w_k.backward(self._merge_heads(dk))
        dx_v = self.w_v.backward(self._merge_heads(dv))

        return dx_q + dx_k + dx_v

    def parameters(self):
        """List of (param, grad) pairs across all four projections."""
        return (
            self.w_q.parameters()
            + self.w_k.parameters()
            + self.w_v.parameters()
            + self.w_o.parameters()
        )
