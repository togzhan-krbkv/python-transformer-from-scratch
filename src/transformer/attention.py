"""Scaled dot-product attention: forward pass, backward pass, and causal mask."""

import numpy as np


def softmax(x, axis=-1):
    """Numerically stable softmax along the given axis.

    Subtracting the row max before exponentiating keeps the largest
    exponent at 0, which avoids overflow for large input values.
    """
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def causal_mask(seq_len):
    """Build an additive causal mask of shape (seq_len, seq_len).

    Position i may attend to positions 0..i and no further. Disallowed
    positions get negative infinity, so they vanish after softmax;
    allowed positions get 0, which leaves the corresponding score
    unchanged.
    """
    future_positions = np.triu(np.ones((seq_len, seq_len)), k=1)
    return np.where(future_positions == 1, -np.inf, 0.0)


def scaled_dot_product_attention_forward(q, k, v, mask=None):
    """Forward pass of scaled dot-product attention.

    Args:
        q: queries, shape (..., seq_len_q, d_k)
        k: keys, shape (..., seq_len_k, d_k)
        v: values, shape (..., seq_len_k, d_v)
        mask: optional additive mask, broadcastable to
            (..., seq_len_q, seq_len_k)

    Returns:
        output: shape (..., seq_len_q, d_v)
        cache: (q, k, v, weights), needed by the backward pass
    """
    d_k = q.shape[-1]
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(d_k)
    if mask is not None:
        scores = scores + mask
    weights = softmax(scores, axis=-1)
    output = np.matmul(weights, v)
    cache = (q, k, v, weights)
    return output, cache


def scaled_dot_product_attention_backward(d_output, cache):
    """Backward pass of scaled dot-product attention.

    Derivation: with scores = (Q K^T) / sqrt(d_k) and weights =
    softmax(scores), the softmax Jacobian-vector product for row i is
        d_scores_i = weights_i * (d_weights_i - sum(d_weights_i * weights_i))
    which follows from d(softmax_i)/d(x_j) = softmax_i * (1[i=j] - softmax_j).
    The 1/sqrt(d_k) scaling and the Q K^T matmul are then chained through
    with ordinary matrix calculus.

    Args:
        d_output: gradient of the loss with respect to the forward output,
            shape (..., seq_len_q, d_v)
        cache: the tuple returned by the forward pass

    Returns:
        dq, dk, dv: gradients with the same shapes as q, k, v
    """
    q, k, v, weights = cache
    d_k = q.shape[-1]

    dv = np.matmul(np.swapaxes(weights, -1, -2), d_output)
    d_weights = np.matmul(d_output, np.swapaxes(v, -1, -2))

    row_sum = np.sum(d_weights * weights, axis=-1, keepdims=True)
    d_scores = weights * (d_weights - row_sum) / np.sqrt(d_k)

    dq = np.matmul(d_scores, k)
    dk = np.matmul(np.swapaxes(d_scores, -1, -2), q)

    return dq, dk, dv
