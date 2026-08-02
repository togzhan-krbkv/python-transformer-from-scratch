"""Layer normalization: forward and backward pass."""

import numpy as np


class LayerNorm:
    """Normalizes across the last dimension, then applies a learned scale and shift.

    y = gamma * (x - mean) / sqrt(var + eps) + beta

    mean and var are computed per row, over the last axis only, which is
    what distinguishes layer norm from batch norm: it does not mix
    statistics across the batch or across sequence positions.
    """

    def __init__(self, d_model, eps=1e-5):
        self.gamma = np.ones(d_model)
        self.beta = np.zeros(d_model)
        self.eps = eps
        self.d_gamma = None
        self.d_beta = None
        self.cache = None

    def forward(self, x):
        """Forward pass.

        Args:
            x: array of shape (..., d_model)

        Returns:
            Array of shape (..., d_model)
        """
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        std_inv = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x - mean) * std_inv

        self.cache = (x_hat, std_inv)
        return self.gamma * x_hat + self.beta

    def backward(self, d_output):
        """Backward pass. Sets self.d_gamma and self.d_beta as a side effect.

        Derivation: with x_hat = (x - mean) / std and y = gamma * x_hat +
        beta, the mean and variance are themselves functions of every
        element of x, so their contribution to dx does not vanish. The
        closed form below is the standard simplification of that chain
        rule (the same derivation used for batch norm, with the reduction
        axis moved from the batch to the feature dimension):

            dx = (1/n) * std_inv * (n * dxhat - sum(dxhat) - xhat * sum(dxhat * xhat))

        where dxhat = d_output * gamma and the two sums are per row, over
        the last axis.

        Args:
            d_output: gradient of the loss w.r.t. the layer output, shape
                (..., d_model)

        Returns:
            dx: gradient w.r.t. the layer input, same shape as d_output
        """
        x_hat, std_inv = self.cache
        n = x_hat.shape[-1]

        reduce_axes = tuple(range(d_output.ndim - 1))
        self.d_gamma = np.sum(d_output * x_hat, axis=reduce_axes)
        self.d_beta = np.sum(d_output, axis=reduce_axes)

        d_x_hat = d_output * self.gamma
        dx = (1.0 / n) * std_inv * (
            n * d_x_hat
            - np.sum(d_x_hat, axis=-1, keepdims=True)
            - x_hat * np.sum(d_x_hat * x_hat, axis=-1, keepdims=True)
        )
        return dx

    def parameters(self):
        """List of (param, grad) pairs for the optimizer to update."""
        return [(self.gamma, self.d_gamma), (self.beta, self.d_beta)]
