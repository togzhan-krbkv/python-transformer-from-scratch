"""A fully connected linear (dense) layer, used inside attention projections
and, in a later milestone, the feed-forward network.
"""

import numpy as np


class Linear:
    """Linear layer: y = x @ W + b, with weight and bias gradients."""

    def __init__(self, in_features, out_features, seed=None):
        rng = np.random.default_rng(seed)
        # Glorot/Xavier uniform init keeps activation variance roughly
        # stable as signals pass through several stacked layers.
        limit = np.sqrt(6.0 / (in_features + out_features))
        self.weight = rng.uniform(-limit, limit, size=(in_features, out_features))
        self.bias = np.zeros(out_features)
        self.d_weight = None
        self.d_bias = None
        self.cache = None

    def forward(self, x):
        """Forward pass.

        Args:
            x: array of shape (..., in_features)

        Returns:
            Array of shape (..., out_features)
        """
        self.cache = x
        return np.matmul(x, self.weight) + self.bias

    def backward(self, d_output):
        """Backward pass. Sets self.d_weight and self.d_bias as a side effect.

        Args:
            d_output: gradient of the loss w.r.t. the layer output, shape
                (..., out_features)

        Returns:
            dx: gradient w.r.t. the layer input, same shape as the cached x
        """
        x = self.cache
        flat_x = x.reshape(-1, x.shape[-1])
        flat_d_output = d_output.reshape(-1, d_output.shape[-1])

        self.d_weight = flat_x.T @ flat_d_output
        self.d_bias = np.sum(flat_d_output, axis=0)
        dx = np.matmul(d_output, self.weight.T)
        return dx

    def parameters(self):
        """List of (param, grad) pairs for the optimizer to update."""
        return [(self.weight, self.d_weight), (self.bias, self.d_bias)]
