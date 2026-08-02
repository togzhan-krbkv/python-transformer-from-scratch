"""Position-wise feed-forward network: two linear layers with a ReLU in between."""

import numpy as np

from transformer.linear import Linear


class FeedForward:
    """FFN(x) = ReLU(x W1 + b1) W2 + b2, applied independently at each position.

    d_ff is the inner (hidden) dimension. The original Transformer paper
    uses d_ff = 4 * d_model; the same weights are applied at every
    sequence position, since Linear's matmul already broadcasts over all
    leading dimensions.
    """

    def __init__(self, d_model, d_ff, seed=None):
        rng = np.random.default_rng(seed)
        seeds = rng.integers(0, 1_000_000, size=2)
        self.linear1 = Linear(d_model, d_ff, seed=int(seeds[0]))
        self.linear2 = Linear(d_ff, d_model, seed=int(seeds[1]))
        self.relu_mask = None

    def forward(self, x):
        """Forward pass.

        Args:
            x: array of shape (..., d_model)

        Returns:
            Array of shape (..., d_model)
        """
        hidden = self.linear1.forward(x)
        self.relu_mask = hidden > 0
        activated = hidden * self.relu_mask
        return self.linear2.forward(activated)

    def backward(self, d_output):
        """Backward pass.

        ReLU's local gradient is 1 where the pre-activation was positive
        and 0 elsewhere, so the upstream gradient is simply masked with
        the same boolean array saved during the forward pass.

        Args:
            d_output: gradient of the loss w.r.t. the layer output, shape
                (..., d_model)

        Returns:
            dx: gradient w.r.t. the layer input, same shape as x

        Weight and bias gradients for linear1 and linear2 are set as a
        side effect on those Linear instances.
        """
        d_activated = self.linear2.backward(d_output)
        d_hidden = d_activated * self.relu_mask
        dx = self.linear1.backward(d_hidden)
        return dx

    def parameters(self):
        """List of (param, grad) pairs across both linear layers."""
        return self.linear1.parameters() + self.linear2.parameters()
