"""Adam optimizer."""

import numpy as np


class Adam:
    """Adam: per-parameter adaptive learning rates from running estimates
    of the gradient's first and second moments.

    Each call to step() takes the current list of (param, grad) pairs
    rather than binding them once at construction, since a module's
    gradient array is a fresh object after every backward pass while its
    parameter array is updated in place and keeps its identity. Per
    parameter moment state (m, v) is allocated lazily on the first step
    and indexed by position in that list, so the caller must collect
    parameters in the same order every time.
    """

    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = None
        self.v = None

    def step(self, parameters):
        """Apply one Adam update to every parameter, using its current gradient.

        Args:
            parameters: list of (param, grad) pairs. Each param array is
                updated in place.
        """
        if self.m is None:
            self.m = [np.zeros_like(param) for param, _ in parameters]
            self.v = [np.zeros_like(param) for param, _ in parameters]

        self.t += 1
        bias_correction1 = 1.0 - self.beta1 ** self.t
        bias_correction2 = 1.0 - self.beta2 ** self.t

        for i, (param, grad) in enumerate(parameters):
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (grad ** 2)

            m_hat = self.m[i] / bias_correction1
            v_hat = self.v[i] / bias_correction2

            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
