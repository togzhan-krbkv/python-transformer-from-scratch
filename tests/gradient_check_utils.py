"""Numerical gradient checking utility, shared across component tests."""

import numpy as np


def numerical_gradient(f, x, epsilon=1e-5):
    """Approximate the gradient of a scalar-valued function f at x.

    Uses the centered finite difference formula elementwise:
        df/dx_i = (f(x with x_i + eps) - f(x with x_i - eps)) / (2 * eps)

    Args:
        f: callable taking an array shaped like x and returning a scalar.
        x: array of input values; modified in place during the sweep and
            restored to its original values before returning.
        epsilon: perturbation size.

    Returns:
        Array the same shape as x holding the numerical gradient.
    """
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        original = x[idx]

        x[idx] = original + epsilon
        f_plus = f(x)

        x[idx] = original - epsilon
        f_minus = f(x)

        x[idx] = original
        grad[idx] = (f_plus - f_minus) / (2 * epsilon)

        it.iternext()
    return grad


def relative_error(analytic, numerical):
    """Elementwise relative error between analytic and numerical gradients.

    The denominator is floored at a small constant so that entries where
    both gradients are near zero do not produce a spurious large ratio.
    """
    denom = np.maximum(np.abs(analytic) + np.abs(numerical), 1e-8)
    return np.abs(analytic - numerical) / denom
