import numpy as np

from transformer.layer_norm import LayerNorm
from gradient_check_utils import numerical_gradient, relative_error


def test_output_shape():
    layer = LayerNorm(d_model=6)
    x = np.random.default_rng(0).normal(size=(2, 4, 6))
    output = layer.forward(x)
    assert output.shape == (2, 4, 6)


def test_normalizes_to_zero_mean_unit_variance_before_scale_and_shift():
    layer = LayerNorm(d_model=6)
    x = np.random.default_rng(1).normal(loc=5.0, scale=3.0, size=(3, 6))
    layer.forward(x)
    x_hat = layer.cache[0]
    assert np.allclose(np.mean(x_hat, axis=-1), 0.0, atol=1e-6)
    assert np.allclose(np.var(x_hat, axis=-1), 1.0, atol=1e-5)


def test_output_matches_gamma_and_beta_when_not_default():
    layer = LayerNorm(d_model=4)
    layer.gamma = np.array([2.0, 2.0, 2.0, 2.0])
    layer.beta = np.array([1.0, 1.0, 1.0, 1.0])
    x = np.random.default_rng(2).normal(size=(2, 4))
    output = layer.forward(x)
    x_hat = layer.cache[0]
    assert np.allclose(output, 2.0 * x_hat + 1.0)


def test_gradient_check_dx():
    layer = LayerNorm(d_model=5)
    x = np.random.default_rng(3).normal(size=(2, 5))
    d_output = np.random.default_rng(4).normal(size=(2, 5))

    layer.forward(x)
    dx = layer.backward(d_output)

    def loss_fn(x_in):
        return np.sum(layer.forward(x_in) * d_output)

    numerical_dx = numerical_gradient(loss_fn, x.copy())
    error = relative_error(dx, numerical_dx)
    assert np.max(error) < 1e-4


def test_gradient_check_gamma():
    layer = LayerNorm(d_model=5)
    x = np.random.default_rng(5).normal(size=(2, 5))
    d_output = np.random.default_rng(6).normal(size=(2, 5))

    layer.forward(x)
    layer.backward(d_output)
    analytic = layer.d_gamma.copy()

    def loss_fn(gamma):
        layer.gamma = gamma
        return np.sum(layer.forward(x) * d_output)

    numerical = numerical_gradient(loss_fn, layer.gamma.copy())
    error = relative_error(analytic, numerical)
    assert np.max(error) < 1e-4


def test_gradient_check_beta():
    layer = LayerNorm(d_model=5)
    x = np.random.default_rng(7).normal(size=(2, 5))
    d_output = np.random.default_rng(8).normal(size=(2, 5))

    layer.forward(x)
    layer.backward(d_output)
    analytic = layer.d_beta.copy()

    def loss_fn(beta):
        layer.beta = beta
        return np.sum(layer.forward(x) * d_output)

    numerical = numerical_gradient(loss_fn, layer.beta.copy())
    error = relative_error(analytic, numerical)
    assert np.max(error) < 1e-4
