import numpy as np

from transformer.linear import Linear
from gradient_check_utils import numerical_gradient, relative_error


def test_output_shape():
    layer = Linear(in_features=4, out_features=6, seed=0)
    x = np.random.default_rng(1).normal(size=(2, 3, 4))
    output = layer.forward(x)
    assert output.shape == (2, 3, 6)


def test_gradient_check_input_x():
    layer = Linear(in_features=4, out_features=3, seed=2)
    x = np.random.default_rng(3).normal(size=(2, 4))
    d_output = np.random.default_rng(4).normal(size=(2, 3))

    layer.forward(x)
    dx = layer.backward(d_output)

    def loss_fn(x_in):
        return np.sum(layer.forward(x_in) * d_output)

    numerical_dx = numerical_gradient(loss_fn, x.copy())
    error = relative_error(dx, numerical_dx)
    assert np.max(error) < 1e-5


def test_gradient_check_weight():
    layer = Linear(in_features=4, out_features=3, seed=5)
    x = np.random.default_rng(6).normal(size=(2, 4))
    d_output = np.random.default_rng(7).normal(size=(2, 3))

    layer.forward(x)
    layer.backward(d_output)
    analytic = layer.d_weight.copy()

    def loss_fn(weight):
        layer.weight = weight
        return np.sum(layer.forward(x) * d_output)

    numerical = numerical_gradient(loss_fn, layer.weight.copy())
    error = relative_error(analytic, numerical)
    assert np.max(error) < 1e-5


def test_gradient_check_bias():
    layer = Linear(in_features=4, out_features=3, seed=8)
    x = np.random.default_rng(9).normal(size=(2, 4))
    d_output = np.random.default_rng(10).normal(size=(2, 3))

    layer.forward(x)
    layer.backward(d_output)
    analytic = layer.d_bias.copy()

    def loss_fn(bias):
        layer.bias = bias
        return np.sum(layer.forward(x) * d_output)

    numerical = numerical_gradient(loss_fn, layer.bias.copy())
    error = relative_error(analytic, numerical)
    assert np.max(error) < 1e-5
