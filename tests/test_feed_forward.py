import numpy as np

from transformer.feed_forward import FeedForward
from gradient_check_utils import numerical_gradient, relative_error


def test_output_shape():
    ff = FeedForward(d_model=6, d_ff=12, seed=0)
    x = np.random.default_rng(1).normal(size=(2, 4, 6))
    output = ff.forward(x)
    assert output.shape == (2, 4, 6)


def test_relu_mask_matches_hidden_sign():
    ff = FeedForward(d_model=4, d_ff=8, seed=2)
    x = np.random.default_rng(3).normal(size=(3, 4))
    ff.forward(x)
    hidden = x @ ff.linear1.weight + ff.linear1.bias
    assert np.array_equal(ff.relu_mask, hidden > 0)


def test_positions_processed_independently():
    ff = FeedForward(d_model=4, d_ff=8, seed=9)
    x = np.random.default_rng(10).normal(size=(1, 3, 4))
    output_a = ff.forward(x)

    x_perturbed = x.copy()
    x_perturbed[0, 1] += 5.0
    output_b = ff.forward(x_perturbed)

    assert np.allclose(output_a[0, 0], output_b[0, 0])
    assert np.allclose(output_a[0, 2], output_b[0, 2])
    assert not np.allclose(output_a[0, 1], output_b[0, 1])


def test_gradient_check_dx():
    ff = FeedForward(d_model=4, d_ff=6, seed=4)
    x = np.random.default_rng(5).normal(size=(2, 4))
    d_output = np.random.default_rng(6).normal(size=(2, 4))

    ff.forward(x)
    dx = ff.backward(d_output)

    def loss_fn(x_in):
        return np.sum(ff.forward(x_in) * d_output)

    numerical_dx = numerical_gradient(loss_fn, x.copy())
    error = relative_error(dx, numerical_dx)
    assert np.max(error) < 1e-5


def _check_weight_gradient(layer_name, seed):
    ff = FeedForward(d_model=4, d_ff=6, seed=seed)
    x = np.random.default_rng(seed + 50).normal(size=(2, 4))
    d_output = np.random.default_rng(seed + 100).normal(size=(2, 4))

    layer = getattr(ff, layer_name)

    ff.forward(x)
    ff.backward(d_output)
    analytic = layer.d_weight.copy()

    def loss_fn(weight):
        layer.weight = weight
        return np.sum(ff.forward(x) * d_output)

    numerical = numerical_gradient(loss_fn, layer.weight.copy())
    error = relative_error(analytic, numerical)
    assert np.max(error) < 1e-5


def test_gradient_check_linear1_weight():
    _check_weight_gradient("linear1", seed=11)


def test_gradient_check_linear2_weight():
    _check_weight_gradient("linear2", seed=12)
