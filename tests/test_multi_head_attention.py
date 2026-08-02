import numpy as np

from transformer.attention import causal_mask
from transformer.multi_head_attention import MultiHeadAttention
from gradient_check_utils import numerical_gradient, relative_error


def _make_mha(seed, d_model=6, num_heads=2):
    return MultiHeadAttention(d_model=d_model, num_heads=num_heads, seed=seed)


def test_output_shape():
    mha = _make_mha(seed=0, d_model=8, num_heads=2)
    x = np.random.default_rng(1).normal(size=(2, 5, 8))
    output = mha.forward(x)
    assert output.shape == (2, 5, 8)


def test_raises_when_d_model_not_divisible_by_num_heads():
    try:
        MultiHeadAttention(d_model=10, num_heads=3)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_causal_mask_blocks_future_information():
    mha = _make_mha(seed=2, d_model=8, num_heads=2)
    seq_len = 4
    mask = causal_mask(seq_len)
    x = np.random.default_rng(3).normal(size=(1, seq_len, 8))

    output_a = mha.forward(x, mask=mask)

    x_perturbed = x.copy()
    x_perturbed[0, -1] += 100.0
    output_b = mha.forward(x_perturbed, mask=mask)

    # Positions before the last one cannot attend forward, so a change to
    # the last position must leave every earlier output untouched.
    assert np.allclose(output_a[0, :-1], output_b[0, :-1])
    assert not np.allclose(output_a[0, -1], output_b[0, -1])


def test_gradient_check_input_x():
    mha = _make_mha(seed=4)
    x = np.random.default_rng(5).normal(size=(1, 3, 6))
    d_output = np.random.default_rng(6).normal(size=(1, 3, 6))

    mha.forward(x)
    dx = mha.backward(d_output)

    def loss_fn(x_in):
        out = mha.forward(x_in)
        return np.sum(out * d_output)

    numerical_dx = numerical_gradient(loss_fn, x.copy())
    error = relative_error(dx, numerical_dx)
    assert np.max(error) < 1e-4


def _check_projection_weight_gradient(which, seed):
    mha = _make_mha(seed=seed)
    x = np.random.default_rng(seed + 50).normal(size=(1, 3, 6))
    d_output = np.random.default_rng(seed + 100).normal(size=(1, 3, 6))

    projection = getattr(mha, which)

    mha.forward(x)
    mha.backward(d_output)
    analytic = projection.d_weight.copy()

    def loss_fn(weight):
        projection.weight = weight
        out = mha.forward(x)
        return np.sum(out * d_output)

    numerical = numerical_gradient(loss_fn, projection.weight.copy())
    error = relative_error(analytic, numerical)
    assert np.max(error) < 1e-4


def test_gradient_check_w_q_weight():
    _check_projection_weight_gradient("w_q", seed=7)


def test_gradient_check_w_k_weight():
    _check_projection_weight_gradient("w_k", seed=8)


def test_gradient_check_w_v_weight():
    _check_projection_weight_gradient("w_v", seed=9)


def test_gradient_check_w_o_weight():
    _check_projection_weight_gradient("w_o", seed=10)
