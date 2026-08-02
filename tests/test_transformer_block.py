import numpy as np

from transformer.attention import causal_mask
from transformer.transformer_block import TransformerBlock
from gradient_check_utils import numerical_gradient, relative_error


def _make_block(seed, d_model=6, num_heads=2, d_ff=10):
    return TransformerBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, seed=seed)


def test_output_shape():
    block = _make_block(seed=0, d_model=8, num_heads=2, d_ff=16)
    x = np.random.default_rng(1).normal(size=(2, 5, 8))
    output = block.forward(x)
    assert output.shape == (2, 5, 8)


def test_causal_mask_blocks_future_information():
    seq_len = 4
    block = _make_block(seed=2, d_model=8, num_heads=2, d_ff=16)
    mask = causal_mask(seq_len)
    x = np.random.default_rng(3).normal(size=(1, seq_len, 8))

    output_a = block.forward(x, mask=mask)
    x_perturbed = x.copy()
    x_perturbed[0, -1] += 100.0
    output_b = block.forward(x_perturbed, mask=mask)

    assert np.allclose(output_a[0, :-1], output_b[0, :-1])
    assert not np.allclose(output_a[0, -1], output_b[0, -1])


def test_gradient_check_dx():
    block = _make_block(seed=4)
    x = np.random.default_rng(5).normal(size=(1, 3, 6))
    d_output = np.random.default_rng(6).normal(size=(1, 3, 6))

    block.forward(x)
    dx = block.backward(d_output)

    def loss_fn(x_in):
        return np.sum(block.forward(x_in) * d_output)

    numerical_dx = numerical_gradient(loss_fn, x.copy())
    error = relative_error(dx, numerical_dx)
    assert np.max(error) < 1e-4


def test_gradient_check_dx_with_causal_mask():
    seq_len = 3
    block = _make_block(seed=7)
    x = np.random.default_rng(8).normal(size=(1, seq_len, 6))
    d_output = np.random.default_rng(9).normal(size=(1, seq_len, 6))
    mask = causal_mask(seq_len)

    block.forward(x, mask=mask)
    dx = block.backward(d_output)

    def loss_fn(x_in):
        return np.sum(block.forward(x_in, mask=mask) * d_output)

    numerical_dx = numerical_gradient(loss_fn, x.copy())
    error = relative_error(dx, numerical_dx)
    assert np.max(error) < 1e-4


def _check_param_gradient(get_param, seed):
    """Gradient-check one parameter reached through the full block's wiring.

    get_param takes the block and returns (holder, attr_name), e.g.
    (block.attention.w_q, "weight"), so this same helper can reach into
    any sublayer without duplicating the check for each one.
    """
    block = _make_block(seed=seed)
    x = np.random.default_rng(seed + 50).normal(size=(1, 3, 6))
    d_output = np.random.default_rng(seed + 100).normal(size=(1, 3, 6))

    block.forward(x)
    block.backward(d_output)

    holder, attr = get_param(block)
    analytic = getattr(holder, f"d_{attr}").copy()

    def loss_fn(value):
        setattr(holder, attr, value)
        return np.sum(block.forward(x) * d_output)

    numerical = numerical_gradient(loss_fn, getattr(holder, attr).copy())
    error = relative_error(analytic, numerical)
    assert np.max(error) < 1e-4


def test_gradient_check_attention_w_q_weight():
    _check_param_gradient(lambda b: (b.attention.w_q, "weight"), seed=10)


def test_gradient_check_attention_w_o_weight():
    _check_param_gradient(lambda b: (b.attention.w_o, "weight"), seed=11)


def test_gradient_check_feed_forward_linear1_weight():
    _check_param_gradient(lambda b: (b.feed_forward.linear1, "weight"), seed=12)


def test_gradient_check_feed_forward_linear2_weight():
    _check_param_gradient(lambda b: (b.feed_forward.linear2, "weight"), seed=13)


def test_gradient_check_norm1_gamma():
    _check_param_gradient(lambda b: (b.norm1, "gamma"), seed=14)


def test_gradient_check_norm2_gamma():
    _check_param_gradient(lambda b: (b.norm2, "gamma"), seed=15)
