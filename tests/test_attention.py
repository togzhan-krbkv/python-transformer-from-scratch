import numpy as np

from transformer.attention import (
    causal_mask,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
    softmax,
)
from gradient_check_utils import numerical_gradient, relative_error


def _random_qkv(seed, batch=1, seq_len=3, d_model=4):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(batch, seq_len, d_model))
    k = rng.normal(size=(batch, seq_len, d_model))
    v = rng.normal(size=(batch, seq_len, d_model))
    return q, k, v


def _check_input_gradient(which, seed, mask=None):
    """Gradient check one of q, k, v against a random downstream loss.

    A random projection of the output is used as the loss instead of a
    plain sum, so that the check is sensitive to errors that a uniform
    d_output could accidentally cancel out.
    """
    q, k, v = _random_qkv(seed)
    output, cache = scaled_dot_product_attention_forward(q, k, v, mask=mask)
    d_output = np.random.default_rng(seed + 100).normal(size=output.shape)

    dq, dk, dv = scaled_dot_product_attention_backward(d_output, cache)
    analytic = {"q": dq, "k": dk, "v": dv}[which]
    inputs = {"q": q, "k": k, "v": v}

    def loss_fn(x):
        qq = x if which == "q" else q
        kk = x if which == "k" else k
        vv = x if which == "v" else v
        out, _ = scaled_dot_product_attention_forward(qq, kk, vv, mask=mask)
        return np.sum(out * d_output)

    numerical = numerical_gradient(loss_fn, inputs[which].copy())
    error = relative_error(analytic, numerical)
    assert np.max(error) < 1e-5


def test_softmax_rows_sum_to_one():
    x = np.random.default_rng(0).normal(size=(4, 5))
    weights = softmax(x)
    assert np.allclose(weights.sum(axis=-1), 1.0)


def test_softmax_numerically_stable_with_large_values():
    x = np.array([[1000.0, 1001.0, 1002.0]])
    weights = softmax(x)
    assert np.all(np.isfinite(weights))
    assert np.allclose(weights.sum(axis=-1), 1.0)


def test_causal_mask_shape():
    mask = causal_mask(4)
    assert mask.shape == (4, 4)


def test_causal_mask_allows_only_past_and_current_positions():
    mask = causal_mask(4)
    future_positions = np.triu(np.ones((4, 4)), k=1).astype(bool)
    assert np.all(mask[future_positions] == -np.inf)
    assert np.all(mask[~future_positions] == 0.0)


def test_forward_output_shape():
    q, k, v = _random_qkv(seed=1, batch=2, seq_len=5, d_model=8)
    output, _ = scaled_dot_product_attention_forward(q, k, v)
    assert output.shape == (2, 5, 8)


def test_attention_weights_sum_to_one():
    q, k, v = _random_qkv(seed=2, seq_len=4, d_model=8)
    _, cache = scaled_dot_product_attention_forward(q, k, v)
    weights = cache[3]
    assert np.allclose(weights.sum(axis=-1), 1.0)


def test_causal_mask_blocks_future_positions():
    seq_len = 5
    q, k, v = _random_qkv(seed=3, seq_len=seq_len, d_model=8)
    mask = causal_mask(seq_len)
    _, cache = scaled_dot_product_attention_forward(q, k, v, mask=mask)
    weights = cache[3]
    future_positions = np.triu(np.ones((seq_len, seq_len)), k=1).astype(bool)
    assert np.allclose(weights[0][future_positions], 0.0)


def test_backward_gradient_check_q():
    _check_input_gradient("q", seed=4)


def test_backward_gradient_check_k():
    _check_input_gradient("k", seed=5)


def test_backward_gradient_check_v():
    _check_input_gradient("v", seed=6)


def test_backward_gradient_check_q_with_causal_mask():
    _check_input_gradient("q", seed=7, mask=causal_mask(3))


def test_backward_gradient_check_k_with_causal_mask():
    _check_input_gradient("k", seed=8, mask=causal_mask(3))


def test_backward_gradient_check_v_with_causal_mask():
    _check_input_gradient("v", seed=9, mask=causal_mask(3))
