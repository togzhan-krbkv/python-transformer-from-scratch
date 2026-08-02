"""Numerical gradient checks across the full model plus loss pipeline.

Every individual component already has its own gradient check from an
earlier milestone. This file checks that wiring the model together with
the training loss (Model.forward -> softmax_cross_entropy ->
Model.backward) still produces correct gradients end to end, reaching
into parameters at every depth: the token embedding table, a projection
inside the first block's attention, a feed-forward weight, a layer
norm's gamma, and the final output projection.
"""

import numpy as np

from transformer.model import Model
from transformer.trainer import softmax_cross_entropy
from gradient_check_utils import numerical_gradient, relative_error


def _make_tiny_model(seed):
    return Model(
        vocab_size=5,
        d_model=4,
        num_heads=2,
        d_ff=6,
        num_layers=1,
        max_seq_len=4,
        seed=seed,
    )


def _check_param_gradient(get_param, seed):
    model = _make_tiny_model(seed)
    ids = np.array([[0, 1, 2]])
    targets = np.array([[1, 2, 3]])

    logits = model.forward(ids)
    _, d_logits = softmax_cross_entropy(logits, targets)
    model.backward(d_logits)

    holder, attr = get_param(model)
    analytic = getattr(holder, f"d_{attr}").copy()

    def loss_fn(value):
        setattr(holder, attr, value)
        logits = model.forward(ids)
        loss, _ = softmax_cross_entropy(logits, targets)
        return loss

    numerical = numerical_gradient(loss_fn, getattr(holder, attr).copy())
    error = relative_error(analytic, numerical)
    assert np.max(error) < 1e-4


def test_gradient_check_token_embedding_weight():
    _check_param_gradient(lambda m: (m.token_embedding, "weight"), seed=0)


def test_gradient_check_output_projection_weight():
    _check_param_gradient(lambda m: (m.output_proj, "weight"), seed=1)


def test_gradient_check_first_block_attention_weight():
    _check_param_gradient(lambda m: (m.blocks[0].attention.w_q, "weight"), seed=2)


def test_gradient_check_first_block_feed_forward_weight():
    _check_param_gradient(lambda m: (m.blocks[0].feed_forward.linear1, "weight"), seed=3)


def test_gradient_check_first_block_norm_gamma():
    _check_param_gradient(lambda m: (m.blocks[0].norm1, "gamma"), seed=4)
