import numpy as np

from transformer.model import Model


def _make_model(seed, vocab_size=6, d_model=8, num_heads=2, d_ff=16, num_layers=2, max_seq_len=10):
    return Model(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        num_layers=num_layers,
        max_seq_len=max_seq_len,
        seed=seed,
    )


def test_forward_output_shape():
    model = _make_model(seed=0)
    ids = np.array([[1, 2, 3, 4], [0, 5, 2, 1]])
    logits = model.forward(ids)
    assert logits.shape == (2, 4, 6)


def test_causal_mask_blocks_future_information():
    model = _make_model(seed=1)
    seq_len = 5
    ids = np.array([[1, 2, 3, 4, 5]])

    logits_a = model.forward(ids)
    ids_perturbed = ids.copy()
    ids_perturbed[0, -1] = (ids_perturbed[0, -1] + 1) % model.vocab_size
    logits_b = model.forward(ids_perturbed)

    assert np.allclose(logits_a[0, :-1], logits_b[0, :-1])
    assert not np.allclose(logits_a[0, -1], logits_b[0, -1])


def test_parameters_count_matches_expected_structure():
    num_layers = 2
    model = _make_model(seed=2, num_layers=num_layers)

    # Per block: 4 attention projections + 2 feed-forward layers, each
    # contributing (weight, bias), plus 2 layer norms, each contributing
    # (gamma, beta). Plus the token embedding and the output projection.
    params_per_block = (4 + 2) * 2 + 2 * 2
    expected = num_layers * params_per_block + 1 + 2

    assert len(model.parameters()) == expected


def test_all_gradients_present_and_shape_matched_after_backward():
    model = _make_model(seed=3, num_layers=1)
    ids = np.array([[1, 2, 3]])
    logits = model.forward(ids)
    d_logits = np.random.default_rng(4).normal(size=logits.shape)
    model.backward(d_logits)

    for param, grad in model.parameters():
        assert grad is not None
        assert grad.shape == param.shape


def test_save_and_load_weights_round_trip(tmp_path):
    model = _make_model(seed=5, num_layers=1)
    ids = np.array([[1, 2, 3]])
    original_logits = model.forward(ids)

    weights_path = tmp_path / "weights.npz"
    model.save_weights(weights_path)

    # A freshly constructed model with a different seed starts from
    # different weights, so it must produce different output before
    # loading and matching output after.
    reloaded = _make_model(seed=99, num_layers=1)
    assert not np.allclose(reloaded.forward(ids), original_logits)

    reloaded.load_weights(weights_path)
    assert np.allclose(reloaded.forward(ids), original_logits)
