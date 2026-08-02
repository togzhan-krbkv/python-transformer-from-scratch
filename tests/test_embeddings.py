import numpy as np

from transformer.embeddings import TokenEmbedding, sinusoidal_positional_encoding
from gradient_check_utils import numerical_gradient, relative_error


def test_embedding_output_shape():
    embedding = TokenEmbedding(vocab_size=10, d_model=8, seed=0)
    ids = np.array([[1, 2, 3], [4, 5, 6]])
    output = embedding.forward(ids)
    assert output.shape == (2, 3, 8)


def test_embedding_lookup_matches_weight_rows():
    embedding = TokenEmbedding(vocab_size=10, d_model=8, seed=0)
    ids = np.array([[0, 1]])
    output = embedding.forward(ids)
    assert np.allclose(output[0, 0], embedding.weight[0])
    assert np.allclose(output[0, 1], embedding.weight[1])


def test_positional_encoding_shape():
    encoding = sinusoidal_positional_encoding(seq_len=5, d_model=8)
    assert encoding.shape == (5, 8)


def test_positional_encoding_first_position_is_sin_zero_cos_one():
    encoding = sinusoidal_positional_encoding(seq_len=1, d_model=4)
    assert np.allclose(encoding[0, 0::2], 0.0)
    assert np.allclose(encoding[0, 1::2], 1.0)


def test_positional_encoding_bounded():
    encoding = sinusoidal_positional_encoding(seq_len=50, d_model=16)
    assert np.all(encoding <= 1.0) and np.all(encoding >= -1.0)


def test_positional_encoding_distinct_across_positions():
    encoding = sinusoidal_positional_encoding(seq_len=10, d_model=16)
    for i in range(1, 10):
        assert not np.allclose(encoding[i], encoding[0])


def test_embedding_backward_accumulates_repeated_ids():
    """A repeated token id should sum its gradient, not overwrite it.

    This is what distinguishes a scatter-add backward from a plain
    assignment: without accumulation, only the last occurrence's
    gradient would survive.
    """
    embedding = TokenEmbedding(vocab_size=5, d_model=3, seed=0)
    ids = np.array([[0, 0]])
    embedding.forward(ids)
    d_output = np.array([[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]])
    embedding.backward(d_output)
    assert np.allclose(embedding.d_weight[0], [3.0, 3.0, 3.0])
    assert np.allclose(embedding.d_weight[1:], 0.0)


def test_embedding_gradient_check():
    embedding = TokenEmbedding(vocab_size=5, d_model=3, seed=1)
    ids = np.array([[0, 1, 0]])
    d_output = np.random.default_rng(2).normal(size=(1, 3, 3))

    embedding.forward(ids)
    embedding.backward(d_output)
    analytic = embedding.d_weight.copy()

    def loss_fn(weight):
        embedding.weight = weight
        return np.sum(embedding.forward(ids) * d_output)

    numerical = numerical_gradient(loss_fn, embedding.weight.copy())
    error = relative_error(analytic, numerical)
    assert np.max(error) < 1e-5
