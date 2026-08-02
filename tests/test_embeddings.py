import numpy as np

from transformer.embeddings import TokenEmbedding, sinusoidal_positional_encoding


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
