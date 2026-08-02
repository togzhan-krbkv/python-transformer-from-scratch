import numpy as np

from transformer.generate import (
    generate,
    greedy_decode,
    temperature_sample,
    top_k_sample,
)
from transformer.model import Model
from transformer.trainer import Trainer


def test_greedy_decode_picks_argmax():
    logits = np.array([[0.1, 0.9, 0.2], [5.0, 1.0, 2.0]])
    result = greedy_decode(logits)
    assert np.array_equal(result, [1, 0])


def test_greedy_decode_is_deterministic():
    logits = np.random.default_rng(0).normal(size=(3, 6))
    assert np.array_equal(greedy_decode(logits), greedy_decode(logits))


def test_temperature_sample_returns_valid_ids():
    logits = np.random.default_rng(1).normal(size=(4, 5))
    rng = np.random.default_rng(2)
    result = temperature_sample(logits, temperature=1.0, rng=rng)
    assert result.shape == (4,)
    assert np.all(result >= 0) and np.all(result < 5)


def test_temperature_rejects_non_positive_value():
    logits = np.zeros((1, 3))
    rng = np.random.default_rng(0)
    try:
        temperature_sample(logits, temperature=0.0, rng=rng)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_low_temperature_concentrates_on_the_top_logit():
    logits = np.array([[0.0, 5.0, 0.0]])
    rng = np.random.default_rng(3)
    samples = [temperature_sample(logits, temperature=0.05, rng=rng)[0] for _ in range(50)]
    assert all(sample == 1 for sample in samples)


def test_top_k_sample_only_returns_top_k_indices():
    logits = np.array([[0.0, 1.0, 5.0, 2.0, 0.5]])
    rng = np.random.default_rng(4)
    top_2_indices = {2, 3}

    for _ in range(50):
        sampled = top_k_sample(logits, k=2, temperature=1.0, rng=rng)
        assert sampled[0] in top_2_indices


def test_top_k_larger_than_vocab_behaves_like_full_softmax():
    logits = np.random.default_rng(5).normal(size=(2, 4))
    rng = np.random.default_rng(6)
    result = top_k_sample(logits, k=100, temperature=1.0, rng=rng)
    assert result.shape == (2,)
    assert np.all(result >= 0) and np.all(result < 4)


def _make_model(seed, vocab_size=6, d_model=8, num_heads=2, d_ff=16, num_layers=2, max_seq_len=6):
    return Model(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        num_layers=num_layers,
        max_seq_len=max_seq_len,
        seed=seed,
    )


def test_generate_output_shape():
    model = _make_model(seed=0)
    start_ids = np.array([[1, 2, 3]])
    result = generate(model, start_ids, max_new_tokens=4, strategy="greedy")
    assert result.shape == (1, 7)
    assert np.array_equal(result[:, :3], start_ids)


def test_generate_greedy_is_deterministic():
    model = _make_model(seed=1)
    start_ids = np.array([[0, 1]])
    result_a = generate(model, start_ids, max_new_tokens=5, strategy="greedy")
    result_b = generate(model, start_ids, max_new_tokens=5, strategy="greedy")
    assert np.array_equal(result_a, result_b)


def test_generate_truncates_context_beyond_max_seq_len():
    model = _make_model(seed=2, max_seq_len=4)
    start_ids = np.array([[0, 1, 2]])
    # 3 prompt tokens + 10 generated exceeds max_seq_len; should not raise.
    result = generate(model, start_ids, max_new_tokens=10, strategy="greedy")
    assert result.shape == (1, 13)


def test_generate_rejects_unknown_strategy():
    model = _make_model(seed=3)
    start_ids = np.array([[0, 1]])
    try:
        generate(model, start_ids, max_new_tokens=1, strategy="nonsense")
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_generate_top_k_requires_k():
    model = _make_model(seed=4)
    start_ids = np.array([[0, 1]])
    try:
        generate(model, start_ids, max_new_tokens=1, strategy="top_k")
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_generate_continues_a_learned_pattern():
    """Functional check: a model trained to predict a repeating cycle
    should greedily generate the correct continuation, not just produce
    correctly shaped output.
    """
    vocab_size = 4
    seq_len = 6
    pattern = np.tile(np.arange(vocab_size), 10)
    inputs, targets = [], []
    for i in range(len(pattern) - seq_len - 1):
        inputs.append(pattern[i:i + seq_len])
        targets.append(pattern[i + 1:i + seq_len + 1])
    inputs, targets = np.array(inputs), np.array(targets)

    model = _make_model(seed=5, vocab_size=vocab_size, d_model=16, d_ff=32, max_seq_len=seq_len)
    trainer = Trainer(model, lr=5e-3, seed=5)
    trainer.train(inputs, targets, epochs=300)

    start_ids = np.array([[0, 1, 2, 3]])
    result = generate(model, start_ids, max_new_tokens=4, strategy="greedy")
    expected_continuation = [0, 1, 2, 3]
    assert list(result[0, 4:]) == expected_continuation
