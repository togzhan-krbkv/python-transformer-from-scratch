"""Text generation: greedy decoding, temperature sampling, and top-k
sampling, plus the autoregressive loop that drives a trained model with
any of the three.
"""

import numpy as np

from transformer.attention import softmax


def greedy_decode(logits):
    """Pick the highest-probability token at each row.

    Args:
        logits: array of shape (batch, vocab_size)

    Returns:
        Integer array of shape (batch,)
    """
    return np.argmax(logits, axis=-1)


def temperature_sample(logits, temperature, rng):
    """Sample from the temperature-scaled softmax distribution.

    Dividing logits by temperature before softmax flattens the
    distribution as temperature rises above 1 (more random output) and
    sharpens it as temperature falls toward 0 (closer to greedy).

    Args:
        logits: array of shape (batch, vocab_size)
        temperature: positive float
        rng: numpy random Generator used for sampling

    Returns:
        Integer array of shape (batch,)
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    probs = softmax(logits / temperature, axis=-1)
    return _sample_from_probs(probs, rng)


def top_k_sample(logits, k, temperature, rng):
    """Restrict sampling to the k highest-probability tokens, then sample.

    Zeroing out every probability outside the top k, and renormalizing
    the remainder via softmax, keeps generation from ever choosing an
    implausible low-probability token while still allowing randomness
    among the plausible ones.

    Args:
        logits: array of shape (batch, vocab_size)
        k: number of top logits to keep, per row
        temperature: positive float, applied before the top-k cutoff
        rng: numpy random Generator used for sampling

    Returns:
        Integer array of shape (batch,)
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    vocab_size = logits.shape[-1]
    k = min(k, vocab_size)

    scaled = logits / temperature
    kth_largest = np.sort(scaled, axis=-1)[:, -k][:, None]
    masked = np.where(scaled >= kth_largest, scaled, -np.inf)
    probs = softmax(masked, axis=-1)
    return _sample_from_probs(probs, rng)


def _sample_from_probs(probs, rng):
    """Sample one index per row from a (batch, vocab_size) probability array."""
    batch = probs.shape[0]
    return np.array([rng.choice(probs.shape[-1], p=probs[i]) for i in range(batch)])


def generate(model, start_ids, max_new_tokens, strategy="greedy", temperature=1.0, top_k=None, seed=None):
    """Autoregressively extend start_ids by max_new_tokens tokens.

    At each step, only the last model.max_seq_len tokens of the sequence
    so far are fed back in as context, since the model was never trained
    on, and has no positional encoding for, longer sequences.

    Args:
        model: a trained Model instance
        start_ids: integer array of shape (batch, seq_len), the prompt
        max_new_tokens: number of tokens to generate
        strategy: "greedy", "temperature", or "top_k"
        temperature: used by "temperature" and "top_k"
        top_k: number of candidates kept by "top_k"
        seed: seed for the sampling Generator; ignored by "greedy",
            which is already deterministic

    Returns:
        Integer array of shape (batch, seq_len + max_new_tokens)
    """
    if strategy not in ("greedy", "temperature", "top_k"):
        raise ValueError(f"unknown strategy: {strategy}")
    if strategy == "top_k" and top_k is None:
        raise ValueError("top_k strategy requires top_k to be set")

    rng = np.random.default_rng(seed)
    ids = start_ids.copy()

    for _ in range(max_new_tokens):
        context = ids[:, -model.max_seq_len:]
        logits = model.forward(context)
        last_logits = logits[:, -1, :]

        if strategy == "greedy":
            next_ids = greedy_decode(last_logits)
        elif strategy == "temperature":
            next_ids = temperature_sample(last_logits, temperature, rng)
        else:
            next_ids = top_k_sample(last_logits, top_k, temperature, rng)

        ids = np.concatenate([ids, next_ids[:, None]], axis=1)

    return ids
