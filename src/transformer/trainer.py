"""Training loop: mini-batches a fixed set of sequences, runs forward and
backward through the model, applies Adam updates, and tracks the loss.
"""

import numpy as np

from transformer.attention import softmax
from transformer.optimizer import Adam


def softmax_cross_entropy(logits, targets):
    """Combined softmax and cross-entropy loss, forward and backward.

    Combining the two lets the backward pass use the well known
    simplified gradient, probs - one_hot(targets), instead of chaining a
    separate cross-entropy backward through the softmax Jacobian.

    Args:
        logits: array of shape (batch, seq_len, vocab_size)
        targets: integer array of shape (batch, seq_len)

    Returns:
        loss: scalar, mean negative log likelihood over every position
        d_logits: array of shape (batch, seq_len, vocab_size)
    """
    batch, seq_len, vocab_size = logits.shape
    probs = softmax(logits, axis=-1)

    flat_probs = probs.reshape(-1, vocab_size)
    flat_targets = targets.reshape(-1)
    n = flat_targets.shape[0]
    rows = np.arange(n)

    correct_class_probs = flat_probs[rows, flat_targets]
    loss = -np.mean(np.log(correct_class_probs + 1e-12))

    one_hot = np.zeros_like(flat_probs)
    one_hot[rows, flat_targets] = 1.0
    d_logits = (flat_probs - one_hot) / n

    return loss, d_logits.reshape(batch, seq_len, vocab_size)


class Trainer:
    """Mini-batch training loop with Adam, for a fixed set of training sequences."""

    def __init__(self, model, lr=1e-3, seed=None):
        self.model = model
        self.optimizer = Adam(lr=lr)
        self.rng = np.random.default_rng(seed)
        self.loss_history = []

    def train_step(self, inputs, targets):
        """One forward, backward, and optimizer update on a single batch.

        Args:
            inputs: integer array of shape (batch, seq_len)
            targets: integer array of shape (batch, seq_len), the
                next-token id at every position

        Returns:
            loss: scalar loss for this batch
        """
        logits = self.model.forward(inputs)
        loss, d_logits = softmax_cross_entropy(logits, targets)
        self.model.backward(d_logits)
        self.optimizer.step(self.model.parameters())
        self.loss_history.append(loss)
        return loss

    def train(self, inputs, targets, epochs, batch_size=None, verbose=False):
        """Train over a fixed dataset for a number of epochs.

        If batch_size is None, every example is used in a single batch
        per epoch, which is what the small synthetic overfit task in
        this milestone uses. Examples are reshuffled at the start of
        each epoch.

        Args:
            inputs: integer array of shape (num_examples, seq_len)
            targets: integer array of shape (num_examples, seq_len)
            epochs: number of passes over the dataset
            batch_size: examples per mini-batch; defaults to the full
                dataset
            verbose: if True, prints the average loss after each epoch

        Returns:
            The per-step loss history accumulated so far.
        """
        num_examples = inputs.shape[0]
        if batch_size is None:
            batch_size = num_examples

        for epoch in range(epochs):
            permutation = self.rng.permutation(num_examples)
            epoch_loss_total = 0.0
            num_batches = 0

            for start in range(0, num_examples, batch_size):
                batch_idx = permutation[start:start + batch_size]
                loss = self.train_step(inputs[batch_idx], targets[batch_idx])
                epoch_loss_total += loss
                num_batches += 1

            if verbose:
                average_loss = epoch_loss_total / num_batches
                print(f"epoch {epoch} loss {average_loss:.4f}")

        return self.loss_history
