"""Loss functions: one number measuring how wrong the predictions are.

Labels are integers, for example [3, 0, 7]. Both losses average over the batch.
"""

import numpy as np

from .activations import softmax


class CrossEntropy:
    """Softmax followed by -log(probability given to the correct class).

    Takes raw scores (logits). Combining the two steps is numerically safer and
    makes the gradient very simple: predicted probabilities minus the true ones.
    """

    def forward(self, logits, labels):
        self.labels = labels
        self.probs = softmax(logits)
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return float(-log_probs[np.arange(len(labels)), labels].mean())

    def backward(self):
        grad = self.probs.copy()
        grad[np.arange(len(self.labels)), self.labels] -= 1.0
        return grad / len(self.labels)


class MeanSquaredError:
    """Squared distance from the one-hot label. Takes probabilities."""

    def forward(self, probs, labels):
        self.diff = probs.copy()
        self.diff[np.arange(len(labels)), labels] -= 1.0
        return float((self.diff**2).sum(axis=1).mean())

    def backward(self):
        return 2.0 * self.diff / len(self.diff)
