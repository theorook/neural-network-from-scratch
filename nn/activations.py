"""Activation functions. Without them, stacked layers collapse into one linear layer."""

import numpy as np


class ReLU:
    """max(0, z). The gradient is 1 where z > 0 and 0 elsewhere."""

    def forward(self, z):
        self.mask = z > 0
        return z * self.mask

    def backward(self, grad_a):
        return grad_a * self.mask

    def parameters(self):
        return []


class Sigmoid:
    """1 / (1 + e^-z), squashing any number into (0, 1).

    The gradient a(1 - a) is never above 0.25, so it shrinks at every sigmoid
    layer it passes back through. This is the vanishing gradient problem.
    """

    def forward(self, z):
        # Clipping avoids overflow in exp; sigmoid is already flat out there.
        self.a = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
        return self.a

    def backward(self, grad_a):
        return grad_a * self.a * (1.0 - self.a)

    def parameters(self):
        return []


def softmax(z):
    """Turn each row of scores into probabilities that sum to 1."""
    # Subtracting the row maximum leaves the answer unchanged but avoids overflow.
    exp = np.exp(z - z.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


class Softmax:
    """Softmax as a layer, for losses that expect probabilities.

    Each output depends on every input in its row, so the derivative is a matrix:
        dp_i/dz_j = p_i * (1[i == j] - p_j)
    Multiplying the incoming gradient by that matrix simplifies to the line below.
    """

    def forward(self, z):
        self.p = softmax(z)
        return self.p

    def backward(self, grad_p):
        return self.p * (grad_p - (grad_p * self.p).sum(axis=1, keepdims=True))

    def parameters(self):
        return []
