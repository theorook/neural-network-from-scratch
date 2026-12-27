"""The dense (fully connected) layer: every input connects to every neuron."""

import numpy as np


class Dense:
    """A layer of neurons computing z = xW + b.

    Shapes, for a batch of N examples:
        x: (N, n_in)    W: (n_in, n_out)    b: (n_out,)    z: (N, n_out)

    Column j of W holds the weights of neuron j, and b[j] is its bias.
    """

    def __init__(self, n_in, n_out, rng, init="he", dtype=np.float32):
        # Random weights break the symmetry between neurons: if they all started
        # equal they would receive equal gradients and stay identical forever.
        # The scale keeps the signal from growing or shrinking layer by layer.
        if init == "he":  # suits ReLU, which zeroes about half its inputs
            std = np.sqrt(2.0 / n_in)
        elif init == "xavier":  # suits sigmoid and softmax
            std = np.sqrt(2.0 / (n_in + n_out))
        else:
            raise ValueError(f"unknown init: {init}")

        self.W = rng.normal(0.0, std, size=(n_in, n_out)).astype(dtype)
        self.b = np.zeros(n_out, dtype=dtype)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x  # backward needs this
        return x @ self.W + self.b

    def backward(self, grad_z):
        """Take dL/dz, store dL/dW and dL/db, and return dL/dx."""
        self.dW = self.x.T @ grad_z
        self.db = grad_z.sum(axis=0)
        return grad_z @ self.W.T

    def parameters(self):
        """Pairs of (parameter, gradient) for the optimiser."""
        return [(self.W, self.dW), (self.b, self.db)]
