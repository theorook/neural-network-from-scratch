"""Gradient descent."""

import numpy as np


class SGD:
    """Step each parameter against its gradient, with optional momentum.

    Plain:     parameter -= learning_rate * gradient
    Momentum:  velocity = momentum * velocity + gradient
               parameter -= learning_rate * velocity
    """

    def __init__(self, learning_rate=0.1, momentum=0.0):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocities = None

    def step(self, parameters):
        if self.velocities is None:
            self.velocities = [np.zeros_like(p) for p, _ in parameters]
        for (param, grad), velocity in zip(parameters, self.velocities):
            velocity *= self.momentum
            velocity += grad
            param -= self.learning_rate * velocity  # in place: updates the layer
