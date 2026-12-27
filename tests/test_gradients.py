"""Check backpropagation against gradients measured numerically.

Nudging one parameter up and down by a tiny amount and watching the loss gives its
slope directly from the definition of a derivative, with no chain rule involved.
If backpropagation agrees for every parameter, the calculus is right.
"""

import numpy as np
import pytest

from nn import NeuralNetwork
from nn.activations import Softmax
from nn.losses import CrossEntropy


@pytest.mark.parametrize("activation", ["relu", "sigmoid"])
@pytest.mark.parametrize("loss", ["cross_entropy", "mse"])
def test_backpropagation_matches_numerical_gradient(activation, loss):
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(8, 6)), rng.integers(0, 4, size=8)
    network = NeuralNetwork([6, 7, 5, 4], activation, loss, dtype=np.float64)

    network.loss.forward(network.forward(x), y)
    network.backward()

    eps = 1e-6
    for param, grad in network.parameters():
        numerical = np.zeros_like(param)
        for i in np.ndindex(param.shape):
            original = param[i]
            param[i] = original + eps
            loss_up = network.loss.forward(network.forward(x), y)
            param[i] = original - eps
            loss_down = network.loss.forward(network.forward(x), y)
            param[i] = original
            numerical[i] = (loss_up - loss_down) / (2 * eps)
        np.testing.assert_allclose(grad, numerical, atol=1e-8)


def test_cross_entropy_shortcut_matches_full_chain_rule():
    rng = np.random.default_rng(2)
    logits, y = rng.normal(size=(5, 4)), np.array([0, 1, 2, 3, 0])

    loss = CrossEntropy()
    loss.forward(logits, y)

    layer = Softmax()
    probs = layer.forward(logits)
    grad_probs = np.zeros_like(probs)
    grad_probs[np.arange(5), y] = -1 / probs[np.arange(5), y] / 5
    np.testing.assert_allclose(loss.backward(), layer.backward(grad_probs))
