import numpy as np

from nn import SGD, NeuralNetwork
from nn.activations import Sigmoid, softmax
from nn.losses import CrossEntropy


def test_softmax_sums_to_one_and_survives_huge_scores():
    p = softmax(np.array([[1000.0, 0.0, -1000.0], [1.0, 1.0, 1.0]]))
    np.testing.assert_allclose(p, [[1, 0, 0], [1 / 3, 1 / 3, 1 / 3]])


def test_sigmoid_survives_huge_scores():
    np.testing.assert_allclose(
        Sigmoid().forward(np.array([-1000.0, 0.0, 1000.0])), [0, 0.5, 1], atol=1e-12)


def test_cross_entropy_of_a_uniform_guess_is_log_of_class_count():
    loss = CrossEntropy().forward(np.zeros((3, 10)), np.array([1, 5, 9]))
    np.testing.assert_allclose(loss, np.log(10))


def test_momentum_accumulates():
    param, grad = np.array([1.0]), np.array([1.0])
    optimiser = SGD(learning_rate=0.1, momentum=0.5)
    optimiser.step([(param, grad)])  # velocity 1.0
    optimiser.step([(param, grad)])  # velocity 1.5
    np.testing.assert_allclose(param, 1.0 - 0.1 - 0.15)


def test_hidden_layer_learns_xor():
    """XOR is not linearly separable, so only a working hidden layer can solve it."""
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([0, 1, 1, 0])
    network = NeuralNetwork([2, 16, 2], dtype=np.float64)
    optimiser = SGD(learning_rate=0.5)
    for _ in range(1000):
        network.train_step(x, y, optimiser)
    assert (network.predict(x) == y).all()
