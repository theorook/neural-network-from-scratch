"""A neural network library written with NumPy only."""

from .data import load_mnist
from .network import NeuralNetwork
from .optimiser import SGD

__all__ = ["NeuralNetwork", "SGD", "load_mnist"]
