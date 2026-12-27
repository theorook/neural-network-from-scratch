"""The network: a list of layers, plus the training loop."""

import numpy as np

from .activations import ReLU, Sigmoid, Softmax
from .layers import Dense
from .losses import CrossEntropy, MeanSquaredError

ACTIVATIONS = {"relu": (ReLU, "he"), "sigmoid": (Sigmoid, "xavier")}


class NeuralNetwork:
    """A classifier such as NeuralNetwork([784, 128, 64, 10])."""

    def __init__(self, sizes, activation="relu", loss="cross_entropy", seed=0,
                 dtype=np.float32):
        rng = np.random.default_rng(seed)
        activation_class, init = ACTIVATIONS[activation]

        self.layers = []
        for n_in, n_out in zip(sizes[:-2], sizes[1:-1]):
            self.layers += [Dense(n_in, n_out, rng, init, dtype), activation_class()]
        self.layers.append(Dense(sizes[-2], sizes[-1], rng, "xavier", dtype))

        if loss == "cross_entropy":
            self.loss = CrossEntropy()  # applies softmax itself
        elif loss == "mse":
            self.layers.append(Softmax())
            self.loss = MeanSquaredError()
        else:
            raise ValueError(f"unknown loss: {loss}")

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self):
        """Backpropagation: the chain rule, applied from the last layer to the first."""
        grad = self.loss.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def parameters(self):
        return [pair for layer in self.layers for pair in layer.parameters()]

    def count_parameters(self):
        return sum(param.size for param, _ in self.parameters())

    def train_step(self, x, y, optimiser):
        """One update: predict, measure the error, find the gradients, step."""
        loss = self.loss.forward(self.forward(x), y)
        self.backward()
        optimiser.step(self.parameters())
        return loss

    def fit(self, x, y, x_val, y_val, optimiser, epochs=10, batch_size=64, seed=0,
            verbose=True):
        rng = np.random.default_rng(seed)
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch_size):
                batch = order[start:start + batch_size]
                self.train_step(x[batch], y[batch], optimiser)

            train_loss, train_acc = self.evaluate(x, y)
            val_loss, val_acc = self.evaluate(x_val, y_val)
            for key, value in zip(history, (train_loss, train_acc, val_loss, val_acc)):
                history[key].append(value)
            if verbose:
                print(f"epoch {epoch:2d}  train loss {train_loss:.4f}  "
                      f"val loss {val_loss:.4f}  val accuracy {val_acc:.2%}")
        return history

    def evaluate(self, x, y):
        """Return (loss, accuracy)."""
        output = self.forward(x)
        return self.loss.forward(output, y), float((output.argmax(axis=1) == y).mean())

    def predict(self, x):
        return self.forward(x).argmax(axis=1)
