"""Check the NumPy network against an equivalent PyTorch model.

1. Correctness: both start from the same weights and see the same batches in the same
   order, in 64-bit precision. If the maths is right, they should stay in step.
2. Speed: both train in 32-bit precision, on the CPU.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from nn import SGD, NeuralNetwork, load_mnist

RESULTS = Path(__file__).parent / "results"
SIZES = [784, 128, 64, 10]
LEARNING_RATE = 0.1
BATCH_SIZE = 64
EPOCHS = 3


def torch_copy(network):
    """Build the same model in PyTorch, starting from the NumPy network's weights."""
    modules = []
    for n_in, n_out in zip(SIZES[:-1], SIZES[1:]):
        modules += [torch.nn.Linear(n_in, n_out), torch.nn.ReLU()]
    model = torch.nn.Sequential(*modules[:-1])

    dense = [layer for layer in network.layers if hasattr(layer, "W")]
    linear = [module for module in model if isinstance(module, torch.nn.Linear)]
    for ours, theirs in zip(dense, linear):
        # PyTorch stores weights as (n_out, n_in), the transpose of ours.
        theirs.weight = torch.nn.Parameter(torch.tensor(ours.W.T.copy()))
        theirs.bias = torch.nn.Parameter(torch.tensor(ours.b.copy()))
    return model


def batches(n):
    rng = np.random.default_rng(0)
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for start in range(0, n, BATCH_SIZE):
            yield order[start:start + BATCH_SIZE]


def compare(dtype):
    (x, y), _, (x_test, y_test) = load_mnist(dtype)
    network = NeuralNetwork(SIZES, dtype=dtype)
    model = torch_copy(network)

    optimiser = SGD(LEARNING_RATE)
    start = time.perf_counter()
    our_losses = [network.train_step(x[b], y[b], optimiser) for b in batches(len(x))]
    our_seconds = time.perf_counter() - start

    tx, ty = torch.from_numpy(x), torch.from_numpy(y)
    torch_optimiser = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    loss_function = torch.nn.CrossEntropyLoss()
    torch_losses = []
    start = time.perf_counter()
    for b in batches(len(x)):
        b = torch.from_numpy(b)
        torch_optimiser.zero_grad()
        loss = loss_function(model(tx[b]), ty[b])
        loss.backward()
        torch_optimiser.step()
        torch_losses.append(loss.item())
    torch_seconds = time.perf_counter() - start

    with torch.no_grad():
        torch_predictions = model(torch.from_numpy(x_test)).argmax(dim=1).numpy()
    predictions = network.predict(x_test)
    return {
        "steps": len(our_losses),
        "largest_loss_difference": float(np.abs(np.subtract(our_losses, torch_losses)).max()),
        "numpy_test_accuracy": float((predictions == y_test).mean()),
        "pytorch_test_accuracy": float((torch_predictions == y_test).mean()),
        "predictions_that_differ": int((predictions != torch_predictions).sum()),
        "numpy_seconds_per_epoch": our_seconds / EPOCHS,
        "pytorch_seconds_per_epoch": torch_seconds / EPOCHS,
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    results = {"float64": compare(np.float64), "float32": compare(np.float32)}
    text = json.dumps(results, indent=2)
    print(text)
    (RESULTS / "pytorch_comparison.json").write_text(text)


if __name__ == "__main__":
    main()
