"""Train the final network on MNIST and save its results to results/."""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nn import SGD, NeuralNetwork, load_mnist

RESULTS = Path(__file__).parent / "results"
SIZES = [784, 128, 64, 10]
LEARNING_RATE = 0.1
EPOCHS = 15
BATCH_SIZE = 64


def plot_history(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        ax.plot(epochs, history[f"train_{metric}"], label="Training")
        ax.plot(epochs, history[f"val_{metric}"], label="Validation")
        ax.set(title=title, xlabel="Epoch", ylabel=title)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "training_curves.png", dpi=150)


def plot_confusion_matrix(labels, predictions):
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (labels, predictions), 1)
    # Colour by mistakes only, or the diagonal would drown them out.
    mistakes = matrix.copy()
    np.fill_diagonal(mistakes, 0)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.imshow(mistakes, cmap="Reds")
    for i, j in np.ndindex(matrix.shape):
        ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=8,
                color="white" if mistakes[i, j] > mistakes.max() * 0.6 else "black")
    ax.set(title="Test set confusion matrix (mistakes shaded)", xlabel="Predicted digit",
           ylabel="Actual digit", xticks=range(10), yticks=range(10))
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=150)


def plot_worst_mistakes(images, labels, probs):
    """Show the wrong answers the network was most confident about."""
    predictions = probs.argmax(axis=1)
    wrong = np.flatnonzero(predictions != labels)
    worst = wrong[np.argsort(-probs[wrong, predictions[wrong]])][:10]

    fig, axes = plt.subplots(2, 5, figsize=(9, 4.2))
    for ax, i in zip(axes.flat, worst):
        ax.imshow(images[i].reshape(28, 28), cmap="gray_r")
        ax.set_title(f"said {predictions[i]}, actually {labels[i]}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "worst_mistakes.png", dpi=150)


def main():
    RESULTS.mkdir(exist_ok=True)
    (x, y), (x_val, y_val), (x_test, y_test) = load_mnist()

    network = NeuralNetwork(SIZES)
    print(f"Network {SIZES}: {network.count_parameters():,} parameters")

    start = time.perf_counter()
    history = network.fit(x, y, x_val, y_val, SGD(LEARNING_RATE), EPOCHS, BATCH_SIZE)
    seconds = time.perf_counter() - start

    test_loss, test_acc = network.evaluate(x_test, y_test)
    probs = network.loss.probs
    print(f"Test accuracy {test_acc:.2%}, test loss {test_loss:.4f}, {seconds:.0f}s")

    plot_history(history)
    plot_confusion_matrix(y_test, probs.argmax(axis=1))
    plot_worst_mistakes(x_test, y_test, probs)
    summary = {"sizes": SIZES, "parameters": network.count_parameters(),
               "learning_rate": LEARNING_RATE, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
               "test_accuracy": test_acc, "test_loss": test_loss, "history": history}
    (RESULTS / "training.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
