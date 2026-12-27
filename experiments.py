"""Compare learning rates, activations, architectures and losses.

Every setting is trained with three random seeds, so real differences can be told
apart from luck. Scores are on the validation set; the test set is never used here.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nn import SGD, NeuralNetwork, load_mnist

RESULTS = Path(__file__).parent / "results"
SEEDS = (0, 1, 2)
EPOCHS = 5
LEARNING_RATES = (0.001, 0.01, 0.1, 0.5, 1.0, 3.0)
ARCHITECTURES = ([784, 10], [784, 32, 10], [784, 128, 10], [784, 512, 10],
                 [784, 128, 64, 10], [784, 128, 128, 128, 128, 10])


def run(data, sizes=(784, 128, 64, 10), activation="relu", loss="cross_entropy",
        learning_rate=0.1):
    (x, y), (x_val, y_val), _ = data
    scores = []
    for seed in SEEDS:
        network = NeuralNetwork(sizes, activation, loss, seed)
        history = network.fit(x, y, x_val, y_val, SGD(learning_rate), EPOCHS, seed=seed,
                              verbose=False)
        scores.append(history["val_acc"][-1])
    result = {"sizes": list(sizes), "activation": activation, "loss": loss,
              "learning_rate": learning_rate, "parameters": network.count_parameters(),
              "mean": float(np.mean(scores)), "std": float(np.std(scores, ddof=1)),
              "scores": scores}
    print(f"{activation:8s} {loss:14s} lr={learning_rate:<6} {str(list(sizes)):32s} "
          f"{result['mean']:.2%} +/- {result['std']:.2%}", flush=True)
    return result


def plot_learning_rates(results):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for activation in ("relu", "sigmoid"):
        rows = [r for r in results if r["activation"] == activation]
        ax.errorbar([r["learning_rate"] for r in rows], [r["mean"] * 100 for r in rows],
                    yerr=[r["std"] * 100 for r in rows], marker="o", capsize=3,
                    label=activation)
    ax.set(xscale="log", xlabel="Learning rate (log scale)",
           ylabel="Validation accuracy (%)",
           title=f"Learning rate and activation, {EPOCHS} epochs")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "learning_rates.png", dpi=150)


def main():
    RESULTS.mkdir(exist_ok=True)
    data = load_mnist()

    # Activations are compared across every learning rate, because each one has its
    # own best rate and a single shared rate would be unfair to one of them.
    learning_rates = [run(data, activation=a, learning_rate=lr)
                      for a in ("relu", "sigmoid") for lr in LEARNING_RATES]
    plot_learning_rates(learning_rates)

    architectures = [run(data, sizes=sizes) for sizes in ARCHITECTURES]
    losses = [run(data, loss=loss, learning_rate=lr)
              for loss in ("cross_entropy", "mse") for lr in (0.01, 0.1, 0.5)]

    (RESULTS / "experiments.json").write_text(json.dumps(
        {"learning_rates": learning_rates, "architectures": architectures,
         "losses": losses}, indent=2))


if __name__ == "__main__":
    main()
