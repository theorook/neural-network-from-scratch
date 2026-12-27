"""Download and prepare MNIST: 70,000 handwritten digits, 28x28 pixels each."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
PATH = Path(__file__).resolve().parent.parent / "data" / "mnist.npz"


def load_mnist(dtype=np.float32, seed=0):
    """Return (train, validation, test), each a pair of (images, labels).

    The split is 50,000 / 10,000 / 10,000. Settings are chosen on the validation
    set, so the test set stays unseen until the final measurement.
    """
    if not PATH.exists():
        print("Downloading MNIST (11 MB)...")
        PATH.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise RuntimeError("MNIST download is corrupt: checksum mismatch")
        PATH.write_bytes(content)

    with np.load(PATH, allow_pickle=False) as file:
        x, y = _prepare(file["x_train"], file["y_train"], dtype)
        test = _prepare(file["x_test"], file["y_test"], dtype)

    order = np.random.default_rng(seed).permutation(len(x))
    train, val = order[:50_000], order[50_000:]
    return (x[train], y[train]), (x[val], y[val]), test


def _prepare(images, labels, dtype):
    """Flatten each image to 784 numbers and scale pixels from 0-255 to 0-1."""
    return images.reshape(len(images), -1).astype(dtype) / 255, labels.astype(np.int64)
