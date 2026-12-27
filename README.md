# Neural Network From Scratch

This personal project builds on my interest in artificial intelligence/machine learning by creating a neural network from scratch, using only Python and NumPy to classify handwritten digits from 0 to 9. Instead of relying on a library such as TensorFlow or PyTorch, the layers, activation functions, loss functions, backpropagation and gradient descent are all implemented directly. The project allowed me to gain a deeper insight into how a neural network learns, as well as how choices such as the learning rate and activation function affect its performance.

The final network achieved **97.8% test accuracy** on the MNIST dataset after about 3 seconds of training on a laptop CPU. Given the same starting weights and data, it also matches an equivalent PyTorch model to within rounding error.

![Training curves](results/training_curves.png)

## Features

- Dense layers with He and Xavier weight initialisation
- ReLU, sigmoid and softmax activations
- Cross-entropy and mean squared error losses
- Backpropagation, checked against numerically measured gradients
- Mini-batch gradient descent with optional momentum
- Experiments on learning rate, activation, architecture and loss, each repeated with three random seeds
- A step-by-step comparison with PyTorch

## How It Works

Each layer has a `forward` method that computes its output and a `backward` method that applies the chain rule. `backward` receives the gradient of the loss with respect to the layer's output, stores the gradients of its own weights and biases, and returns the gradient with respect to its input. Backpropagation is then a loop over the layers in reverse.

For a dense layer:

| Step | Calculation |
|---|---|
| Forward | `z = x @ W + b` |
| Weight gradient | `dW = x.T @ dz` |
| Bias gradient | `db = sum of dz over the batch` |
| Gradient passed back | `dx = dz @ W.T` |
| Update | `W -= learning_rate * dW` |

| File | Contents |
|---|---|
| `nn/layers.py` | Dense layer |
| `nn/activations.py` | ReLU, sigmoid, softmax |
| `nn/losses.py` | Cross-entropy, mean squared error |
| `nn/optimiser.py` | Gradient descent |
| `nn/network.py` | The network and its training loop |
| `nn/data.py` | MNIST download and split |

## Results

The final network has layers of 784, 128, 64 and 10 (109,386 parameters), with ReLU activations and cross-entropy loss. It was trained for 15 epochs with a learning rate of 0.1 and batches of 64.

The 70,000 images are split into 50,000 for training, 10,000 for validation and 10,000 for testing. The test set is used only for the final score.

| Training accuracy | Validation accuracy | Test accuracy |
|---|---|---|
| 99.9% | 97.7% | **97.8%** |

The gap between training and validation accuracy shows some overfitting. The jump in loss at epoch 8 appears in both curves, so it is an unstable gradient step, not overfitting.

The most common mistakes are between digits with similar shapes, such as 4 and 9.

<p>
  <img src="results/confusion_matrix.png" alt="Confusion matrix" width="45%">
  <img src="results/worst_mistakes.png" alt="The ten most confident mistakes" width="53%">
</p>

## Experiments

Each result is the mean validation accuracy after 5 epochs over three random seeds, plus or minus one standard deviation. With three seeds, small differences should be read with caution.

### Learning Rate And Activation

![Learning rate and activation](results/learning_rates.png)

| Learning rate | ReLU | Sigmoid |
|---|---|---|
| 0.001 | 83.8% ± 0.8 | 23.1% ± 5.1 |
| 0.01 | 92.8% ± 0.4 | 73.6% ± 0.8 |
| 0.1 | **96.9% ± 0.2** | 91.5% ± 0.2 |
| 0.5 | 95.1% ± 2.8 | 95.4% ± 0.5 |
| 1.0 | 92.7% ± 3.2 | 96.5% ± 0.4 |
| 3.0 | 10.6% ± 1.0 | **97.0% ± 0.3** |

At a learning rate of 0.1, ReLU looks far better than sigmoid. Once each has its own best learning rate, they are level. Sigmoid's gradient is at most 0.25 per layer, so it needs larger steps. ReLU's gradients are not scaled down, so the same large steps make its training collapse to random guessing. Sigmoid's best rate is also the highest one tested, so its true optimum may be higher still.

### Architecture

ReLU, learning rate 0.1.

| Hidden layers | Parameters | Validation accuracy |
|---|---|---|
| None | 7,850 | 91.2% ± 0.1 |
| 32 | 25,450 | 95.1% ± 0.4 |
| 128 | 101,770 | 96.5% ± 0.2 |
| 512 | 407,050 | 96.6% ± 0.2 |
| 128, 64 | 109,386 | **96.9% ± 0.2** |
| 128, 128, 128, 128 | 151,306 | 96.3% ± 1.3 |

A single hidden layer of 32 neurons gives most of the improvement over a linear model. Beyond 128 neurons, extra width adds little: 512 neurons use four times the parameters for about 0.2 points. The four-layer network is less consistent between seeds.

### Loss Function

ReLU, layers of 784, 128, 64 and 10.

| Learning rate | Cross-entropy | Mean squared error |
|---|---|---|
| 0.01 | 92.8% ± 0.4 | 90.8% ± 0.4 |
| 0.1 | **96.9% ± 0.2** | 96.1% ± 0.2 |
| 0.5 | 95.1% ± 2.8 | **97.0% ± 0.1** |

Cross-entropy learns faster at low learning rates, but the two are level at their best rates.

## Comparison With PyTorch

Both models start from the same weights and see the same batches in the same order for 3 epochs (2,346 updates).

| Precision | Largest difference in loss | Test accuracy, NumPy | Test accuracy, PyTorch | Seconds per epoch, NumPy | Seconds per epoch, PyTorch |
|---|---|---|---|---|---|
| 64-bit | 4.4e-16 | 96.52% | 96.52% | 0.25 | 0.29 |
| 32-bit | 0.015 | 96.57% | 96.50% | 0.13 | 0.18 |

In 64-bit precision the two give the same prediction for all 10,000 test images. In 32-bit precision, rounding errors are larger and eventually push the models onto slightly different paths, but the accuracy is almost the same.

NumPy is slightly faster here because the network is small and runs on a CPU, where PyTorch's overhead per step is a noticeable share of the time. PyTorch would pull ahead with larger models or a GPU. Timings are from one run on an Apple silicon Mac.

## How To Run It

Requires Python 3.12 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python train.py             # train the final network (downloads MNIST, 11 MB)
python experiments.py       # run every experiment
python compare_pytorch.py   # compare with PyTorch
python -m pytest            # run the tests
```

## Limitations And Next Steps

- Flattening each image discards which pixels are next to each other. A convolutional network would use that information and usually scores above 99% on MNIST.
- There is no regularisation. Weight decay or dropout could reduce the overfitting.
- The learning rate is fixed. Lowering it during training should smooth out the late jumps in loss.
