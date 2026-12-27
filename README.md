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

This section builds the network up one piece at a time, from a single neuron to a full training loop. No previous knowledge of neural networks is needed.

### The Big Picture

The network takes a 28x28 pixel image of a handwritten digit and decides which digit it is. Each of the 784 pixels (28 x 28) is one input, and each of the 10 possible digits is one output.

```mermaid
flowchart LR
    A["Image<br>784 pixels"] --> B["Layer 1<br>128 neurons<br>+ ReLU"]
    B --> C["Layer 2<br>64 neurons<br>+ ReLU"]
    C --> D["Layer 3<br>10 scores"]
    D --> E["Softmax<br>10 probabilities"]
```

Inside are 109,386 adjustable numbers, which start out random. Training means repeating four steps until those numbers give good answers:

1. **Forward:** make a prediction.
2. **Loss:** measure how wrong it was.
3. **Backward:** work out how each number contributed to the error.
4. **Update:** nudge every number to make the error smaller.

### 1. Neurons, Weights And Biases

A neuron multiplies each input by a **weight**, adds the results together, then adds a **bias**:

```
z = x1*w1 + x2*w2 + ... + b
```

It works like a taxi fare: the input is the number of miles, the weight is the price per mile, and the bias is the flat fee added on the end.

- A **weight** sets how much an input matters. A negative weight counts against.
- The **bias** shifts the total up or down whatever the inputs are, making the neuron easier or harder to switch on.

A **dense layer** is a group of neurons that all look at the same inputs. A single matrix multiplication works out every neuron for a whole batch of images at once:

```python
z = x @ W + b    # (64 images, 784 pixels) @ (784, 128 neurons) -> (64, 128)
```

Code: [`nn/layers.py`](nn/layers.py)

### 2. Starting Weights: He And Xavier

The weights have to start random. If they were all equal, every neuron in a layer would learn exactly the same thing.

Their size matters too. If they are too big, the numbers grow at every layer until they blow up; too small, and they fade to nothing. Two standard rules keep them steady:

| Rule | Used with | Typical weight size |
|---|---|---|
| He | ReLU | `sqrt(2 / inputs)` |
| Xavier | Sigmoid and the output layer | `sqrt(2 / (inputs + outputs))` |

He weights are larger because ReLU turns about half of the values into 0, and the extra size makes up for it.

### 3. Activation Functions: ReLU And Sigmoid

After computing `z`, each neuron in the hidden layers (the ones between the input and the output) passes it through an **activation function**. Without one, stacking layers would be pointless: doubling a number and then tripling it is the same as multiplying by 6 once, so two layers would act like one. Activation functions add the bends that let a network learn complicated shapes.

- **ReLU** keeps positive numbers and turns negative numbers into 0, like a gate that is either open or shut.
- **Sigmoid** squashes any number to between 0 and 1, like a dimmer switch.

| z | ReLU | Sigmoid |
|---|---|---|
| -2 | 0 | 0.12 |
| 0 | 0 | 0.50 |
| 2 | 2 | 0.88 |

The **slope** of each function matters when the network learns. It says how much the output moves when `z` moves, and so how much of the learning signal gets back through:

- ReLU's slope is 1 when `z` is positive and 0 when it is negative.
- Sigmoid's slope is never above 0.25, so the signal shrinks at every sigmoid layer. This is the **vanishing gradient problem**.

Code: [`nn/activations.py`](nn/activations.py)

### 4. Softmax: Turning Scores Into Probabilities

The last layer gives 10 scores, one per digit. **Softmax** turns them into probabilities that add up to 1, and the highest one is the network's answer. With just three classes:

| | Class A | Class B | Class C |
|---|---|---|---|
| Score | 2.0 | 1.0 | 0.1 |
| Probability | 0.66 | 0.24 | 0.10 |

### 5. Loss: Measuring How Wrong It Was

The **loss** is a single number that says how bad a prediction was. **Cross-entropy** takes `-log` of the probability given to the correct answer:

| Probability given to the correct digit | Loss |
|---|---|
| 0.90 | 0.11 |
| 0.50 | 0.69 |
| 0.10 | 2.30 |
| 0.01 | 4.61 |

Being confidently wrong is punished heavily. An untrained network that gives all 10 digits an equal 0.10 should start at a loss of about 2.30, which is a useful check that everything is set up properly.

**Mean squared error** is also included for comparison. It squares the gap between each probability and the right answer (1 for the correct digit, 0 for the others).

Code: [`nn/losses.py`](nn/losses.py)

### 6. Backpropagation: Finding What To Change

A **gradient** answers one question: if this number went up slightly, how much would the loss change? Backpropagation finds the gradient of every weight and bias by starting at the loss and working backwards.

Here it is for a tiny network with one input, one ReLU neuron, one output neuron, no biases and a squared error loss:

```
x = 2,  w1 = 0.5,  w2 = 3,  target = 1

Forward
    z = x * w1  = 1
    a = ReLU(z) = 1
    y = a * w2  = 3
    loss = (y - target)^2 = 4

Backward
    dy  = 2 * (y - target)       = 4
    dw2 = dy * a                 = 4
    da  = dy * w2                = 12
    dz  = da * (slope of ReLU)   = 12 * 1 = 12
    dw1 = dz * x                 = 24
```

Here `dw1` is short for "how much the loss changes if `w1` goes up slightly". Each line takes the gradient from the step after it and multiplies by one local slope. This is the **chain rule**, and backpropagation is that one move repeated.

It also shows what happens when ReLU's gate is shut. If `z` were negative, its slope would be 0, so `dw1` would be 0 and the neuron would learn nothing from that example.

A dense layer does the same thing with matrices, in three lines:

```python
self.dW = self.x.T @ grad_z    # weights: multiply by the input
self.db = grad_z.sum(axis=0)   # biases: only added on, so nothing to multiply by
return grad_z @ self.W.T       # input: multiply by the weights, and pass it back
```

The first two lines are the gradients this layer needs for its own update. The third is handed to the layer before, which repeats the process.

To prove the calculus is right, the [tests](tests/test_gradients.py) nudge every parameter in a small network by a tiny amount, measure how the loss really changes, and check that backpropagation gives the same answer.

### 7. Gradient Descent: Making The Update

A positive gradient means raising a number makes the loss worse, so it should go down. A negative gradient means the opposite. Subtracting the gradient handles both:

```
weight = weight - learning_rate * gradient
```

The **learning rate** is the size of the step. Too small and training crawls; too large and it overshoots and can collapse completely.

In the example above, a learning rate of 0.01 gives `w1 = 0.5 - 0.01 * 24 = 0.26` and `w2 = 3 - 0.01 * 4 = 2.96`. Running it forward again, the loss falls from 4 to 0.29.

**Momentum** is an optional extra that carries over some of the previous step, like a ball rolling downhill. The results below do not use it.

Code: [`nn/optimiser.py`](nn/optimiser.py)

### 8. Putting It Together

One training step is all four stages in order:

```python
def train_step(self, x, y, optimiser):
    loss = self.loss.forward(self.forward(x), y)   # 1. forward, 2. loss
    self.backward()                                # 3. backward
    optimiser.step(self.parameters())              # 4. update
    return loss
```

Each step uses a **batch** of 64 images. One pass through all 50,000 training images is an **epoch**, which is about 780 updates.

The data is split into three parts, so the final score is a fair one:

| Set | Images | Used for |
|---|---|---|
| Training | 50,000 | Updating the weights |
| Validation | 10,000 | Choosing settings, such as the learning rate |
| Test | 10,000 | The final score only |

If a network does much better on its training images than on new ones, it has started memorising instead of learning. This is called **overfitting**.

Code: [`nn/network.py`](nn/network.py) and [`nn/data.py`](nn/data.py)

## Results

The final network has layers of 784, 128, 64 and 10 (109,386 parameters), with ReLU activations and cross-entropy loss. It was trained for 15 epochs with a learning rate of 0.1 and batches of 64.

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
