# Phase 1 & 2: Architecture & Forward Pass (`network.py`)

**Goal:** Understand weight/bias matrix representation for MLP `[784, 16, 16, 10]`, the Sigmoid activation function, and forward signal propagation from input to output.

---

## 1. Phase 1 — Parameter Initialization (`Network.__init__`)

For `sizes = [784, 16, 16, 10]`, there are 3 layer transitions ($l = 1, 2, 3$):

| Layer $l$ | Input Dim ($n_{l-1}$) | Output Dim ($n_l$) | Weight Shape $W^{(l)}$ | Bias Shape $b^{(l)}$ |
| :--- | :---: | :---: | :---: | :---: |
| 1 (Hidden 1) | 784 | 16 | `(784, 16)` | `(1, 16)` |
| 2 (Hidden 2) | 16 | 16 | `(16, 16)` | `(1, 16)` |
| 3 (Output) | 16 | 10 | `(16, 10)` | `(1, 10)` |

### Formula
$$W^{(l)} \sim \mathcal{N}(0, 1) \in \mathbb{R}^{n_{l-1} \times n_l}, \qquad b^{(l)} \sim \mathcal{N}(0, 1) \in \mathbb{R}^{1 \times n_l}$$

### Step-by-Step Implementation
```python
import numpy as np


class Network:
    def __init__(self, sizes):
        self.sizes = sizes
        self.num_layers = len(sizes)
        self.weights = [
            np.random.randn(n_in, n_out)
            for n_in, n_out in zip(sizes[:-1], sizes[1:])
        ]
        self.biases = [
            np.random.randn(1, n_out)
            for n_out in sizes[1:]
        ]
```
**Explanation:**
- `zip(sizes[:-1], sizes[1:])` pairs `(784, 16)`, `(16, 16)`, and `(16, 10)`.
- `np.random.randn(n_in, n_out)` samples from a standard normal distribution ($\mu=0, \sigma=1$).
- `biases` use shape `(1, n_out)` so NumPy broadcasts them across all `m` rows in a mini-batch `(m, n_out)`.

---

## 2. Phase 2 — Activation Function & Forward Pass

### A. Sigmoid & Its Derivative
$$\sigma(Z) = \frac{1}{1 + e^{-Z}}, \qquad \sigma'(Z) = \sigma(Z) \odot (1 - \sigma(Z))$$

```python
def sigmoid(z):
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    s = sigmoid(z)
    return s * (1.0 - s)
```
**Explanation:**
- `np.clip(z, -500.0, 500.0)` prevents `exp(-z)` from overflowing on extreme negative values.
- `sigmoid_prime` uses the identity $\sigma'(z) = \sigma(z)(1 - \sigma(z))$.

### B. Forward Pass (`Network.forward`)
For a mini-batch $X \in \mathbb{R}^{m \times 784}$:
$$A^{(0)} = X, \qquad Z^{(l)} = A^{(l-1)} W^{(l)} + b^{(l)}, \qquad A^{(l)} = \sigma\left(Z^{(l)}\right)$$

Add the following method to `Network`:
```python
    def forward(self, x):
        activation = x
        activations = [x]
        zs = []

        for w, b in zip(self.weights, self.biases):
            z = activation @ w + b
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)

        return activations, zs
```
**Explanation:**
- `@` performs matrix multiplication (`(m, n_in) @ (n_in, n_out) -> (m, n_out)`).
- `activations` stores `[A^(0), A^(1), A^(2), A^(3)]` (length 4) and `zs` stores `[Z^(1), Z^(2), Z^(3)]` (length 3). Both are needed for backpropagation.

---

## 3. Phase 1 & 2 Verification Checklist

```python
import numpy as np
from network import Network, sigmoid, sigmoid_prime

assert sigmoid(0.0) == 0.5
assert sigmoid_prime(0.0) == 0.25

net = Network([784, 16, 16, 10])
assert [w.shape for w in net.weights] == [(784, 16), (16, 16), (16, 10)]
assert [b.shape for b in net.biases] == [(1, 16), (1, 16), (1, 10)]

x_dummy = np.random.randn(32, 784)
activations, zs = net.forward(x_dummy)
assert len(activations) == 4 and len(zs) == 3
assert activations[-1].shape == (32, 10)
assert np.all((activations[-1] > 0.0) & (activations[-1] < 1.0))
print("Phase 1 & 2 passed!")
```

- [ ] All `assert` statements above pass without errors.
