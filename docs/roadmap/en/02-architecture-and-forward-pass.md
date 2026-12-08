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

### Formula & Code Mapping
Standard Gaussian initialization (`np.random.randn`):

$$W^{(l)} \sim \mathcal{N}(0, 1) \in \mathbb{R}^{n_{l-1} \times n_l}, \qquad b^{(l)} \sim \mathcal{N}(0, 1) \in \mathbb{R}^{1 \times n_l}$$

- `self.sizes = sizes`
- `self.num_layers = len(sizes)`
- `self.weights`: list of 3 arrays `(n_{l-1}, n_l)`
- `self.biases`: list of 3 arrays `(1, n_l)`

> **Experiment Note:** Later on, you can compare convergence speed by scaling `weights` by $\frac{1}{\sqrt{n_{l-1}}}$ once the standard version works.

---

## 2. Phase 2 — Activation Function & Forward Pass

### A. Sigmoid & Its Derivative
1. `sigmoid(z)`:
   $$\sigma(Z) = \frac{1}{1 + e^{-Z}}$$
   *Numerical stability tip:* Use `np.clip(z, -500, 500)` before `np.exp(-z)` to prevent overflow warnings on extreme negative values.
2. `sigmoid_prime(z)`:
   $$\sigma'(Z) = \sigma(Z) \odot (1 - \sigma(Z))$$
   Where $\odot$ denotes element-wise multiplication (`*` in NumPy).

### B. Forward Pass (`Network.forward(X)`)
Let $X \in \mathbb{R}^{m \times 784}$ be a mini-batch of $m$ images:

1. Set initial activation:
   $$A^{(0)} = X \in \mathbb{R}^{m \times 784}$$
2. For each $(W^{(l)}, b^{(l)})$ across $l = 1, 2, 3$:
   $$Z^{(l)} = A^{(l-1)} W^{(l)} + b^{(l)} \in \mathbb{R}^{m \times n_l}$$
   $$A^{(l)} = \sigma\left(Z^{(l)}\right) \in \mathbb{R}^{m \times n_l}$$
   *(NumPy broadcasting automatically adds $b^{(l)}$ of shape `(1, n_l)` to every row of $A^{(l-1)} W^{(l)}$ of shape `(m, n_l)`).*
3. Store all intermediate values:
   - `zs = [Z^{(1)}, Z^{(2)}, Z^{(3)}]`
   - `activations = [A^{(0)}, A^{(1)}, A^{(2)}, A^{(3)}]`
   Both are required by Backpropagation in Phase 4.

---

## 3. Phase 1 & 2 Verification Checklist

Test `Network([784, 16, 16, 10])` with a dummy batch `X_dummy = np.random.randn(32, 784)`:

- [ ] `len(net.weights) == 3` and `len(net.biases) == 3`.
- [ ] `weights` shapes: `[(784, 16), (16, 16), (16, 10)]`.
- [ ] `biases` shapes: `[(1, 16), (1, 16), (1, 10)]`.
- [ ] `sigmoid(0.0) == 0.5` and `sigmoid_prime(0.0) == 0.25`.
- [ ] Output `activations[-1]` has shape `(32, 10)`.
- [ ] All values in `activations[-1]` lie strictly in `(0.0, 1.0)`.
- [ ] `len(activations) == 4` and `len(zs) == 3`.
