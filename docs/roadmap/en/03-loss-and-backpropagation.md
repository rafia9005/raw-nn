# Phase 3 & 4: Loss, Backpropagation & Mini-Batch SGD (`network.py`)

**Goal:** Understand how to measure prediction error (Quadratic Cost), propagate error gradients backward from output to input using the chain rule, and update weights with SGD.

---

## 1. Phase 3 — Quadratic Cost (MSE)

For a mini-batch of size $m$, output predictions $A^{(L)} \in \mathbb{R}^{m \times 10}$, and one-hot targets $Y \in \mathbb{R}^{m \times 10}$:

1. `Network.compute_loss(y_pred, y_true)`:
   $$C = \frac{1}{2m} \sum_{i=1}^{m} \sum_{k=1}^{10} \left(A^{(L)}_{ik} - Y_{ik}\right)^2$$
   The $\frac{1}{2}$ factor cancels out the factor of $2$ from the quadratic derivative.

2. `Network.cost_derivative(output_activations, y_true)`:
   $$\frac{\partial C}{\partial A^{(L)}} = \frac{1}{m} \left(A^{(L)} - Y\right) \in \mathbb{R}^{m \times 10}$$

---

## 2. Phase 4 — Backpropagation (`Network.backward(X, Y)`)

Backpropagation computes $\nabla_{W^{(l)}} C$ and $\nabla_{b^{(l)}} C$ for all layers $l \in \{1, 2, 3\}$ in a single backward pass.

### Step 1: Forward Pass
Call `activations, zs = self.forward(X)`.

### Step 2: Output Layer Error ($l = L = 3$)
$$\delta^{(L)} = \frac{\partial C}{\partial Z^{(L)}} = \frac{\partial C}{\partial A^{(L)}} \odot \sigma'\left(Z^{(L)}\right) \in \mathbb{R}^{m \times 10}$$

Gradients for the final layer weights and biases:
$$\nabla_{W^{(L)}} C = \left(A^{(L-1)}\right)^T \delta^{(L)} \in \mathbb{R}^{n_{L-1} \times n_L}$$
$$\nabla_{b^{(L)}} C = \sum_{i=1}^{m} \delta^{(L)}_{i,:} \in \mathbb{R}^{1 \times n_L} \quad \Big(\text{NumPy: } \texttt{np.sum(delta, axis=0, keepdims=True)}\Big)$$

### Step 3: Propagate Error to Hidden Layers ($l = 2, 1$)
Moving backward through each hidden layer $l$:
$$\delta^{(l)} = \left(\delta^{(l+1)} \left(W^{(l+1)}\right)^T\right) \odot \sigma'\left(Z^{(l)}\right) \in \mathbb{R}^{m \times n_l}$$

Dimension check:
- $\delta^{(l+1)}$: `(m, n_{l+1})`
- $(W^{(l+1)})^T$: `(n_{l+1}, n_l)`
- Dot product result: `(m, n_l)` — matches $\sigma'(Z^{(l)})$ of shape `(m, n_l)`.

Gradients for layer $l$:
$$\nabla_{W^{(l)}} C = \left(A^{(l-1)}\right)^T \delta^{(l)} \in \mathbb{R}^{n_{l-1} \times n_l}$$
$$\nabla_{b^{(l)}} C = \sum_{i=1}^{m} \delta^{(l)}_{i,:} \in \mathbb{R}^{1 \times n_l}$$

`backward(X, Y)` returns `(nabla_w, nabla_b)`.

---

## 3. Mini-Batch SGD Update (`Network.update_mini_batch(X_batch, y_batch, lr)`)

Because $\frac{1}{m}$ is already included in $\frac{\partial C}{\partial A^{(L)}}$, the parameter update rule is:

$$W^{(l)} \leftarrow W^{(l)} - \eta \, \nabla_{W^{(l)}} C$$
$$b^{(l)} \leftarrow b^{(l)} - \eta \, \nabla_{b^{(l)}} C$$

where $\eta$ is `lr` (learning rate).

---

## 4. Phase 3 & 4 Verification Checklist (Must Pass Before Full Training)

### A. Shape Check
- [ ] `compute_loss(y, y) == 0.0` and is always $\ge 0$.
- [ ] Every `nabla_w[l].shape == net.weights[l].shape`.
- [ ] Every `nabla_b[l].shape == net.biases[l].shape`.

### B. Numerical Gradient Check (Finite Difference)
Take a small batch (`m = 4`), pick a few random indices `(l, i, j)` in `weights`, and compare the analytical gradient from `backward` against the numerical gradient ($\epsilon = 10^{-5}$):

$$\text{grad}_{\text{num}} = \frac{C(W^{(l)}_{ij} + \epsilon) - C(W^{(l)}_{ij} - \epsilon)}{2\epsilon}$$

- [ ] Relative error $\frac{|\text{grad}_{\text{backprop}} - \text{grad}_{\text{num}}|}{\max(|\text{grad}_{\text{backprop}}|, |\text{grad}_{\text{num}}|, 10^{-8})} < 10^{-7}$.

### C. Overfit Sanity Check
- [ ] Take only **10 samples** from `X_train`. Run `update_mini_batch` for 500 iterations with `lr = 3.0`. Loss must drop sharply toward `0.0` and accuracy on those 10 samples must reach `100%`.
