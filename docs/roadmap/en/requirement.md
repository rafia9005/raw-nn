# Math Prerequisites (`requirement.md`)

You **do not** need to master all university-level mathematics before writing code. Focus on the topics below as you reach the corresponding phases.

---

## 1. Linear Algebra (Matrix Operations Foundation)
*Used from Phase 1, 2, 4, through Transformers (Phase 9).*

- **Vectors & Matrices:** Representing data as 2D grids of shape `(rows, cols)` — e.g., an image batch of shape `(32, 784)`.
- **Matrix Multiplication:** Dimension rule $(m \times k) \cdot (k \times n) \to (m \times n)$ (`A @ W` in NumPy).
- **Transpose ($M^T$):** Swapping rows and columns `(m, n) -> (n, m)`. Essential for matching shapes during backpropagation (`A.T @ delta` and `delta @ W.T`).
- **Hadamard Product ($\odot$):** Element-wise multiplication (`*` in NumPy), distinct from matrix multiplication (`@`). Used when multiplying error signals by activation derivatives.
- **Broadcasting:** Understanding how a bias vector of shape `(1, n)` is added to every row of an `(m, n)` matrix.

---

## 2. Differential Calculus (Core of Learning / Training)
*Used in Phase 2, 3, 4, and 7.*

- **Derivatives:** Measuring how sensitive an output is to a tiny change in an input.
- **Activation Derivatives:** Specifically the Sigmoid derivative $\sigma'(z) = \sigma(z)(1 - \sigma(z))$.
- **Partial Derivatives ($\frac{\partial C}{\partial W}$):** Measuring how one weight affects total loss while holding other weights constant.
- **Chain Rule:** The core engine behind Backpropagation for passing error backward from output to earlier layers:
  $$\frac{\partial C}{\partial Z^{(l)}} = \frac{\partial C}{\partial A^{(l)}} \cdot \frac{\partial A^{(l)}}{\partial Z^{(l)}}$$
- **Gradients & Gradient Descent:** Understanding why stepping in the negative gradient direction ($W \leftarrow W - \eta \nabla_W C$) minimizes loss.
- **Finite Difference Approximation:** $\frac{f(x+\epsilon) - f(x-\epsilon)}{2\epsilon}$ for verifying analytical backpropagation gradients (*Numerical Gradient Check*).

---

## 3. Probability, Logarithms & Basic Statistics
*Used in Phase 1, 5, and Phases 7–11 (toward AI Chat).*

- **Normal / Gaussian Distribution ($\mathcal{N}(0, 1)$):** Used for random weight and bias initialization (`np.random.randn`).
- **Mean & Normalization:** Scaling inputs to `[0, 1]` and averaging loss across a mini-batch.
- **Exponentials & Logarithms ($\ln$):** Used in Sigmoid, Softmax, and Cross-Entropy Loss (Phases 7–10).
- **Probability Distributions & Sampling:** Converting logits to probabilities via Softmax, and sampling next tokens with *Temperature* & *Top-k* (Phase 11).

---

## Minimum Math Needed Before Coding

To complete **Phases 0–6 (MNIST MLP)**, you only need:
1. Matrix multiplication dimension rules & **transpose**.
2. Basic **derivatives** ($x^2 \to 2x$) and the **Chain Rule**.

The rest (Softmax, Logarithms, Cross-Entropy, and Dot-Product Attention) can be learned as you go in **Phases 7–11**.
