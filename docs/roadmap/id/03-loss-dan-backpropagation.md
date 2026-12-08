# Fase 3 & 4: Loss, Backpropagation & Mini-Batch SGD (`network.py`)

**Tujuan:** Memahami cara mengukur kesalahan prediksi (Quadratic Cost), menurunkan gradien error mundur dari output ke input (*chain rule*), dan memperbarui bobot dengan SGD.

---

## 1. Fase 3 — Quadratic Cost (MSE)

Untuk mini-batch berukuran $m$, prediksi output $A^{(L)} \in \mathbb{R}^{m \times 10}$, dan target one-hot $Y \in \mathbb{R}^{m \times 10}$:

$$C = \frac{1}{2m} \sum_{i=1}^{m} \sum_{k=1}^{10} \left(A^{(L)}_{ik} - Y_{ik}\right)^2, \qquad \frac{\partial C}{\partial A^{(L)}} = \frac{1}{m} \left(A^{(L)} - Y\right)$$

Tambahkan method berikut ke class `Network`:
```python
    def compute_loss(self, y_pred, y_true):
        m = y_true.shape[0]
        return 0.5 * np.sum((y_pred - y_true) ** 2) / m

    def cost_derivative(self, output_activations, y_true):
        m = y_true.shape[0]
        return (output_activations - y_true) / m
```
**Penjelasan:**
- Faktor `0.5` pada `compute_loss` saling meniadakan dengan pangkat `2` saat diturunkan, sehingga `cost_derivative` menjadi bersih tanpa angka `2`.
- Pembagian `/ m` memastikan besarnya gradien tidak membesar secara artifisial ketika `batch_size` diperbesar.

---

## 2. Fase 4 — Backpropagation & Mini-Batch SGD

### Rumus Inti
1. **Error di output layer ($l = L = 3$):**
   $$\delta^{(L)} = \frac{\partial C}{\partial A^{(L)}} \odot \sigma'\left(Z^{(L)}\right) \in \mathbb{R}^{m \times 10}$$
2. **Gradien parameter di layer $l$:**
   $$\nabla_{W^{(l)}} C = \left(A^{(l-1)}\right)^T \delta^{(l)} \in \mathbb{R}^{n_{l-1} \times n_l}, \qquad \nabla_{b^{(l)}} C = \sum_{i=1}^{m} \delta^{(l)}_{i,:} \in \mathbb{R}^{1 \times n_l}$$
3. **Propagasi error ke hidden layer ($l = 2, 1$):**
   $$\delta^{(l)} = \left(\delta^{(l+1)} \left(W^{(l+1)}\right)^T\right) \odot \sigma'\left(Z^{(l)}\right) \in \mathbb{R}^{m \times n_l}$$
4. **Update SGD:**
   $$W^{(l)} \leftarrow W^{(l)} - \eta \, \nabla_{W^{(l)}} C, \qquad b^{(l)} \leftarrow b^{(l)} - \eta \, \nabla_{b^{(l)}} C$$

### Implementasi Step-by-Step (Tambahkan ke class `Network`)
```python
    def backward(self, x, y):
        activations, zs = self.forward(x)
        nabla_w = [np.zeros_like(w) for w in self.weights]
        nabla_b = [np.zeros_like(b) for b in self.biases]

        delta = self.cost_derivative(activations[-1], y) * sigmoid_prime(zs[-1])
        nabla_w[-1] = activations[-2].T @ delta
        nabla_b[-1] = np.sum(delta, axis=0, keepdims=True)

        for l in range(2, self.num_layers):
            delta = (delta @ self.weights[-l + 1].T) * sigmoid_prime(zs[-l])
            nabla_w[-l] = activations[-l - 1].T @ delta
            nabla_b[-l] = np.sum(delta, axis=0, keepdims=True)

        return nabla_w, nabla_b

    def update_mini_batch(self, x_batch, y_batch, lr):
        nabla_w, nabla_b = self.backward(x_batch, y_batch)
        self.weights = [w - lr * dw for w, dw in zip(self.weights, nabla_w)]
        self.biases = [b - lr * db for b, db in zip(self.biases, nabla_b)]
```
**Penjelasan:**
- `activations[-2].T @ delta`: untuk batch `m`, `activations[-2].T` berukuran `(n_{l-1}, m)` dan `delta` berukuran `(m, n_l)`. Hasil perkaliannya `(n_{l-1}, n_l)` — otomatis menjumlahkan kontribusi gradien dari semua sampel dalam batch.
- `np.sum(delta, axis=0, keepdims=True)`: menjumlahkan gradien bias di sepanjang sumbu batch (`axis=0`) sambil mempertahankan dimensi `(1, n_l)` via `keepdims=True`.
- Pada loop `l in range(2, self.num_layers)`, indeks negatif `-l` berjalan mundur: `-2` (Hidden 2) lalu `-3` (Hidden 1).

---

## 3. Checklist Verifikasi Fase 3 & 4 (Wajib Lolos Sebelum Training Penuh)

Jalankan dua pengujian krusial berikut:

### A. Shape Check & Numerical Gradient Check
```python
import numpy as np
from network import Network

np.random.seed(42)
net = Network([784, 16, 16, 10])
x_b = np.random.randn(4, 784)
y_b = np.eye(10)[[1, 4, 7, 9]]

nabla_w, nabla_b = net.backward(x_b, y_b)
for dw, w, db, b in zip(nabla_w, net.weights, nabla_b, net.biases):
    assert dw.shape == w.shape
    assert db.shape == b.shape

eps = 1e-5
for l in range(len(net.weights)):
    i, j = 0, 0
    orig = net.weights[l][i, j]

    net.weights[l][i, j] = orig + eps
    loss_plus = net.compute_loss(net.forward(x_b)[0][-1], y_b)

    net.weights[l][i, j] = orig - eps
    loss_minus = net.compute_loss(net.forward(x_b)[0][-1], y_b)

    net.weights[l][i, j] = orig
    grad_num = (loss_plus - loss_minus) / (2 * eps)
    grad_ana = nabla_w[l][i, j]

    rel_err = abs(grad_ana - grad_num) / max(abs(grad_ana), abs(grad_num), 1e-8)
    assert rel_err < 1e-7, f"Layer {l} rel_err terlalu besar: {rel_err}"

print("Gradient check lolos!")
```

### B. Overfit Sanity Check (10 Sampel)
```python
from mnist_loader import load_data

x_train, y_train, *_ = load_data()
x_small, y_small = x_train[:10], y_train[:10]

for _ in range(500):
    net.update_mini_batch(x_small, y_small, lr=3.0)

final_loss = net.compute_loss(net.forward(x_small)[0][-1], y_small)
assert final_loss < 0.01, f"Loss masih tinggi: {final_loss}"
print(f"Overfit check lolos! Final loss: {final_loss:.6f}")
```

- [ ] Shape Check & Numerical Gradient Check lolos (`rel_err < 1e-7`).
- [ ] Overfit Sanity Check lolos (`final_loss < 0.01`).
