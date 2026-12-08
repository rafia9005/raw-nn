# Fase 1 & 2: Arsitektur & Forward Pass (`network.py`)

**Tujuan:** Memahami representasi matriks bobot/bias pada MLP `[784, 16, 16, 10]`, fungsi aktivasi Sigmoid, serta aliran sinyal dari input hingga output.

---

## 1. Fase 1 — Inisialisasi Parameter (`Network.__init__`)

Untuk arsitektur `sizes = [784, 16, 16, 10]`, terdapat 3 transisi antar-layer ($l = 1, 2, 3$):

| Layer $l$ | Dimensi Input ($n_{l-1}$) | Dimensi Output ($n_l$) | Shape Bobot $W^{(l)}$ | Shape Bias $b^{(l)}$ |
| :--- | :---: | :---: | :---: | :---: |
| 1 (Hidden 1) | 784 | 16 | `(784, 16)` | `(1, 16)` |
| 2 (Hidden 2) | 16 | 16 | `(16, 16)` | `(1, 16)` |
| 3 (Output) | 16 | 10 | `(16, 10)` | `(1, 10)` |

### Rumus
$$W^{(l)} \sim \mathcal{N}(0, 1) \in \mathbb{R}^{n_{l-1} \times n_l}, \qquad b^{(l)} \sim \mathcal{N}(0, 1) \in \mathbb{R}^{1 \times n_l}$$

### Implementasi Step-by-Step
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
**Penjelasan:**
- `zip(sizes[:-1], sizes[1:])` memasangkan `(784, 16)`, `(16, 16)`, dan `(16, 10)`.
- `np.random.randn(n_in, n_out)` menghasilkan angka acak berdistribusi normal standar ($\mu=0, \sigma=1$).
- `biases` dibuat berdimensi `(1, n_out)` agar saat ditambah ke matriks aktivasi `(m, n_out)`, NumPy melakukan *broadcasting* ke seluruh `m` baris dalam mini-batch.

---

## 2. Fase 2 — Fungsi Aktivasi & Forward Pass

### A. Sigmoid & Turunannya
$$\sigma(Z) = \frac{1}{1 + e^{-Z}}, \qquad \sigma'(Z) = \sigma(Z) \odot (1 - \sigma(Z))$$

```python
def sigmoid(z):
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    s = sigmoid(z)
    return s * (1.0 - s)
```
**Penjelasan:**
- `np.clip(z, -500.0, 500.0)` mencegah error/warning `overflow` pada `np.exp(-z)` jika ada nilai `z` yang sangat negatif.
- `sigmoid_prime` memanfaatkan sifat turunan sigmoid yang hanya bergantung pada nilai sigmoid itu sendiri: $\sigma'(z) = \sigma(z)(1 - \sigma(z))$.

### B. Forward Pass (`Network.forward`)
Untuk mini-batch $X \in \mathbb{R}^{m \times 784}$:
$$A^{(0)} = X, \qquad Z^{(l)} = A^{(l-1)} W^{(l)} + b^{(l)}, \qquad A^{(l)} = \sigma\left(Z^{(l)}\right)$$

Tambahkan method berikut ke dalam class `Network`:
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
**Penjelasan:**
- Operator `@` melakukan perkalian matriks (`np.matmul`): `(m, n_in) @ (n_in, n_out) -> (m, n_out)`.
- `activations` menyimpan `[A^(0), A^(1), A^(2), A^(3)]` (panjang 4) dan `zs` menyimpan `[Z^(1), Z^(2), Z^(3)]` (panjang 3). Keduanya wajib dikembalikan karena backpropagation membutuhkannya.

---

## 3. Checklist Verifikasi Fase 1 & 2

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
print("Fase 1 & 2 lolos semua!")
```

- [ ] Semua `assert` di atas lolos tanpa error.
