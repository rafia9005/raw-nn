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

### Rumus & Pemetaan Kode
Inisialisasi standar Gaussian (`np.random.randn`):

$$W^{(l)} \sim \mathcal{N}(0, 1) \in \mathbb{R}^{n_{l-1} \times n_l}, \qquad b^{(l)} \sim \mathcal{N}(0, 1) \in \mathbb{R}^{1 \times n_l}$$

- `self.sizes = sizes`
- `self.num_layers = len(sizes)`
- `self.weights`: list of 3 arrays `(n_{l-1}, n_l)`
- `self.biases`: list of 3 arrays `(1, n_l)`

> **Catatan Eksperimen:** Jika suatu saat ingin membandingkan kecepatan konvergensi, Anda bisa mencoba skala $\frac{1}{\sqrt{n_{l-1}}}$ pada `weights` (Xavier/LeCun-style) setelah versi standar berjalan.

---

## 2. Fase 2 — Fungsi Aktivasi & Forward Pass

### A. Sigmoid & Turunannya
1. `sigmoid(z)`:
   $$\sigma(Z) = \frac{1}{1 + e^{-Z}}$$
   *Tips stabilitas numerik:* Gunakan `np.clip(z, -500, 500)` sebelum menghitung `np.exp(-z)` untuk menghindari warning overflow pada nilai negatif ekstrem.
2. `sigmoid_prime(z)`:
   $$\sigma'(Z) = \sigma(Z) \odot (1 - \sigma(Z))$$
   Di mana $\odot$ adalah perkalian elemen per elemen (*element-wise multiplication* / operator `*` di NumPy).

### B. Forward Pass (`Network.forward(X)`)
Misalkan $X \in \mathbb{R}^{m \times 784}$ adalah satu mini-batch berisi $m$ gambar:

1. Set aktivasi awal:
   $$A^{(0)} = X \in \mathbb{R}^{m \times 784}$$
2. Untuk setiap pasangan $(W^{(l)}, b^{(l)})$ pada $l = 1, 2, 3$:
   $$Z^{(l)} = A^{(l-1)} W^{(l)} + b^{(l)} \in \mathbb{R}^{m \times n_l}$$
   $$A^{(l)} = \sigma\left(Z^{(l)}\right) \in \mathbb{R}^{m \times n_l}$$
   *(Broadcasting NumPy otomatis menjumlahkan $b^{(l)}$ berdimensi `(1, n_l)` ke setiap baris dari $A^{(l-1)} W^{(l)}$ yang berdimensi `(m, n_l)`).*
3. Simpan semua nilai antara:
   - `zs = [Z^{(1)}, Z^{(2)}, Z^{(3)}]`
   - `activations = [A^{(0)}, A^{(1)}, A^{(2)}, A^{(3)}]`
   Keduanya wajib dikembalikan (atau disimpan) karena dibutuhkan oleh Backpropagation pada Fase 4.

---

## 3. Checklist Verifikasi Fase 1 & 2

Uji `Network([784, 16, 16, 10])` dengan input acak `X_dummy = np.random.randn(32, 784)`:

- [ ] `len(net.weights) == 3` dan `len(net.biases) == 3`.
- [ ] Shape `weights`: `[(784, 16), (16, 16), (16, 10)]`.
- [ ] Shape `biases`: `[(1, 16), (1, 16), (1, 10)]`.
- [ ] `sigmoid(0.0) == 0.5` dan `sigmoid_prime(0.0) == 0.25`.
- [ ] Output `activations[-1]` memiliki shape `(32, 10)`.
- [ ] Seluruh elemen `activations[-1]` berada di rentang `(0.0, 1.0)`.
- [ ] `len(activations) == 4` dan `len(zs) == 3`.
