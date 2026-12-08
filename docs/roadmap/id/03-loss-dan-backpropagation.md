# Fase 3 & 4: Loss, Backpropagation & Mini-Batch SGD (`network.py`)

**Tujuan:** Memahami cara mengukur kesalahan prediksi (Quadratic Cost), menurunkan gradien error mundur dari output ke input (*chain rule*), dan memperbarui bobot dengan SGD.

---

## 1. Fase 3 — Quadratic Cost (MSE)

Untuk mini-batch berukuran $m$, prediksi output $A^{(L)} \in \mathbb{R}^{m \times 10}$, dan target one-hot $Y \in \mathbb{R}^{m \times 10}$:

1. `Network.compute_loss(y_pred, y_true)`:
   $$C = \frac{1}{2m} \sum_{i=1}^{m} \sum_{k=1}^{10} \left(A^{(L)}_{ik} - Y_{ik}\right)^2$$
   Faktor $\frac{1}{2}$ dipilih agar konstanta $2$ dari turunan kuadrat saling meniadakan.

2. `Network.cost_derivative(output_activations, y_true)`:
   $$\frac{\partial C}{\partial A^{(L)}} = \frac{1}{m} \left(A^{(L)} - Y\right) \in \mathbb{R}^{m \times 10}$$

---

## 2. Fase 4 — Backpropagation (`Network.backward(X, Y)`)

Backpropagation menghitung $\nabla_{W^{(l)}} C$ dan $\nabla_{b^{(l)}} C$ untuk seluruh layer $l \in \{1, 2, 3\}$ dalam satu kali jalan.

### Langkah 1: Forward Pass
Panggil `activations, zs = self.forward(X)`.

### Langkah 2: Error di Output Layer ($l = L = 3$)
$$\delta^{(L)} = \frac{\partial C}{\partial Z^{(L)}} = \frac{\partial C}{\partial A^{(L)}} \odot \sigma'\left(Z^{(L)}\right) \in \mathbb{R}^{m \times 10}$$

Gradien untuk bobot dan bias layer terakhir:
$$\nabla_{W^{(L)}} C = \left(A^{(L-1)}\right)^T \delta^{(L)} \in \mathbb{R}^{n_{L-1} \times n_L}$$
$$\nabla_{b^{(L)}} C = \sum_{i=1}^{m} \delta^{(L)}_{i,:} \in \mathbb{R}^{1 \times n_L} \quad \Big(\text{NumPy: } \texttt{np.sum(delta, axis=0, keepdims=True)}\Big)$$

### Langkah 3: Propagasi Error ke Hidden Layer ($l = 2, 1$)
Untuk setiap layer $l$ secara mundur:
$$\delta^{(l)} = \left(\delta^{(l+1)} \left(W^{(l+1)}\right)^T\right) \odot \sigma'\left(Z^{(l)}\right) \in \mathbb{R}^{m \times n_l}$$

Cek dimensi perkalian:
- $\delta^{(l+1)}$: `(m, n_{l+1})`
- $(W^{(l+1)})^T$: `(n_{l+1}, n_l)`
- Hasil dot product: `(m, n_l)` — cocok dengan $\sigma'(Z^{(l)})$ yang juga `(m, n_l)`.

Gradien untuk layer $l$:
$$\nabla_{W^{(l)}} C = \left(A^{(l-1)}\right)^T \delta^{(l)} \in \mathbb{R}^{n_{l-1} \times n_l}$$
$$\nabla_{b^{(l)}} C = \sum_{i=1}^{m} \delta^{(l)}_{i,:} \in \mathbb{R}^{1 \times n_l}$$

Method `backward(X, Y)` mengembalikan `(nabla_w, nabla_b)`.

---

## 3. Update Mini-Batch SGD (`Network.update_mini_batch(X_batch, y_batch, lr)`)

Karena faktor $\frac{1}{m}$ sudah masuk ke dalam $\frac{\partial C}{\partial A^{(L)}}$, aturan update parameter menjadi:

$$W^{(l)} \leftarrow W^{(l)} - \eta \, \nabla_{W^{(l)}} C$$
$$b^{(l)} \leftarrow b^{(l)} - \eta \, \nabla_{b^{(l)}} C$$

di mana $\eta$ adalah `lr` (*learning rate*).

---

## 4. Checklist Verifikasi Fase 3 & 4 (Wajib Lolos Sebelum Training Penuh)

### A. Shape Check
- [ ] `compute_loss(y, y) == 0.0` dan selalu $\ge 0$.
- [ ] Setiap elemen `nabla_w[l].shape == net.weights[l].shape`.
- [ ] Setiap elemen `nabla_b[l].shape == net.biases[l].shape`.

### B. Numerical Gradient Check (Finite Difference)
Ambil 1 batch kecil (`m = 4`), pilih beberapa indeks acak `(l, i, j)` pada `weights`, lalu bandingkan gradien analitik dari `backward` dengan gradien numerik ($\epsilon = 10^{-5}$):

$$\text{grad}_{\text{num}} = \frac{C(W^{(l)}_{ij} + \epsilon) - C(W^{(l)}_{ij} - \epsilon)}{2\epsilon}$$

- [ ] Selisih relatif $\frac{|\text{grad}_{\text{backprop}} - \text{grad}_{\text{num}}|}{\max(|\text{grad}_{\text{backprop}}|, |\text{grad}_{\text{num}}|, 10^{-8})} < 10^{-7}$.

### C. Overfit Sanity Check
- [ ] Ambil hanya **10 sampel** dari `X_train`. Jalankan `update_mini_batch` selama 500 iterasi dengan `lr = 3.0`. Loss harus turun drastis mendekati `0.0` dan akurasi pada 10 sampel tersebut mencapai `100%`.
