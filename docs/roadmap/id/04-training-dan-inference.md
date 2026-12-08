# Fase 5 & 6: Training, Evaluasi & Inference (`train.py`, `predict.py`)

**Tujuan:** Mengorkestrasi training loop berbasis mini-batch SGD, memantau generalisasi model pada data validasi, menyimpan bobot terlatih, dan melakukan inference pada data uji.

---

## 1. Fase 5 — Evaluasi, Persistensi & Training Loop

### A. Method Tambahan di `network.py`
Tambahkan 4 method berikut ke dalam class `Network`:

```python
    def predict(self, x):
        activations, _ = self.forward(x)
        return np.argmax(activations[-1], axis=1)

    def evaluate(self, x, y_labels):
        return float(np.mean(self.predict(x) == y_labels))

    def save(self, filepath):
        params = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            params[f"w{i}"] = w
            params[f"b{i}"] = b
        np.savez(filepath, **params)

    def load(self, filepath):
        with np.load(filepath) as data:
            self.weights = [data[f"w{i}"] for i in range(len(self.weights))]
            self.biases = [data[f"b{i}"] for i in range(len(self.biases))]
```
**Penjelasan:**
- `np.argmax(activations[-1], axis=1)` mengambil indeks neuron (digit `0–9`) dengan nilai aktivasi terbesar untuk setiap baris gambar.
- `save` dan `load` menyimpan array bobot/bias ke format `.npz` dengan key `w0, w1, w2, b0, b1, b2` tanpa `pickle`.

### B. Script Training (`train.py`)
```python
import numpy as np
from mnist_loader import load_data
from network import Network


def main():
    np.random.seed(42)
    x_train, y_train, x_val, y_val, _, _ = load_data()

    net = Network([784, 16, 16, 10])
    epochs = 30
    batch_size = 10
    lr = 3.0

    print(f"Akurasi awal (sebelum training): {net.evaluate(x_val, y_val) * 100:.2f}%")

    n_samples = len(x_train)
    for epoch in range(1, epochs + 1):
        perm = np.random.permutation(n_samples)
        x_shuffled = x_train[perm]
        y_shuffled = y_train[perm]

        for start in range(0, n_samples, batch_size):
            x_batch = x_shuffled[start : start + batch_size]
            y_batch = y_shuffled[start : start + batch_size]
            net.update_mini_batch(x_batch, y_batch, lr)

        val_acc = net.evaluate(x_val, y_val)
        sample_loss = net.compute_loss(net.forward(x_train[:1000])[0][-1], y_train[:1000])
        print(f"Epoch {epoch:2d}/{epochs} | Loss: {sample_loss:.4f} | Val Acc: {val_acc * 100:.2f}%")

    net.save("model_weights.npz")
    print("Model tersimpan ke model_weights.npz")


if __name__ == "__main__":
    main()
```
**Penjelasan:**
- `np.random.permutation(n_samples)` mengacak urutan data di awal setiap epoch agar SGD tidak menghafal urutan batch.
- `lr = 3.0` tergolong besar karena turunan maksimum Sigmoid hanya `0.25` dan loss MSE tanpa faktor `2` menghasilkan gradien yang relatif kecil.

---

## 2. Fase 6 — Inference (`predict.py`)

```python
import numpy as np
from mnist_loader import load_data
from network import Network


def main():
    _, _, _, _, x_test, y_test = load_data()

    net = Network([784, 16, 16, 10])
    net.load("model_weights.npz")

    test_acc = net.evaluate(x_test, y_test)
    print(f"Akurasi Test Set (10.000 gambar): {test_acc * 100:.2f}%\n")

    indices = np.random.choice(len(x_test), size=5, replace=False)
    activations, _ = net.forward(x_test[indices])
    preds = np.argmax(activations[-1], axis=1)

    for idx, pred, probs in zip(indices, preds, activations[-1]):
        conf = probs[pred]
        print(f"Index {idx:4d} | Prediksi: {pred} (aktivasi: {conf:.4f}) | Asli: {y_test[idx]}")


if __name__ == "__main__":
    main()
```

---

## 3. Checklist Verifikasi Fase 5 & 6

Jalankan `python train.py` lalu `python predict.py`:

- [ ] Akurasi sebelum training (epoch 0) berada di sekitar `~10%`.
- [ ] `Loss` menurun konsisten selama 30 epoch.
- [ ] `Val Acc` menembus **`> 90%`** (target realistis untuk `[784, 16, 16, 10]` Sigmoid + MSE adalah **~93%–95%**).
- [ ] File `model_weights.npz` terbuat dan berhasil dimuat oleh `predict.py`.
- [ ] Akurasi `Test Set` di `predict.py` sebanding dengan `Val Acc` (selisih wajar `~0.5%–1.5%`).

---

## 4. Ide Eksperimen Lanjutan (Setelah Semua Selesai)

1. Ubah inisialisasi bobot menjadi `np.random.randn(n_in, n_out) / np.sqrt(n_in)`.
2. Bandingkan `batch_size` (`1` vs `10` vs `64` vs `256`).
3. Perbesar hidden layer menjadi `[784, 64, 64, 10]` dan amati perubahan akurasi & durasi training.
4. Ganti Quadratic Cost (MSE) dengan Cross-Entropy Loss untuk melihat efeknya terhadap *learning slowdown* pada Sigmoid.
