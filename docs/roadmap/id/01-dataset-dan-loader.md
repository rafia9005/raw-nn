# Fase 0: Dataset & Loader (`mnist_loader.py`)

**Tujuan:** Memahami bentuk (*shape*) data citra MNIST, cara mengubah gambar 2D menjadi vektor 1D, normalisasi nilai piksel, dan representasi label *one-hot encoding*.

---

## 1. Sumber Data: `ylecun/mnist`

Dataset di Hugging Face (`https://huggingface.co/datasets/ylecun/mnist`) terdiri dari:
- **Train split:** 60.000 gambar (masing-masing `28 x 28` piksel grayscale `0–255`, label `0–9`)
- **Test split:** 10.000 gambar (masing-masing `28 x 28` piksel grayscale `0–255`, label `0–9`)

Karena data di Hugging Face berformat Parquet, strategi paling bersih adalah:
1. Unduh sekali menggunakan `datasets.load_dataset("ylecun/mnist")`.
2. Konversi menjadi array NumPy dan simpan ke `data/mnist.npz` via `np.savez_compressed`.
3. Pada pemanggilan berikutnya, `mnist_loader.py` langsung membaca `data/mnist.npz` tanpa koneksi internet atau library `datasets`.

---

## 2. Transformasi Data yang Harus Dilakukan

| Tahap | Input | Output | Penjelasan |
| :--- | :--- | :--- | :--- |
| Flatten | `(N, 28, 28)` | `(N, 784)` | Mengubah matriks gambar 2D menjadi vektor 1D (`reshape(-1, 784)`) |
| Normalisasi | `uint8 [0, 255]` | `float64 [0.0, 1.0]` | Membagi nilai piksel dengan `255.0` agar input tidak membuat Sigmoid jenuh (*saturate*) |
| One-Hot Encoding | `(N,)` integer `0..9` | `(N, 10)` biner | Contoh: label `3` menjadi `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]` |
| Train/Val Split | `60.000` train | `50.000` train, `10.000` val | Data validasi dipakai untuk memantau akurasi tiap epoch tanpa menyentuh `test` |

---

## 3. Implementasi Step-by-Step (`mnist_loader.py`)

### Langkah 1: Unduh & Cache ke `.npz`
```python
import os
import numpy as np


def download_and_cache_mnist(cache_path="data/mnist.npz"):
    if os.path.exists(cache_path):
        return

    from datasets import load_dataset

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    ds = load_dataset("ylecun/mnist")

    x_train = np.stack([np.asarray(img, dtype=np.uint8) for img in ds["train"]["image"]])
    y_train = np.array(ds["train"]["label"], dtype=np.int64)
    x_test = np.stack([np.asarray(img, dtype=np.uint8) for img in ds["test"]["image"]])
    y_test = np.array(ds["test"]["label"], dtype=np.int64)

    np.savez_compressed(
        cache_path,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )
```
**Penjelasan:**
- `from datasets import load_dataset` ditaruh di dalam fungsi agar hanya di-import saat `data/mnist.npz` belum ada.
- `np.stack(...)` menggabungkan 60.000 gambar PIL `28x28` menjadi satu array 3D `(60000, 28, 28)` bertipe `uint8`.
- `np.savez_compressed` menyimpan 4 array ke satu file `.npz` terkompresi.

### Langkah 2: One-Hot Encoding
```python
def one_hot_encode(labels, num_classes=10):
    return np.eye(num_classes, dtype=np.float64)[labels]
```
**Penjelasan:**
- `np.eye(10)` membuat matriks identitas `10x10`.
- Mengindeks matriks identitas dengan array `labels` (`[labels]`) otomatis memilih baris sesuai angka labelnya, menghasilkan matriks `(N, 10)`.

### Langkah 3: Muat, Flatten, Normalisasi & Split
```python
def load_data(cache_path="data/mnist.npz", val_size=10000):
    download_and_cache_mnist(cache_path)

    with np.load(cache_path) as data:
        x_train_full = data["x_train"]
        y_train_full = data["y_train"]
        x_test = data["x_test"]
        y_test = data["y_test"]

    x_train_full = x_train_full.reshape(-1, 784).astype(np.float64) / 255.0
    x_test = x_test.reshape(-1, 784).astype(np.float64) / 255.0

    split = len(x_train_full) - val_size
    x_train, x_val = x_train_full[:split], x_train_full[split:]
    y_train = one_hot_encode(y_train_full[:split])
    y_val = y_train_full[split:]

    return x_train, y_train, x_val, y_val, x_test, y_test
```
**Penjelasan:**
- `.reshape(-1, 784)` meratakan `28x28` menjadi vektor `784` dengan `-1` membiarkan NumPy menghitung jumlah baris secara otomatis.
- `/ 255.0` mengubah rentang piksel menjadi `[0.0, 1.0]`.
- `y_train` dibuat *one-hot* `(50000, 10)` karena dibutuhkan oleh rumus MSE saat training, sedangkan `y_val` dan `y_test` tetap integer `(10000,)` agar mudah dibandingkan dengan `np.argmax` saat evaluasi akurasi.

---

## 4. Checklist Verifikasi Fase 0

Jalankan skrip verifikasi berikut di terminal (`python -c "..."` atau file sementara):

```python
import numpy as np
from mnist_loader import load_data

x_train, y_train, x_val, y_val, x_test, y_test = load_data()

assert x_train.shape == (50000, 784)
assert y_train.shape == (50000, 10)
assert x_val.shape == (10000, 784)
assert y_val.shape == (10000,)
assert x_test.shape == (10000, 784)
assert y_test.shape == (10000,)
assert x_train.dtype == np.float64
assert x_train.min() == 0.0 and x_train.max() == 1.0
assert np.all(y_train.sum(axis=1) == 1.0)
print("Fase 0 lolos semua!")
```

- [ ] File `data/mnist.npz` terbuat saat pertama kali `load_data()` dipanggil.
- [ ] Semua `assert` di atas lolos tanpa error.
- [ ] Pemanggilan kedua `load_data()` berjalan instan dari cache lokal.
