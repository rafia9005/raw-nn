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
| Flatten | `(N, 28, 28)` | `(N, 784)` | Mengubah matriks gambar 2D menjadi vektor 1D (`reshape(N, 784)`) |
| Normalisasi | `uint8 [0, 255]` | `float64 [0.0, 1.0]` | Membagi nilai piksel dengan `255.0` agar input tidak membuat Sigmoid jenuh (*saturate*) |
| One-Hot Encoding | `(N,)` integer `0..9` | `(N, 10)` biner | Contoh: label `3` menjadi `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]` |
| Train/Val Split | `60.000` train | `50.000` train, `10.000` val | Data validasi dipakai untuk memantau akurasi tiap epoch tanpa menyentuh `test` |

---

## 3. Spesifikasi Fungsi di `mnist_loader.py`

1. `download_and_cache_mnist(cache_path="data/mnist.npz")`
   - Cek apakah `cache_path` sudah ada. Jika belum, buat folder induknya, load `"ylecun/mnist"`, konversi `ds["train"]` dan `ds["test"]` menjadi `np.array` (`images` dan `labels`), lalu simpan dengan `np.savez_compressed`.
2. `one_hot_encode(labels, num_classes=10)`
   - Mengembalikan matriks `(len(labels), num_classes)` bertipe `float64` (tips: `np.eye(num_classes)[labels]`).
3. `load_data(cache_path="data/mnist.npz", val_size=10000)`
   - Memanggil `download_and_cache_mnist(cache_path)` jika file belum ada.
   - Memuat `X_train_full`, `y_train_full`, `X_test`, `y_test` dari `.npz`.
   - Flatten dan normalisasi `X` ke `[0.0, 1.0]`.
   - Pisahkan `val_size` data terakhir (atau awal) dari train menjadi `X_val, y_val`.
   - Mengembalikan:
     - `X_train`: `(50000, 784)`
     - `y_train`: `(50000, 10)` (one-hot)
     - `X_val`: `(10000, 784)`
     - `y_val`: `(10000,)` (integer label untuk evaluasi)
     - `X_test`: `(10000, 784)`
     - `y_test`: `(10000,)` (integer label untuk evaluasi)

---

## 4. Checklist Verifikasi Fase 0

Jalankan skrip kecil atau Python REPL untuk memastikan semua poin berikut bernilai `True`:

- [ ] File `data/mnist.npz` terbuat saat pertama kali `load_data()` dipanggil.
- [ ] `X_train.shape == (50000, 784)` dan `y_train.shape == (50000, 10)`.
- [ ] `X_val.shape == (10000, 784)` dan `y_val.shape == (10000,)`.
- [ ] `X_test.shape == (10000, 784)` dan `y_test.shape == (10000,)`.
- [ ] `X_train.dtype == np.float64`, `X_train.min() == 0.0`, dan `X_train.max() == 1.0`.
- [ ] `np.all(y_train.sum(axis=1) == 1.0)` dan `np.array_equal(np.argmax(y_train[:5], axis=1), ...)` sesuai dengan label aslinya.
- [ ] Pemanggilan kedua `load_data()` berjalan instan dari cache lokal.
