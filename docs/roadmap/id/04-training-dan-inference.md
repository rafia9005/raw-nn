# Fase 5 & 6: Training, Evaluasi & Inference (`train.py`, `predict.py`)

**Tujuan:** Mengorkestrasi training loop berbasis mini-batch SGD, memantau generalisasi model pada data validasi, menyimpan bobot terlatih, dan melakukan inference pada data uji.

---

## 1. Fase 5 — Evaluasi & Training Loop (`network.py` & `train.py`)

### A. Method Tambahan di `network.py`
1. `Network.predict(X)`:
   - Jalankan `activations, _ = self.forward(X)`
   - Kembalikan indeks kelas dengan aktivasi tertinggi: `np.argmax(activations[-1], axis=1)` dengan shape `(N,)`.
2. `Network.evaluate(X, y_labels)`:
   - Bandingkan hasil `self.predict(X)` dengan `y_labels` (integer label `0..9`):
     $$\text{Akurasi} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\left(\hat{y}_i = y_i\right)$$
3. `Network.save(filepath)` & `Network.load(filepath)`:
   - Simpan semua array `weights` dan `biases` ke file `.npz` menggunakan `np.savez` (misalnya dengan key `w0, w1, w2, b0, b1, b2`) agar tidak bergantung pada `pickle`.

### B. Alur Training di `train.py`
Pada setiap epoch `1..epochs`:
1. Acak urutan data training menggunakan indeks permutasi (`perm = np.random.permutation(len(X_train))`).
2. Potong `X_train[perm]` dan `y_train[perm]` menjadi mini-batch berukuran `batch_size`.
3. Panggil `net.update_mini_batch(X_batch, y_batch, lr)` untuk setiap mini-batch.
4. Di akhir epoch, hitung `train_loss` dan `val_acc = net.evaluate(X_val, y_val)` lalu cetak progresnya.
5. Setelah semua epoch selesai, simpan model ke `model_weights.npz`.

### Rekomendasi Hyperparameter Awal
Untuk arsitektur `[784, 16, 16, 10]` dengan **Sigmoid + MSE** (tanpa faktor 2 di turunan):
- `epochs = 30`
- `batch_size = 10` (atau `32`)
- `lr = 3.0` *(Sigmoid memiliki turunan maksimum `0.25`, sehingga learning rate yang relatif besar seperti `1.0–3.0` membantu bobot belajar cepat pada MSE)*

---

## 2. Fase 6 — Inference (`predict.py`)

Script `predict.py` berdiri sendiri untuk menguji model yang sudah dilatih:
1. Muat data test (`X_test`, `y_test`) dari `mnist_loader.py`.
2. Inisialisasi `Network([784, 16, 16, 10])` lalu muat bobot dari `model_weights.npz`.
3. Hitung dan cetak akurasi keseluruhan pada `X_test` (10.000 gambar).
4. Ambil 5–10 sampel acak dari `X_test`, tampilkan vektor aktivasi output (atau nilai confidence per digit `0–9`), prediksi `argmax`, dan label aslinya.

---

## 3. Checklist Verifikasi Fase 5 & 6

- [ ] Akurasi sebelum training (epoch 0) berada di sekitar `~10%` (tebakan acak 10 kelas).
- [ ] `train_loss` menurun secara konsisten selama 30 epoch.
- [ ] Akurasi validasi (`val_acc`) menembus **`> 90%`** (target realistis untuk `[784, 16, 16, 10]` Sigmoid + MSE adalah **~93%–95%**).
- [ ] File `model_weights.npz` tersimpan dan bisa dimuat kembali oleh `predict.py` tanpa menjalankan ulang training.
- [ ] Akurasi pada `X_test` sebanding dengan `val_acc` (selisih wajar `~0.5%–1.5%`).

---

## 4. Ide Eksperimen Lanjutan (Setelah Semua Selesai)

Setelah versi dasar berjalan baik, Anda bisa mencoba memodifikasi satu variabel dalam satu waktu untuk memahami dampaknya:
1. Mengubah inisialisasi bobot menjadi `np.random.randn(...) / np.sqrt(n_in)`.
2. Membandingkan `batch_size` (`1` vs `10` vs `64` vs `256`).
3. Menambah ukuran hidden layer (misal `[784, 64, 64, 10]`) dan melihat perbedaannya pada akurasi serta waktu training.
4. Mengganti Quadratic Cost (MSE) dengan Cross-Entropy Loss untuk melihat efeknya terhadap *learning slowdown* pada Sigmoid.
