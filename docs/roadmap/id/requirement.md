# Prasyarat Matematika (`requirement.md`)

Anda **tidak perlu** menguasai seluruh matematika tingkat universitas sebelum mulai ngoding. Cukup pelajari topik matematika di bawah ini sesuai fase yang sedang dikerjakan.

---

## 1. Aljabar Linear (Fondasi Operasi Matriks)
*Dipakai sejak Fase 1, 2, 4, hingga Transformer (Fase 9).*

- **Vektor & Matriks:** Memahami representasi data sebagai tabel angka 2D berdimensi `(baris, kolom)` — contoh: batch gambar `(32, 784)`.
- **Perkalian Matriks (*Matrix Multiplication*):** Syarat dimensi $(m \times k) \cdot (k \times n) \to (m \times n)$ (`A @ W` di NumPy).
- **Transpose ($M^T$):** Menukar baris menjadi kolom `(m, n) -> (n, m)`. Sangat penting saat mencocokkan dimensi di Backpropagation (`A.T @ delta` dan `delta @ W.T`).
- **Hadamard Product ($\odot$):** Perkalian elemen-per-elemen (`*` di NumPy), berbeda dengan perkalian matriks (`@`). Dipakai saat mengalikan error dengan turunan aktivasi.
- **Broadcasting:** Memahami bagaimana vektor bias `(1, n)` bisa dijumlahkan ke matriks `(m, n)`.

---

## 2. Kalkulus Diferensial (Inti Pembelajaran / Training)
*Dipakai di Fase 2, 3, 4, dan 7.*

- **Turunan (*Derivative*):** Mengukur seberapa sensitif output terhadap perubahan kecil pada input.
- **Turunan Fungsi Aktivasi:** Khususnya turunan Sigmoid $\sigma'(z) = \sigma(z)(1 - \sigma(z))$.
- **Turunan Parsial ($\frac{\partial C}{\partial W}$):** Mencari pengaruh satu bobot terhadap total loss sementara bobot lain dianggap tetap.
- **Aturan Rantai (*Chain Rule*):** Rumus utama Backpropagation untuk merambatkan error dari output ke layer sebelumnya:
  $$\frac{\partial C}{\partial Z^{(l)}} = \frac{\partial C}{\partial A^{(l)}} \cdot \frac{\partial A^{(l)}}{\partial Z^{(l)}}$$
- **Gradien & Gradient Descent:** Memahami mengapa melangkah ke arah berlawanan gradien ($W \leftarrow W - \eta \nabla_W C$) dapat menurunkan nilai loss.
- **Aproksimasi Beda Hingga (*Finite Difference*):** $\frac{f(x+\epsilon) - f(x-\epsilon)}{2\epsilon}$ untuk menguji kebenaran kode backpropagation (*Numerical Gradient Check*).

---

## 3. Probabilitas, Logaritma & Statistika Dasar
*Dipakai di Fase 1, 5, serta Fase 7–11 (menuju AI Chat).*

- **Distribusi Normal ($\mathcal{N}(0, 1)$):** Dipakai untuk inisialisasi acak bobot dan bias (`np.random.randn`).
- **Rata-rata (*Mean*) & Normalisasi:** Menjaga skala input di rentang `[0, 1]` dan menghitung rata-rata loss per batch.
- **Fungsi Eksponensial & Logaritma ($\ln$):** Dipakai pada Sigmoid, Softmax, dan Cross-Entropy Loss (Fase 7–10).
- **Distribusi Probabilitas & Sampling:** Mengubah *logits* menjadi probabilitas via Softmax, serta memilih token berikutnya dengan *Temperature* & *Top-k* (Fase 11).

---

## Target Minimal Sebelum Mulai Ngoding

Untuk menyelesaikan **Fase 0–6 (MNIST MLP)**, Anda hanya butuh:
1. Paham aturan dimensi **perkalian matriks & transpose**.
2. Paham **turunan dasar** ($x^2 \to 2x$) dan **Chain Rule**.

Sisanya (Softmax, Logaritma, Cross-Entropy, dan Dot-Product Attention) bisa dipelajari sambil jalan saat masuk ke **Fase 7–11**.

---

## Sumber Belajar & Video YouTube (Bahasa Indonesia)

- **Aljabar Linear & Matriks:**
  - **YouTube — Matematika Hebat (Playlist Matriks):** [Cari di YouTube](https://www.youtube.com/results?search_query=Matematika+Hebat+Playlist+Matriks) — Konsep dasar matriks, operasi perkalian, determinan, dan invers.
  - **YouTube — BIG Course (Matriks):** [Cari di YouTube](https://www.youtube.com/results?search_query=BIG+Course+Matriks+Transpose) — Pembahasan transpose dan operasi matriks beserta latihan soal.
  - **YouTube — Seri Kuliah Aljabar Linier ITB:** [Cari di YouTube](https://www.youtube.com/results?search_query=Seri+Kuliah+Aljabar+Linier+ITB+Ahmad+Muchlis) — Materi tingkat kuliah untuk pemahaman lebih mendalam.
- **Kalkulus Dasar, Turunan & Aturan Rantai (*Chain Rule*):**
  - **YouTube — Matematika Hebat (Turunan / Diferensial & Aturan Rantai):** [Cari di YouTube](https://www.youtube.com/results?search_query=Matematika+Hebat+Turunan+Aturan+Rantai)
  - **YouTube — BIG Course (Kalkulus & Turunan):** [Cari di YouTube](https://www.youtube.com/results?search_query=BIG+Course+Turunan+Kalkulus)
  - **YouTube — Bermatematika (Kalkulus Universitas):** [Cari di YouTube](https://www.youtube.com/results?search_query=Bermatematika+Turunan+Kalkulus)
  - **Khan Academy Bahasa Indonesia:** [id.khanacademy.org](https://id.khanacademy.org/) — Topik *Kalkulus Diferensial* (turunan dasar & aturan rantai).
- **Probabilitas & Statistika Dasar:**
  - **YouTube — Matematika Hebat / BIG Course (Statistika & Peluang):** [Cari di YouTube](https://www.youtube.com/results?search_query=Distribusi+Normal+Statistika+Dasar+Bahasa+Indonesia)
  - **Khan Academy Bahasa Indonesia:** [id.khanacademy.org](https://id.khanacademy.org/) — Topik *Statistika & Peluang* (rata-rata, varians, distribusi normal).

