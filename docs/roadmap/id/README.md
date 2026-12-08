# Roadmap Belajar: Neural Network from Scratch (Python + NumPy)

Dokumentasi ini adalah panduan belajar mandiri untuk membangun Multi-Layer Perceptron (MLP) dari nol tanpa framework ML (tanpa PyTorch, TensorFlow, atau Scikit-Learn), menggunakan dataset **MNIST** dari Hugging Face (`ylecun/mnist`).

## Spesifikasi Proyek

- **Arsitektur:** MLP `[784, 16, 16, 10]`
- **Aktivasi:** Sigmoid
- **Loss Function:** Quadratic Cost (Mean Squared Error)
- **Optimizer:** Mini-batch Stochastic Gradient Descent (SGD)
- **Dataset:** [`ylecun/mnist`](https://huggingface.co/datasets/ylecun/mnist) (gambar tulisan tangan 28x28 piksel, 10 kelas digit `0–9`)
- **Konvensi Matriks:** Batch-first / row-major `(batch_size, features)`

## Struktur Proyek Target

```text
raw-nn/
├── data/
│   └── mnist.npz              # Cache lokal hasil unduhan dari Hugging Face
├── docs/                      # Dokumentasi belajar mandiri ini
├── mnist_loader.py            # Fetch ylecun/mnist, normalisasi, one-hot encoding, split
├── network.py                 # Class Network: init, forward, loss, backprop, SGD
├── train.py                   # Training loop, mini-batching, evaluasi, simpan bobot
├── predict.py                 # Muat bobot tersimpan & inference pada data uji
└── model_weights.npz          # Output bobot & bias hasil training
```

## Setup Environment

Inti neural network (`network.py`, `train.py`, `predict.py`) hanya menggunakan **Python standard library + `numpy`**. Library `datasets` hanya dipakai satu kali di `mnist_loader.py` untuk mengunduh `ylecun/mnist` dan menyimpannya ke `data/mnist.npz`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy datasets
```

## Daftar Fase Belajar

0. [Prasyarat Matematika (`requirement.md`)](./requirement.md)
   Daftar topik Aljabar Linear, Kalkulus, dan Probabilitas yang perlu dipelajari sesuai fase.
1. [Fase 0 — Dataset & Loader (`mnist_loader.py`)](./01-dataset-dan-loader.md)
   Eksplorasi bentuk data MNIST, normalisasi piksel, one-hot encoding, dan caching ke `.npz`.
2. [Fase 1 & 2 — Arsitektur & Forward Pass (`network.py`)](./02-arsitektur-dan-forward-pass.md)
   Inisialisasi bobot/bias `[784, 16, 16, 10]`, fungsi aktivasi Sigmoid, dan aliran sinyal maju.
3. [Fase 3 & 4 — Loss, Backpropagation & SGD (`network.py`)](./03-loss-dan-backpropagation.md)
   Quadratic Cost (MSE), penurunan rumus gradien (*chain rule*), update mini-batch, dan *gradient checking*.
4. [Fase 5 & 6 — Training, Evaluasi & Inference (`train.py`, `predict.py`)](./04-training-dan-inference.md)
   Training loop per epoch, pemantauan akurasi validasi, penyimpanan bobot, dan pengujian pada data test.
5. [Fase 7–11 — Lanjut ke AI Chat Model](./05-lanjut-ke-ai-chat.md)
   Peta lanjutan dari klasifikasi MNIST ke Softmax/Cross-Entropy, Tokenizer, Mini-GPT (Transformer), hingga SFT Chat menggunakan dataset ringan Hugging Face.

## Aturan Main Belajar Mandiri

- Jangan lanjut ke fase berikutnya sebelum semua **Checklist Verifikasi** di fase saat ini lolos.
- Selalu cetak `.shape` array setiap kali ragu dengan dimensi perkalian matriks.
- Tulis kode secara modular dan hindari komentar yang hanya mengulang apa yang sudah jelas dari nama variabel/fungsi.

## Sumber Belajar (Bahasa Indonesia)

Gunakan referensi berbahasa Indonesia berikut sesuai topik yang sedang dipelajari:

- **Dasar NumPy & Operasi Matriks (Fase 0–2):**
  - **YouTube — Kelas Terbuka:** [Playlists Kelas Terbuka](https://www.youtube.com/@KelasTerbuka/playlists) — Buka playlist *Belajar Numpy [Python Data Analisis] Bahasa Indonesia* untuk memahami `ndarray`, slicing, dot product, dan broadcasting.
- **Konsep Neural Network & Deep Learning (Fase 1–5):**
  - **YouTube — Indonesia Belajar:** [Channel Indonesia Belajar (@belajaridn)](https://www.youtube.com/@belajaridn) — Materi dasar Python Data Science, klasifikasi, hingga pengantar neural network dalam Bahasa Indonesia.
- **Backpropagation & Chain Rule (Fase 3–4):**
  - **YouTube (Pencarian Terarah):** Cari kata kunci *"Hitung Manual Algoritma Jaringan Saraf Tiruan Backpropagation"* atau *"Neural Networks & Backpropagation Multilayer Bahasa Indonesia"* untuk melihat penjelasan visual dan contoh perhitungan langkah demi langkah.
  - **Medium — Samuel Sena:** *"Pengenalan Deep Learning Part 3 : BackPropagation Algorithm"* (penjelasan alur forward pass, loss function, dan backward pass langkah demi langkah).
  - **DQLab (`dqlab.id`):** *"Cara Kerja Backpropagation dalam Model Machine Learning"* (konsep dasar pembaruan bobot dari error).

