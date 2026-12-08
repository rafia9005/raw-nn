# Fase 7–11: Jembatan dari Klasifikasi Angka ke AI Chat Model

Dokumen sebelumnya (`01` s/d `04`) fokus pada **fondasi inti** (MLP `[784, 16, 16, 10]` di MNIST) karena di situlah seluruh mekanika dasar *forward pass*, *loss*, *backpropagation*, dan *SGD* dipelajari dari nol.

Setelah proyek MNIST selesai dan Anda paham cara gradien mengalir, berikut adalah lanjutan fase belajar bertahap menuju **AI Chat Model** menggunakan dataset ringan dari Hugging Face.

---

## Peta Besar Perjalanan Belajar

| Tahap | Proyek | Konsep Baru yang Dipelajari | Dataset Ringan (Hugging Face) |
| :--- | :--- | :--- | :--- |
| **Fase 0–6** *(Sekarang)* | Klasifikasi Angka (MLP) | Matriks, Sigmoid, MSE, Backprop, SGD | [`ylecun/mnist`](https://huggingface.co/datasets/ylecun/mnist) |
| **Fase 7** | Upgrade MNIST | ReLU, Softmax, Cross-Entropy Loss, Adam | [`ylecun/mnist`](https://huggingface.co/datasets/ylecun/mnist) |
| **Fase 8** | Text & Tokenizer | Character/BPE Tokenizer, Embedding Matrix | [`karpathy/tiny_shakespeare`](https://huggingface.co/datasets/karpathy/tiny_shakespeare) (~1 MB) |
| **Fase 9** | Mini Language Model (GPT) | Next-token prediction, Self-Attention ($Q,K,V$), Causal Mask | [`karpathy/tiny_shakespeare`](https://huggingface.co/datasets/karpathy/tiny_shakespeare) / [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) (ambil `[:5000]`) |
| **Fase 10** | Chat / Instruction Tuning (SFT) | Chat template (`User:` / `Assistant:`), Loss masking pada jawaban | [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k) atau [`unsloth/alpaca-cleaned`](https://huggingface.co/datasets/unsloth/alpaca-cleaned) |
| **Fase 11** | Inference & Chat Loop | Temperature, Top-k sampling, loop chat terminal | — |

---

## Penjelasan Tiap Fase Lanjutan

### Fase 7: Upgrade Fondasi (Softmax + Cross-Entropy + ReLU)
- **Kenapa perlu?** Model chat memprediksi ribuan kata/token sekaligus (*multi-class classification*). Di dunia nyata, LLM tidak memakai Sigmoid + MSE, melainkan **Softmax + Cross-Entropy Loss** (dan **ReLU/GELU** di hidden layer).
- **Latihan:** Modifikasi `network.py` proyek MNIST Anda untuk mengganti Sigmoid $\to$ ReLU dan MSE $\to$ Softmax + Cross-Entropy, lalu amati betapa jauh lebih cepat akurasinya naik.

### Fase 8: Dari Piksel ke Teks (Tokenization & Embeddings)
- **Konsep:** Komputer tidak membaca huruf, melainkan ID angka (`token_id`).
  - Mulai dari **Character-level Tokenizer** (ubah tiap karakter jadi angka `0..64` dengan Python dictionary sederhana) — ini masih bisa ditulis 100% di **NumPy murni**.
  - Pelajari **Embedding Lookup**: matriks $E \in \mathbb{R}^{V \times d}$ yang mengubah ID token menjadi vektor berdimensi $d$.
- **Dataset ringan:** [`karpathy/tiny_shakespeare`](https://huggingface.co/datasets/karpathy/tiny_shakespeare) (hanya ~1 MB teks, sangat cepat di CPU laptop).

### Fase 9: Mini Language Model (Next-Token Prediction & Attention)
- **Konsep:** Model belajar menebak token berikutnya dari deretan token sebelumnya:
  $$P(x_t \mid x_1, x_2, \dots, x_{t-1})$$
  Di sinilah Anda mempelajari **Self-Attention** ($Q, K, V$), **Causal Mask** (agar model tidak mengintip kata masa depan), dan **Transformer Block**.
- **Dataset ringan:**
  - [`karpathy/tiny_shakespeare`](https://huggingface.co/datasets/karpathy/tiny_shakespeare) (~1 MB) untuk latihan awal.
  - [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) — gunakan subset kecil saja untuk testing:
    ```python
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split="train[:5000]")
    ```
- **Catatan praktis:** Di tahap ini Anda sudah paham cara kerja *backpropagation* dari proyek MNIST. Anda bisa menulis *1-layer tiny Transformer* di NumPy untuk belajar konsepnya, lalu beralih ke PyTorch (autograd) agar training model bahasa tidak memakan waktu berjam-jam.

### Fase 10: Supervised Fine-Tuning (SFT) untuk AI Chat
- **Konsep:** *Base model* (Fase 9) hanya pandai melanjutkan cerita, belum bisa diajak tanya-jawab. Agar menjadi **AI Chat**, model dilatih ulang (SFT) dengan format percakapan/instruksi, misalnya:
  ```text
  ### User:
  Apa itu neural network?
  ### Assistant:
  Neural network adalah...
  ```
- **Dataset ringan dari Hugging Face untuk testing:**
  - [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (15.000 pasang instruksi-jawaban, ringan dan bersih).
  - [`unsloth/alpaca-cleaned`](https://huggingface.co/datasets/unsloth/alpaca-cleaned) (format instruksi–input–output yang rapi).
  - [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (ambil subset kecil seperti `split="train[:2000]"` untuk latihan percakapan multi-turn).

### Fase 11: Sampling & Terminal Chat Loop
- **Konsep:** Menghasilkan jawaban kata demi kata menggunakan *temperature* (mengatur kreativitas) dan *top-k sampling* (memilih dari $k$ kandidat token teratas), lalu membungkusnya dalam loop `input()` di terminal.

---

## Sumber Belajar Lanjutan (Bahasa Indonesia & Umum)

- **Lanjutan Zero to Hero (Andrej Karpathy):** Setelah selesai *micrograd*, seri yang sama membahas *makemore* (MLP & Bigram untuk teks) dan *nanoGPT* (membangun GPT dari nol).
- **Strategi Hemat Resource:** Saat mencoba dataset teks di Hugging Face, selalu gunakan slicing `split="train[:2000]"` atau `streaming=True` agar laptop tidak kehabisan RAM/storage.
