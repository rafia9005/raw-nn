# Phase 0: Dataset & Loader (`mnist_loader.py`)

**Goal:** Understand the shape of MNIST image data, flattening 2D images into 1D vectors, pixel normalization, and one-hot label representation.

---

## 1. Data Source: `ylecun/mnist`

The dataset on Hugging Face (`https://huggingface.co/datasets/ylecun/mnist`) contains:
- **Train split:** 60,000 images (`28 x 28` grayscale pixels `0–255`, labels `0–9`)
- **Test split:** 10,000 images (`28 x 28` grayscale pixels `0–255`, labels `0–9`)

Because Hugging Face hosts this dataset in Parquet format, the cleanest approach is:
1. Download once using `datasets.load_dataset("ylecun/mnist")`.
2. Convert to NumPy arrays and save to `data/mnist.npz` via `np.savez_compressed`.
3. On subsequent runs, `mnist_loader.py` reads directly from `data/mnist.npz` with no internet connection or `datasets` dependency needed at runtime.

---

## 2. Required Data Transformations

| Step | Input | Output | Explanation |
| :--- | :--- | :--- | :--- |
| Flatten | `(N, 28, 28)` | `(N, 784)` | Reshape each 2D image matrix into a 1D vector (`reshape(N, 784)`) |
| Normalize | `uint8 [0, 255]` | `float64 [0.0, 1.0]` | Divide pixel values by `255.0` to prevent Sigmoid saturation |
| One-Hot Encoding | `(N,)` integer `0..9` | `(N, 10)` binary | Example: label `3` becomes `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]` |
| Train/Val Split | `60,000` train | `50,000` train, `10,000` val | Validation set monitors per-epoch accuracy without touching `test` |

---

## 3. Function Specifications in `mnist_loader.py`

1. `download_and_cache_mnist(cache_path="data/mnist.npz")`
   - Check if `cache_path` exists. If not, create its parent directory, load `"ylecun/mnist"`, convert `ds["train"]` and `ds["test"]` into NumPy arrays (`images` and `labels`), and save with `np.savez_compressed`.
2. `one_hot_encode(labels, num_classes=10)`
   - Return a `(len(labels), num_classes)` matrix of `float64` (tip: `np.eye(num_classes)[labels]`).
3. `load_data(cache_path="data/mnist.npz", val_size=10000)`
   - Call `download_and_cache_mnist(cache_path)` if the file does not exist.
   - Load `X_train_full`, `y_train_full`, `X_test`, `y_test` from `.npz`.
   - Flatten and normalize `X` to `[0.0, 1.0]`.
   - Split the last (or first) `val_size` samples from train into `X_val, y_val`.
   - Return:
     - `X_train`: `(50000, 784)`
     - `y_train`: `(50000, 10)` (one-hot)
     - `X_val`: `(10000, 784)`
     - `y_val`: `(10000,)` (integer labels for evaluation)
     - `X_test`: `(10000, 784)`
     - `y_test`: `(10000,)` (integer labels for evaluation)

---

## 4. Phase 0 Verification Checklist

Run a quick script or Python REPL to verify all items below evaluate to `True`:

- [ ] `data/mnist.npz` is created on the first `load_data()` call.
- [ ] `X_train.shape == (50000, 784)` and `y_train.shape == (50000, 10)`.
- [ ] `X_val.shape == (10000, 784)` and `y_val.shape == (10000,)`.
- [ ] `X_test.shape == (10000, 784)` and `y_test.shape == (10000,)`.
- [ ] `X_train.dtype == np.float64`, `X_train.min() == 0.0`, and `X_train.max() == 1.0`.
- [ ] `np.all(y_train.sum(axis=1) == 1.0)` and `np.argmax(y_train[:5], axis=1)` matches the original labels.
- [ ] A second `load_data()` call loads instantly from local cache.
