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
| Flatten | `(N, 28, 28)` | `(N, 784)` | Reshape each 2D image matrix into a 1D vector (`reshape(-1, 784)`) |
| Normalize | `uint8 [0, 255]` | `float64 [0.0, 1.0]` | Divide pixel values by `255.0` to prevent Sigmoid saturation |
| One-Hot Encoding | `(N,)` integer `0..9` | `(N, 10)` binary | Example: label `3` becomes `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]` |
| Train/Val Split | `60,000` train | `50,000` train, `10,000` val | Validation set monitors per-epoch accuracy without touching `test` |

---

## 3. Step-by-Step Implementation (`mnist_loader.py`)

### Step 1: Download & Cache to `.npz`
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
**Explanation:**
- `from datasets import load_dataset` is placed inside the function so it is only imported when `data/mnist.npz` does not exist yet.
- `np.stack(...)` combines 60,000 `28x28` PIL images into a single 3D `uint8` array of shape `(60000, 28, 28)`.
- `np.savez_compressed` stores all 4 arrays into a single compressed `.npz` file.

### Step 2: One-Hot Encoding
```python
def one_hot_encode(labels, num_classes=10):
    return np.eye(num_classes, dtype=np.float64)[labels]
```
**Explanation:**
- `np.eye(10)` builds a `10x10` identity matrix.
- Indexing it with `labels` (`[labels]`) selects the corresponding row for each digit, producing an `(N, 10)` matrix.

### Step 3: Load, Flatten, Normalize & Split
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
**Explanation:**
- `.reshape(-1, 784)` flattens `28x28` into `784`, letting NumPy infer the row count automatically via `-1`.
- `/ 255.0` scales pixel intensities to `[0.0, 1.0]`.
- `y_train` is one-hot encoded `(50000, 10)` for MSE loss during training, while `y_val` and `y_test` remain integer arrays `(10000,)` for fast comparison with `np.argmax`.

---

## 4. Phase 0 Verification Checklist

Run the verification script below:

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
print("Phase 0 passed!")
```

- [ ] `data/mnist.npz` is created on the first `load_data()` call.
- [ ] All `assert` statements above pass without errors.
- [ ] A second `load_data()` call loads instantly from local cache.
