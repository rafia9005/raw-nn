# Phase 5 & 6: Training, Evaluation & Inference (`train.py`, `predict.py`)

**Goal:** Orchestrate the mini-batch SGD training loop, monitor generalization on validation data, persist trained weights, and run inference on unseen test data.

---

## 1. Phase 5 — Evaluation, Persistence & Training Loop

### A. Additional Methods in `network.py`
Add these 4 methods to `Network`:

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
**Explanation:**
- `np.argmax(activations[-1], axis=1)` picks the digit index (`0–9`) with the highest output activation for each sample.
- `save` and `load` store weights and biases in `.npz` format (`w0, w1, w2, b0, b1, b2`) without relying on `pickle`.

### B. Training Script (`train.py`)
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

    print(f"Initial accuracy (before training): {net.evaluate(x_val, y_val) * 100:.2f}%")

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
    print("Model saved to model_weights.npz")


if __name__ == "__main__":
    main()
```
**Explanation:**
- `np.random.permutation(n_samples)` shuffles training samples at the start of every epoch so SGD does not memorize batch order.
- `lr = 3.0` is relatively large because Sigmoid's maximum derivative is `0.25`, and MSE without the `2` factor produces small gradients.

---

## 2. Phase 6 — Inference (`predict.py`)

```python
import numpy as np
from mnist_loader import load_data
from network import Network


def main():
    _, _, _, _, x_test, y_test = load_data()

    net = Network([784, 16, 16, 10])
    net.load("model_weights.npz")

    test_acc = net.evaluate(x_test, y_test)
    print(f"Test Set Accuracy (10,000 images): {test_acc * 100:.2f}%\n")

    indices = np.random.choice(len(x_test), size=5, replace=False)
    activations, _ = net.forward(x_test[indices])
    preds = np.argmax(activations[-1], axis=1)

    for idx, pred, probs in zip(indices, preds, activations[-1]):
        conf = probs[pred]
        print(f"Index {idx:4d} | Predicted: {pred} (activation: {conf:.4f}) | True: {y_test[idx]}")


if __name__ == "__main__":
    main()
```

---

## 3. Phase 5 & 6 Verification Checklist

Run `python train.py` then `python predict.py`:

- [ ] Pre-training accuracy (epoch 0) is around `~10%`.
- [ ] `Loss` decreases steadily across 30 epochs.
- [ ] `Val Acc` exceeds **`90%`** (a realistic target for `[784, 16, 16, 10]` Sigmoid + MSE is **~93%–95%**).
- [ ] `model_weights.npz` is created and loaded cleanly by `predict.py`.
- [ ] `Test Set` accuracy in `predict.py` is comparable to `Val Acc` (typical gap `~0.5%–1.5%`).

---

## 4. Follow-Up Experiments (After Completing All Phases)

1. Scale weight initialization by `1 / np.sqrt(n_in)`.
2. Compare `batch_size` values (`1` vs `10` vs `64` vs `256`).
3. Increase hidden layer width to `[784, 64, 64, 10]` and observe accuracy vs. training time.
4. Replace Quadratic Cost (MSE) with Cross-Entropy Loss to see how it solves Sigmoid learning slowdown.
