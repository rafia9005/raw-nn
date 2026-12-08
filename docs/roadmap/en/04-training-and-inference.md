# Phase 5 & 6: Training, Evaluation & Inference (`train.py`, `predict.py`)

**Goal:** Orchestrate the mini-batch SGD training loop, monitor generalization on validation data, persist trained weights, and run inference on unseen test data.

---

## 1. Phase 5 — Evaluation & Training Loop (`network.py` & `train.py`)

### A. Additional Methods in `network.py`
1. `Network.predict(X)`:
   - Run `activations, _ = self.forward(X)`
   - Return the highest-activation class index: `np.argmax(activations[-1], axis=1)` with shape `(N,)`.
2. `Network.evaluate(X, y_labels)`:
   - Compare `self.predict(X)` against integer `y_labels` (`0..9`):
     $$\text{Accuracy} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\left(\hat{y}_i = y_i\right)$$
3. `Network.save(filepath)` & `Network.load(filepath)`:
   - Save all `weights` and `biases` arrays to `.npz` using `np.savez` (e.g., keys `w0, w1, w2, b0, b1, b2`) so loading does not depend on `pickle`.

### B. Training Flow in `train.py`
For each epoch `1..epochs`:
1. Shuffle training order using a permutation index (`perm = np.random.permutation(len(X_train))`).
2. Slice `X_train[perm]` and `y_train[perm]` into mini-batches of size `batch_size`.
3. Call `net.update_mini_batch(X_batch, y_batch, lr)` for each mini-batch.
4. At the end of the epoch, compute `train_loss` and `val_acc = net.evaluate(X_val, y_val)` and print progress.
5. After all epochs finish, save the model to `model_weights.npz`.

### Recommended Starting Hyperparameters
For `[784, 16, 16, 10]` with **Sigmoid + MSE** (without the factor of 2 in the derivative):
- `epochs = 30`
- `batch_size = 10` (or `32`)
- `lr = 3.0` *(Sigmoid's maximum derivative is `0.25`, so a relatively large learning rate like `1.0–3.0` helps weights learn quickly under MSE)*

---

## 2. Phase 6 — Inference (`predict.py`)

`predict.py` runs standalone to evaluate the trained model:
1. Load `X_test` and `y_test` from `mnist_loader.py`.
2. Instantiate `Network([784, 16, 16, 10])` and load weights from `model_weights.npz`.
3. Compute and print overall accuracy on `X_test` (10,000 images).
4. Sample 5–10 random images from `X_test`, print the output activation vector (confidence per digit `0–9`), `argmax` prediction, and true label.

---

## 3. Phase 5 & 6 Verification Checklist

- [ ] Pre-training accuracy (epoch 0) is around `~10%` (random guess across 10 classes).
- [ ] `train_loss` decreases steadily over 30 epochs.
- [ ] Validation accuracy (`val_acc`) exceeds **`90%`** (a realistic target for `[784, 16, 16, 10]` Sigmoid + MSE is **~93%–95%**).
- [ ] `model_weights.npz` is saved and can be reloaded by `predict.py` without re-training.
- [ ] `X_test` accuracy is comparable to `val_acc` (typical gap `~0.5%–1.5%`).

---

## 4. Follow-Up Experiments (After Completing All Phases)

Once the baseline works, try changing one variable at a time to observe its effect:
1. Scale weight initialization by `1 / np.sqrt(n_in)`.
2. Compare `batch_size` values (`1` vs `10` vs `64` vs `256`).
3. Increase hidden layer width (e.g., `[784, 64, 64, 10]`) and observe accuracy vs. training time.
4. Replace Quadratic Cost (MSE) with Cross-Entropy Loss to see how it solves Sigmoid learning slowdown.
