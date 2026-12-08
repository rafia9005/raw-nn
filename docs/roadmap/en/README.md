# Learning Roadmap: Neural Network from Scratch (Python + NumPy)

This documentation is a self-study guide for building a Multi-Layer Perceptron (MLP) from scratch without any ML frameworks (no PyTorch, TensorFlow, or Scikit-Learn), using the **MNIST** dataset from Hugging Face (`ylecun/mnist`).

## Project Specifications

- **Architecture:** MLP `[784, 16, 16, 10]`
- **Activation:** Sigmoid
- **Loss Function:** Quadratic Cost (Mean Squared Error)
- **Optimizer:** Mini-batch Stochastic Gradient Descent (SGD)
- **Dataset:** [`ylecun/mnist`](https://huggingface.co/datasets/ylecun/mnist) (28x28 grayscale handwritten digits, 10 classes `0–9`)
- **Matrix Convention:** Batch-first / row-major `(batch_size, features)`

## Target Project Structure

```text
raw-nn/
├── data/
│   └── mnist.npz              # Local cache downloaded from Hugging Face
├── docs/
│   └── roadmap/
│       ├── en/                # English roadmap (this guide)
│       └── id/                # Indonesian roadmap
├── mnist_loader.py            # Fetch ylecun/mnist, normalize, one-hot encode, split
├── network.py                 # Network class: init, forward, loss, backprop, SGD
├── train.py                   # Training loop, mini-batching, evaluation, save weights
├── predict.py                 # Load saved weights & run inference on test data
└── model_weights.npz          # Saved weights & biases after training
```

## Environment Setup

The neural network core (`network.py`, `train.py`, `predict.py`) uses only the **Python standard library + `numpy`**. The `datasets` library is used once in `mnist_loader.py` to fetch `ylecun/mnist` and cache it locally as `data/mnist.npz`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy datasets
```

## Learning Phases

0. [Math Prerequisites (`requirement.md`)](./requirement.md)
   Linear Algebra, Calculus, and Probability topics mapped to each phase.
1. [Phase 0 — Dataset & Loader (`mnist_loader.py`)](./01-dataset-and-loader.md)
   Explore MNIST array shapes, pixel normalization, one-hot encoding, and `.npz` caching.
2. [Phase 1 & 2 — Architecture & Forward Pass (`network.py`)](./02-architecture-and-forward-pass.md)
   Weight/bias initialization for `[784, 16, 16, 10]`, Sigmoid activation, and forward signal propagation.
3. [Phase 3 & 4 — Loss, Backpropagation & SGD (`network.py`)](./03-loss-and-backpropagation.md)
   Quadratic Cost (MSE), gradient derivation via chain rule, mini-batch updates, and gradient checking.
4. [Phase 5 & 6 — Training, Evaluation & Inference (`train.py`, `predict.py`)](./04-training-and-inference.md)
   Epoch training loop, validation accuracy tracking, weight persistence, and test-set inference.
5. [Phase 7–11 — Next Steps to an AI Chat Model](./05-next-steps-to-ai-chat.md)
   Continuation map from MNIST classification to Softmax/Cross-Entropy, Tokenizers, Mini-GPT (Transformer), and SFT Chat using lightweight Hugging Face datasets.

## Self-Study Rules

- Do not move to the next phase until every **Verification Checklist** item in the current phase passes.
- Always print `.shape` whenever you are unsure about matrix multiplication dimensions.
- Keep code modular and avoid redundant comments that merely restate what variable or function names already express.

## Learning Resources (English)

Use these English resources mapped to each topic in the roadmap:

- **Dataset & NumPy Foundations (Phase 0–2):**
  - [NumPy Quickstart](https://numpy.org/doc/stable/user/quickstart.html) & [NumPy Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) — Essential for matrix multiplication and bias addition.
  - [Hugging Face Datasets Docs](https://huggingface.co/docs/datasets/) & [`ylecun/mnist`](https://huggingface.co/datasets/ylecun/mnist) — Fetching and caching the MNIST dataset.
- **Intuition for `[784, 16, 16, 10]` + Sigmoid + MSE (Phase 1–4):**
  - [3Blue1Brown — Neural Networks Series (Web)](https://www.3blue1brown.com/topics/neural-networks)
  - [3Blue1Brown — Neural Networks (YouTube Playlist)](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) — Watch Chapters 1–4 (*But what is a neural network?*, *Gradient descent*, *Backpropagation intuitively*, and *Backpropagation calculus*). Uses the exact `[784, 16, 16, 10]` MNIST setup.
- **Backpropagation, Gradient Checking & From-Scratch Coding (Phase 3–5):**
  - [Andrej Karpathy — Building micrograd (YouTube)](https://www.youtube.com/watch?v=VMj-3S1tku0) — Step-by-step video coding backpropagation and an MLP from scratch in Python (*Neural Networks: Zero to Hero*, Part 1).
  - [Stanford CS231n — Backpropagation Notes](https://cs231n.github.io/optimization-2/) — Intuitive explanation of backward gradient flow and the chain rule.
  - [Stanford CS231n — Gradient Checks](https://cs231n.github.io/neural-networks-3/#gradcheck) — How to verify analytical gradients with finite differences.
  - [Andrej Karpathy — Neural Networks: Zero to Hero (GitHub)](https://github.com/karpathy/nn-zero-to-hero) — Companion notebooks and exercises.

