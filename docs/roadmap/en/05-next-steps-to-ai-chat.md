# Phase 7–11: Bridging from Digit Classification to an AI Chat Model

The previous guides (`01` through `04`) focus on the **core foundation** (MLP `[784, 16, 16, 10]` on MNIST) because that is where you master *forward pass*, *loss*, *backpropagation*, and *SGD* from scratch.

Once your MNIST classifier works and you understand how gradients flow, here is the step-by-step continuation toward building a **mini AI Chat Model** using lightweight datasets from Hugging Face.

---

## Full Learning Map

| Stage | Project | New Concepts Learned | Lightweight HF Dataset |
| :--- | :--- | :--- | :--- |
| **Phase 0–6** *(Current)* | Digit Classification (MLP) | Matrices, Sigmoid, MSE, Backprop, SGD | [`ylecun/mnist`](https://huggingface.co/datasets/ylecun/mnist) |
| **Phase 7** | Upgrade MNIST | ReLU, Softmax, Cross-Entropy Loss, Adam | [`ylecun/mnist`](https://huggingface.co/datasets/ylecun/mnist) |
| **Phase 8** | Text & Tokenizer | Character/BPE Tokenizer, Embedding Matrix | [`karpathy/tiny_shakespeare`](https://huggingface.co/datasets/karpathy/tiny_shakespeare) (~1 MB) |
| **Phase 9** | Mini Language Model (GPT) | Next-token prediction, Self-Attention ($Q,K,V$), Causal Mask | [`karpathy/tiny_shakespeare`](https://huggingface.co/datasets/karpathy/tiny_shakespeare) / [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) (`[:5000]`) |
| **Phase 10** | Chat / Instruction Tuning (SFT) | Chat templates (`User:` / `Assistant:`), response loss masking | [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k) or [`unsloth/alpaca-cleaned`](https://huggingface.co/datasets/unsloth/alpaca-cleaned) |
| **Phase 11** | Inference & Chat Loop | Temperature, Top-k sampling, terminal chat loop | — |

---

## Step-by-Step Breakdown

### Phase 7: Upgrade the Foundation (Softmax + Cross-Entropy + ReLU)
- **Why?** Chat models predict across thousands of vocabulary tokens (*multi-class classification*). Modern LLMs use **Softmax + Cross-Entropy Loss** and **ReLU/GELU** instead of Sigmoid + MSE.
- **Exercise:** Modify your MNIST `network.py` to swap Sigmoid $\to$ ReLU and MSE $\to$ Softmax + Cross-Entropy, and observe how much faster accuracy climbs.

### Phase 8: From Pixels to Text (Tokenization & Embeddings)
- **Concepts:** Models process integer IDs (`token_id`), not raw characters.
  - Start with a **Character-level Tokenizer** (map each character to an integer `0..64` with a plain Python dictionary) — easily written 100% in **pure NumPy**.
  - Learn **Embedding Lookup**: a matrix $E \in \mathbb{R}^{V \times d}$ that maps each token ID to a $d$-dimensional vector.
- **Lightweight dataset:** [`karpathy/tiny_shakespeare`](https://huggingface.co/datasets/karpathy/tiny_shakespeare) (~1 MB of plain text, trains fast on CPU).

### Phase 9: Mini Language Model (Next-Token Prediction & Attention)
- **Concepts:** Train a model to predict the next token given previous tokens:
  $$P(x_t \mid x_1, x_2, \dots, x_{t-1})$$
  Here you learn **Self-Attention** ($Q, K, V$), **Causal Masking** (preventing the model from peeking at future tokens), and **Transformer Blocks**.
- **Lightweight datasets:**
  - [`karpathy/tiny_shakespeare`](https://huggingface.co/datasets/karpathy/tiny_shakespeare) (~1 MB) for initial experiments.
  - [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) — load only a small slice for local testing:
    ```python
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split="train[:5000]")
    ```
- **Practical note:** At this stage you already understand backpropagation from MNIST. You can write a tiny 1-layer Transformer in NumPy to cement the math, then switch to PyTorch autograd so multi-layer training doesn't take hours on CPU.

### Phase 10: Supervised Fine-Tuning (SFT) for AI Chat
- **Concepts:** A *base model* (Phase 9) only continues text—it doesn't answer questions yet. To turn it into a **Chat Model**, fine-tune it on formatted conversation/instruction pairs:
  ```text
  ### User:
  What is a neural network?
  ### Assistant:
  A neural network is...
  ```
- **Lightweight Hugging Face datasets for testing:**
  - [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (15,000 clean instruction–response pairs).
  - [`unsloth/alpaca-cleaned`](https://huggingface.co/datasets/unsloth/alpaca-cleaned) (cleaned instruction–input–output dataset).
  - [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (slice a small subset like `split="train[:2000]"` for multi-turn chat practice).

### Phase 11: Sampling & Terminal Chat Loop
- **Concepts:** Generate responses token-by-token using *temperature* (creativity control) and *top-k sampling* (sampling from the top $k$ probable tokens), wrapped in a terminal `input()` loop.

---

## Follow-Up Learning Resources

- **Andrej Karpathy — Neural Networks: Zero to Hero:** After *micrograd*, continue to *makemore* (character-level MLP & WaveNet) and *Let's build GPT: from scratch* (`https://www.youtube.com/watch?v=kCc8FmEb1nY`).
- **Resource-Saving Tip:** When experimenting with text datasets on Hugging Face, always slice with `split="train[:2000]"` or use `streaming=True` to keep RAM and disk usage small.
