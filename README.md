# Vision Transformer (ViT) — From Scratch on MNIST

A clean, minimal implementation of the **Vision Transformer (ViT)** architecture built entirely from scratch in PyTorch, trained on the MNIST handwritten digit dataset.

## Results

| Metric | Value |
|---|---|
| Train Accuracy (Epoch 10) | 94.46% |
| **Validation Accuracy** | **94.82%** |
| Val Loss | 0.1753 |

---

## Architecture

The model follows the original ViT paper with three core components:

### 1. Patch Embedding
- Input images (28×28) are split into **16 non-overlapping patches** (7×7 each)
- A `Conv2D` layer (kernel=7, stride=7) projects each patch into a 25-dim embedding
- Output shape: `[B, 16, 25]`

### 2. Transformer Encoder (×2 blocks in series)
Each block contains:
- `LayerNorm` → `MultiHeadAttention` (5 heads) → residual connection
- `LayerNorm` → `MLP` (Linear → GELU → Linear) → residual connection

### 3. MLP Classification Head
- A learnable **CLS token** is prepended to the patch sequence
- Positional embeddings are added to all tokens
- After transformer blocks, the CLS token is passed through a final `LayerNorm` + `Linear` layer for 10-class classification

---

## Hyperparameters

| Parameter | Value |
|---|---|
| Image Size | 28×28 |
| Patch Size | 7×7 |
| Number of Patches | 16 |
| Embedding Dim | 25 |
| Attention Heads | 5 |
| Transformer Blocks | 2 |
| MLP Hidden Nodes | 64 |
| Batch Size | 64 |
| Learning Rate | 1e-4 |
| Epochs | 10 |
| Optimizer | Adam |
| Loss | CrossEntropyLoss |

---

## Setup & Usage

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/vision-transformer-mnist.git
cd vision-transformer-mnist
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
Open `Vision_Transformer.ipynb` in Jupyter or Google Colab.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1iHJfYYiJKYO3jMeqDYW9zwKQmQaPNqL_)

---

## Tech Stack

- **PyTorch** — model building & training
- **torchvision** — MNIST dataset
- **Google Colab** — T4 GPU training

---

## References

- [An Image is Worth 16x16 Words — Dosovitskiy et al. (2020)](https://arxiv.org/abs/2010.11929)
- [PyTorch MultiheadAttention docs](https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html)

---

## Author

**Kunwar Himitesh Sahai**  
B.Tech ECE @ IIIT Ranchi  
[LinkedIn](https://linkedin.com/in/kunwar-himitesh-sahai) • [Email](mailto:himitesh007@gmail.com)
