# Vision Transformer (ViT) from Scratch — MNIST (PyTorch)

A minimal **Vision Transformer (ViT)** implemented *from scratch* in **PyTorch**, trained on **MNIST**.  
Everything (patch embedding, CLS token, positional embeddings, Transformer encoder blocks, and MLP head) is implemented directly using `torch.nn` modules.

---

## What’s inside

### Model architecture (high level)
- **Patch embedding**: `Conv2d` with `kernel_size = stride = patch_size` to turn an image into a sequence of patch tokens
- **[CLS] token**: learnable classification token appended to the token sequence
- **Positional embedding**: learnable position encodings added to tokens
- **Transformer encoder blocks** (repeated):
  - LayerNorm → Multi-Head Self Attention → residual
  - LayerNorm → MLP (GELU) → residual
- **Classification head**: LayerNorm → Linear → logits for 10 classes

### Dataset
- **MNIST**, automatically downloaded to `./data`
- Transform: `transforms.ToTensor()` (no normalization by default)

---

## Quickstart

### 1) Create environment & install dependencies
> Install PyTorch the way you prefer (CPU/GPU). Then install the remaining packages.

```bash
pip install torchvision matplotlib numpy
# PyTorch install depends on your system (CPU/GPU). See the official PyTorch install command for your setup.
