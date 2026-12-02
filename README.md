# Image Quality Assessment via Joint Modeling of Perceptual Sensitivity in a Dual-Branch Framework for Broadcast Applications

We proposed a full-reference image quality assessment (FR-IQA) model that compares a distorted image with its reference image. It uses a dual-branch architecture:

- A Lance-Williams distance branch with feature-adaptive gradient weighting to capture perceptually important local differences.
- A multi-scale feature-relation branch that compares similarity matrices within and across feature windows.

## Requirements

Install the minimum Python dependencies with:

```bash
pip install torch torchvision numpy
```

The model uses an ImageNet-pretrained ResNet-50 backbone. On first initialization, torchvision may download the corresponding pretrained weights if they are not already cached.

## Input and output

Call the model with the distorted patches first and the matching reference patches second:

```python
score = model(distorted, reference)
```

Both inputs must be RGB floating-point tensors with the following shape:

```text
[batch_size, num_patches, 3, height, width]
```

The distorted and reference tensors must have identical shapes and contain spatially aligned patch pairs. Input values should be in the `[0, 1]` range. A patch size of `224 x 224` is recommended.

The output has shape `[batch_size]`. Higher scores indicate greater similarity to the reference image and therefore better predicted image quality.

## Minimal usage example

Assuming `LWD_final.py` is located in the repository root:

```python
import torch

from LWD_final import LWD_M


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = LWD_M().to(device)
model.eval()

# Example input: one image pair containing one aligned 224 x 224 patch.
distorted = torch.rand(1, 1, 3, 224, 224, device=device)
reference = torch.rand(1, 1, 3, 224, 224, device=device)

with torch.no_grad():
    score = model(distorted, reference, as_loss=False)

print(score)
```
