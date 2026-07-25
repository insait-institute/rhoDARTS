# Recovered MNIST images

Recovered (reconstructed) images from the image-initialization experiments.

Each file here is the `recovered_images.pt` entry of one artifact version, i.e. the reconstruction produced by a single experiment run.

## File naming

```
img-<digit>-<num_qubits>-qubit-<search>-hu_<version>.pt
```

| field         | meaning                                                        |
|---------------|---------------------------------------------------------------|
| `<digit>`     | MNIST digit 0-9                                                |
| `<num_qubits>`| `6` → 8×8 image, `8` → 16×16 image                             |
| `<search>`    | `q` = qDARTS (QDARTS); absent = ρDARTS (RhoDARTS)              |
| `<version>`   | repetition index `v0`, `v1`, `v2` (3 repetitions per setting)  |

Examples:
- `img-5-6-qubit-hu_v0.pt`   → digit 5, 6 qubits (8×8), ρDARTS, repetition 0
- `img-6-8-qubit-q-hu_v2.pt` → digit 6, 8 qubits (16×16), qDARTS, repetition 2

There are **120 files** = 10 digits × {6, 8} qubits × {ρDARTS, qDARTS} × 3 reps.

Note: `v0`/`v1`/`v2` are repetition indices assigned locally. On wandb the
underlying artifact versions did not always start at `v0` (some settings were
re-logged, giving tags like `v3`/`v4`/`v5`); those have been reindexed here to
`v0`/`v1`/`v2` in ascending version order so every setting is labelled uniformly.

## File contents

`best-reconstruction.pdf` displays the recovered images reflecting the highest fidelities found in our experiments.

Each `.pt` file holds a single 2-D `torch.Tensor` — the recovered image,
normalized to roughly `[0, 1]`:

- 6-qubit settings → shape `(8, 8)`
- 8-qubit settings → shape `(16, 16)`
- dtype `float32`. The tensors were saved with `requires_grad=True`, so call
  `.detach()` before converting to NumPy or plotting.

## Reading a file

```python
import torch
import matplotlib.pyplot as plt

img = torch.load("img-5-6-qubit-hu_v0.pt", weights_only=True).detach()
print(img.shape)                      # torch.Size([8, 8])

plt.imshow(img.numpy(), cmap="gray", vmin=0, vmax=1)
plt.axis("off")
plt.show()
```

Load every file into a dict keyed by artifact name:

```python
import glob, os, torch

recovered = {
    os.path.basename(p)[:-3]: torch.load(p, weights_only=True).detach()
    for p in glob.glob("data/recovered_mnist_images/*.pt")
}
```