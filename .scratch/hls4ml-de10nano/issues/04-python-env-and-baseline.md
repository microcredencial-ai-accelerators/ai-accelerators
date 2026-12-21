# Pinned Python environment and accuracy baseline

Type: task
Status: resolved
Blocked by: 01

## Question

Which pinned package set loads both `model.h5` files, converts them with hls4ml 1.3.1, and also runs QKeras?

Start from Python 3.10, TensorFlow 2.11.0, Keras 2.11.0 and NumPy 1.26.4.

Done when there is a lock file, the float accuracy of FC and CNN on all 10,000 test images is recorded, and both models convert without Softmax. These float accuracies are the reference for the 0.5-point limit.

## Answer

Resolved 2026-12-21. One Python 3.10.21 environment covers loading, conversion and QKeras.

**Pinned set:** hls4ml 1.3.1, TensorFlow and Keras 2.11.0, NumPy 1.26.4, QKeras 0.9.0, tensorflow-model-optimization 0.7.5, quantizers 1.2.2. TensorFlow, Keras and NumPy match the repo's own pins. Direct dependencies are in [requirements.in](../../../src/hls4ml/requirements.in), the full lock with hashes in [requirements.txt](../../../src/hls4ml/requirements.txt).

Install, from the repo root:

```bash
source .scratch/hls4ml-de10nano/assets/env.sh
python3.10 -m venv src/hls4ml/.venv
src/hls4ml/.venv/bin/pip install --require-hashes -r src/hls4ml/requirements.txt
```

This was done from scratch and works (1.9 GB, git-ignored).

**Reference accuracies**, float model, all 10,000 test images, from [baseline.py](../../../src/hls4ml/baseline.py):

| Model | Float accuracy | Lowest accepted (0.5 points less) |
|---|---|---|
| FC | 97.05% (9,705) | 96.55% |
| CNN | 98.37% (9,837) | 97.87% |

FC matches the documented figure. Pixels are scaled to 0..1 (divided by 255), as in training, so the board must do the same.

**Conversion:** both models convert without Softmax. Removing it changed none of the 10,000 predictions.

**Also checked, with small samples:**

- A small 8-bit QKeras CNN was trained, saved, reloaded, converted and emulated. Same digit as QKeras on 500 of 500 images.
- The real FC model at `fixed<16,6>` compiles for emulation in 15 s. Same digit as Keras on 200 of 200 images, though scores differ by up to 0.62.

**Not checked:** emulation of the real CNN, accuracy of any fixed-point version over the full test set, hardware builds of the real models.
