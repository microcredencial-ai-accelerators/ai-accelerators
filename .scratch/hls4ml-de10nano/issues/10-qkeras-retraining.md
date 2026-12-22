# 8-bit retraining with QKeras

Type: prototype
Status: resolved
Blocked by: 04

## Question

Which QKeras settings retrain FC and CNN at 8 bits, starting from the `model.h5` weights, within 0.5 points of the float accuracy?

Decide the split between integer and fractional bits per layer, the activation widths, and the training schedule. Done when both retrained models are saved, convert with hls4ml, and match QKeras predictions in emulation.

## Comments

- From [the Python environment ticket](04-python-env-and-baseline.md): accept 96.55% or more for FC and 97.87% or more for CNN. The QKeras to hls4ml route works. Give `quantized_bits` an explicit `alpha=1`, as the trial did.
- From [the FC settings ticket](06-fc-direct-settings.md): build with `src/hls4ml/fixes.py` and reuse factor = number of inputs. The direct 8-bit build already reaches 97.10%, so retraining FC has little accuracy left to recover. Its value for the course is mainly the comparison.
- From [the CNN settings ticket](09-cnn-direct-settings.md): build the CNN with `src/hls4ml/fixes.py` and Conv2D reuse factor 1. The direct 8-bit CNN already reaches 98.30%. After building, compare the exported IP with emulation on images sent back to back.

## Answer

Resolved 2026-12-22. **Both networks retrained at 8 bits beat their float originals, and the hls4ml builds match QKeras exactly on all 10,000 test images.**

### Settings

From [qkeras_retrain.py](../../../src/hls4ml/qkeras_retrain.py):

- Same layers as the originals. Weights and biases use `quantized_bits(8, i, alpha=1)`, activations `quantized_relu(8, i)`.
- Integer bits as in the direct builds: FC weights 0/1/0 plus sign, activations 4/5. CNN weights 1/0/1 plus sign, activations 1/5.
- Training starts from the `model.h5` weights, on images scaled like the hardware input (pixel/256). Adam, learning rate 1e-4 with cosine decay, 4 epochs, batch 128, seed 0. About 10 s per network on the CPU.
- Saved as `saved_model/mnist_fc_hls4ml_qat/model.h5` and `saved_model/mnist_cnn_hls4ml_qat/model.h5`.

### Accuracy, 10,000 test images

| | Float | 8-bit, before retraining (QKeras) | 8-bit, retrained (QKeras) | hls4ml emulation | Same digit as QKeras |
|---|---|---|---|---|---|
| FC | 97.05% | 97.11% | **97.81%** | 97.81% | 10,000 of 10,000 |
| CNN | 98.37% | 98.30% | **98.51%** | 98.51% | 10,000 of 10,000 |

The 8-bit model already matches float before retraining, so most of the gain probably comes from the 4 extra epochs, not from adapting to 8 bits. A float model trained for 4 more epochs was not tried, so this is not certain.

### Hardware, Quartus slowest corner

| | ALMs | RAM blocks | DSPs | Clock | Cycles per image | Back to back in Questa |
|---|---|---|---|---|---|---|
| FC | 14,813 (35%) | 52 | 106 (95%) | 66.9 MHz | 893 | 20 of 20 identical to emulation |
| CNN | 8,462 (20%) | 118 | 0 | 61.0 MHz | 2,825 | 20 of 20 identical to emulation |

Same input and output format as the direct builds: raw pixel bytes in, ten 16-bit scores with 9 fractional bits out.

### Things to know

- **Layer names differ from the direct builds**, so settings keyed by name did not apply at first. The input arrived as 16 bits, and that doubled the width of every first-layer multiplication. The FC estimate then showed 170 DSPs instead of 106. `build()` now takes the input and output layers by position.
- The IP's pipe names differ too: `Input1PipeID` here, `Flatten2InputPipeID` or `Conv2DInputPipeID` in the direct builds.
- With hls4ml's `quantized_relu`, rounding is `AC_RND_CONV`, and the scores still match QKeras.

**Not checked:** anything on the board, and the full 10,000 images on the hardware versions (only 20).
