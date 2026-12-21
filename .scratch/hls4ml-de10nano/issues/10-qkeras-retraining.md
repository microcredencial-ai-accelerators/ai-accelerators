# 8-bit retraining with QKeras

Type: prototype
Status: open
Blocked by: 04

## Question

Which QKeras settings retrain FC and CNN at 8 bits, starting from the `model.h5` weights, within 0.5 points of the float accuracy?

Decide the split between integer and fractional bits per layer, the activation widths, and the training schedule. Done when both retrained models are saved, convert with hls4ml, and match QKeras predictions in emulation.

## Comments

- From [the Python environment ticket](04-python-env-and-baseline.md): accept 96.55% or more for FC and 97.87% or more for CNN. The QKeras to hls4ml route works. Give `quantized_bits` an explicit `alpha=1`, as the trial did.
- From [the FC settings ticket](06-fc-direct-settings.md): build with `src/hls4ml/fixes.py` and reuse factor = number of inputs. The direct 8-bit build already reaches 97.10%, so retraining FC has little accuracy left to recover. Its value for the course is mainly the comparison.
