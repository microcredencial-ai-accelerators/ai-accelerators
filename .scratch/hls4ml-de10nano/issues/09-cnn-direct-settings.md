# CNN, converted directly: which settings fit?

Type: prototype
Status: resolved
Blocked by: 06

## Question

Which fixed-point widths and reuse factors let the directly converted CNN fit `5CSEBA6U23I7`, reach 50 MHz or more, and stay within 0.5 points of the float accuracy?

Follow the method from ticket 06. Watch the 2704-to-16 Dense layer: it holds 43,264 of the network's weights.

## Comments

- From [the go/no-go build](02-go-no-go-cyclone-v.md): `Flatten` creates a 43,264-bit value (2,704 x 16 bits), about a quarter of the chip's 167,640 registers for each registered copy. Check this first: it may decide whether the CNN fits. Patch the generated test program as `assets/go-no-go/gen.py` does.
- From [the Python environment ticket](04-python-env-and-baseline.md): accept 97.87% or more.
- From [the FC settings ticket](06-fc-direct-settings.md): `src/hls4ml/fixes.py` replaces the Dense layer and removes `Flatten`, so the 43,264-bit value above should disappear. It needs each Dense reuse factor to equal the layer's inputs (2704, 16). That path is untested for the CNN. The Conv2D layer also gets its weights by value, so watch compiler memory. DSPs will be tight: 26 for the Dense layers, and Conv2D needs 144 divided by its reuse factor.

## Answer

Resolved 2026-12-21. **The directly converted CNN fits, meets 50 MHz and stays within the accuracy limit**, using replacements for hls4ml's Dense and max-pooling layers.

### Settings

Built by [cnn_direct.py](../../../src/hls4ml/cnn_direct.py):

- Weights and biases: 8 bits. Integer bits: 2 (Conv2D), 1 and 2 (Dense), rounded and saturated.
- Activations: unsigned 8 bits. Integer bits: 1, then 5.
- Input and output: same format as the FC network.
- Reuse factors: 1 for Conv2D, the number of inputs for each Dense layer (2704, 16).
- Multipliers built from logic, not DSPs.

### Results

| Check | Result | Target |
|---|---|---|
| Accuracy, 10,000 images, emulation | 98.30% (float: 98.37%) | 97.87% |
| Exported IP in Questa, one at a time and back to back | Scores identical to emulation, 20 of 20 images each | |
| Clock, Quartus slowest corner | 62.4 MHz, all timing met | 50 MHz |
| ALMs | 7,606 of 41,910 (18%) | fits |
| RAM blocks | 118 of 553 (21%) | fits |
| DSPs | 0 of 112 | fits |
| IP-only latency, one image at a time | 2,825 cycles, 56.5 us at 50 MHz | |
| Back to back | one image every 2,704 cycles | |

The first Dense layer sets the pace: it handles its 2,704 inputs one per cycle. All 112 DSPs are free, so it could handle several per cycle if more speed is ever wanted. Not tried.

Build times: IP export 50 s, Quartus about 4 min. Compiler memory stayed under a 25 GB limit.

### Width comparison

| Weight / activation bits | Accuracy |
|---|---|
| 16 / 16 | 98.37% |
| 10 / 10 | 98.34% |
| **8 / 8** | **98.30%** |
| 8 / 6 | 98.31% |
| 6 / 8 | 98.38% |

All are within a few images of each other. 8 / 8 matches the FC network and the retrained build.

### Conv2D reuse factor

Quartus results:

| Conv2D reuse factor | Pooling | DSPs | ALMs | Slowest-corner clock | Cycles, one image | Images back to back |
|---|---|---|---|---|---|---|
| 9 | hls4ml | 42 | 50% | 76.7 MHz | 10,950 | **wrong scores** |
| 3 | hls4ml | 58 | 57% | 64.2 MHz | 23,358 | **wrong scores** |
| 1 | hls4ml | 0 | 44% | 60.3 MHz | 3,533 | **wrong scores** |
| **1** | **replaced** | **0** | **18%** | **62.4 MHz** | **2,825** | **correct** |

The compiler's early estimates were far off here (14% to 25% ALMs for the first three), so trust Quartus.

### Problems in hls4ml 1.3.1

[fixes.py](../../../src/hls4ml/fixes.py) works around them:

- **Wrong results when a second image starts before the first has finished.** Replacing the pooling layer alone corrected the scores at reuse factor 1, so pooling is a proven cause. The compiler report calls its loop "out of order", and says the same of Conv2D at reuse factors 3 and 9. Those were not tested with the new pooling, but `fixes.py` rejects them as a precaution. **Emulation does not show this problem.**
- With reuse factor 1, the oneAPI compiler crashes while assigning DSPs. `-Xsdsp-mode=prefer-softlogic` avoids it.
- The 43,264-bit `Flatten` value is gone, as it was for FC.

### For later tickets

Always test the exported IP with images back to back, using [latency.sh](../assets/latency.sh) and [compare.py](../assets/compare.py).

**Not checked:** anything on the board, and the full 10,000 images on the hardware version (only 20).
