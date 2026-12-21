# FC, converted directly: which settings fit?

Type: prototype
Status: resolved
Blocked by: 02, 04

## Question

Which fixed-point widths and reuse factors let the directly converted FC network fit `5CSEBA6U23I7`, reach 50 MHz or more, and stay within 0.5 points of the float accuracy?

Find the widths in emulation first, then compare a few reuse factors using reports, then confirm the best with a full Quartus compile. Leave room for the ARM wrapper.

## Comments

- From [the go/no-go build](02-go-no-go-cyclone-v.md): `Flatten` creates a 12,544-bit value (784 pixels x 16 bits) inside the design. Check its register cost in the first resource report, before tuning anything else. Patch the generated test program as `assets/go-no-go/gen.py` does.
- From [the Python environment ticket](04-python-env-and-baseline.md): accept 96.55% or more. `fixed<16,6>` agreed with Keras on 200 of 200 images in emulation, so it is a reasonable starting width. Emulation is fast enough (0.65 s for 200 images) to test all 10,000. Reuse `load_without_softmax`, `load_test_set` and `convert` from `src/hls4ml/baseline.py`.

## Answer

Resolved 2026-12-21. **The directly converted FC network fits, meets 50 MHz and loses no accuracy**, using a replacement for hls4ml's Dense layer.

### Settings

Built by [fc_direct.py](../../../src/hls4ml/fc_direct.py):

- Weights and biases: 8 bits. Integer bits: 1, 2, 1 for the three layers, rounded and saturated.
- Activations: unsigned 8 bits. Integer bits: 4, then 5.
- Input: the raw pixel byte, read by the IP as pixel/256. The ARM needs no conversion.
- Output: ten signed 16-bit scores with 9 fractional bits, digit 0 in the lowest bits.
- Reuse factor: the number of inputs of each layer (784, 64, 32).

### Results

| Check | Result | Target |
|---|---|---|
| Accuracy, 10,000 images, emulation | 97.10% (float: 97.05%) | 96.55% |
| Exported IP in Questa | Scores identical to emulation, 20 of 20 images | |
| Clock, Quartus slowest corner | 74.7 MHz, all timing met | 50 MHz |
| ALMs | 12,601 of 41,910 (30%) | fits |
| RAM blocks | 52 of 553 (9%) | fits |
| DSPs | **106 of 112 (95%)** | fits |
| IP-only latency, first image after idle / following | 891 cycles, 17.8 us at 50 MHz | |
| Back to back | one image every 784 cycles | |

The very first image after reset took 1,091 cycles in the test, because it offered pixels before the IP had started. The latency is a simulation result for an input that is always ready. On the board, the ARM's transfer speed will probably set the pace.

Build times: IP export 35 s, Quartus about 6 min.

### Width comparison

| Weight / activation bits | Accuracy |
|---|---|
| 16 / 16 | 97.05% |
| 12 / 12 | 97.05% |
| 10 / 10 | 97.08% |
| 8 / 10 | 97.11% |
| **8 / 8** | **97.10%** |
| 6 / 8 | 96.94% |

Differences of a few hundredths are a few images, not real gains. 8 / 8 was chosen because it meets the target with room to spare and matches the 8-bit retrained build.

### Why reuse factors were not compared

The plan was to compare several. The input arrives one pixel per cycle, so 784 cycles is the shortest possible time for the first layer, and a reuse factor of 784 already achieves it. A smaller one would also need at least 128 multipliers, and the chip has 112 DSPs.

### Problems in hls4ml 1.3.1

[fixes.py](../../../src/hls4ml/fixes.py) works around them. hls4ml's own Dense layer could not be built for this network:

- Weights of large layers are padded, but the array is declared at the unpadded size. It does not compile.
- Weights are passed by value into each task. The compiler used more than 88 GB of memory before it was stopped.
- The weights are split into thousands of tiny memory banks. Of the layouts tried, those that compiled needed 2,787 to 4,160 RAM blocks, and others crashed the compiler.

The replacement layer handles one input value per cycle with a separate weight table per neuron. It also removes the 12,544-bit `Flatten` value noted in the comments above.

### For later tickets

- **DSPs are the tight resource.** Each multiplier takes a whole DSP, so only 6 are left. The ARM wrapper should not need any.
- **Hold timing needs a rule** in the Quartus constraints. See `set_min_delay` in [quartus.sh](../assets/go-no-go/quartus.sh).
- **Limit compiler memory** with `ulimit -v`, as [report.sh](../assets/fc-direct/report.sh) does. A bad design can exhaust the PC.

**Not checked:** anything on the board, and the full 10,000 images on the hardware version (only 20).

Trial scripts: [assets/fc-direct](../assets/fc-direct/).
