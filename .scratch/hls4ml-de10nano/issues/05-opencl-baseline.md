# Collect the OpenCL reference numbers

Type: task
Status: resolved

## Question

What accuracy, latency and FPGA resources do the four OpenCL designs (FC and CNN, fp32 and int8) achieve?

Only FC fp32 is recorded today: 97.05%, 0.359 ms kernel time. The user supplies or reruns the rest, because `aoc` is not on this PC. For each design, record accuracy over 10,000 images, kernel time, end-to-end time, logic, DSPs, RAM blocks and clock.

Also settle which int8 CNN is the reference: the committed `cnn_int.cl` or the uncommitted `cnn_int8.cl`.

## Numbers received (2026-12-22)

From the user's own runs. "Latency" is the user's column "Latency (ms) over 10000". Resource percentages are of the whole FPGA (41,910 ALMs, 553 RAM blocks, 112 DSPs) and include the OpenCL board logic.

| Design | Accuracy | Latency (ms) | ALMs | RAM blocks | DSPs |
|---|---|---|---|---|---|
| FC fp32, software (ARM) | 97.05% | 0.485 | | | |
| CNN fp32, software (ARM) | 98.37% | 0.959 | | | |
| FC int, PTQ in software | 90.40% | | | | |
| CNN int, PTQ in software | 98.40% | | | | |
| FC fp32 | 97.05% | 28.598 | 9,060 (21.6%) | 163 (29.5%) | 5 (4.5%) |
| FC fp32, unroll 4 | 97.05% | 0.377 | 15,091 (36.0%) | 196 (35.4%) | 14 (12.5%) |
| FC fp32, unroll 8 | 97.05% | **0.171** | 23,638 (56.4%) | 232 (42.0%) | 26 (23.2%) |
| CNN fp32 | 98.37% | 4.616 | 22,171 (52.9%) | 349 (63.1%) | 8 (7.1%) |
| CNN fp32, unroll 4 | 98.37% | **0.755** | 25,380 (60.6%) | 292 (52.8%) | 17 (15.2%) |
| FC int | 97.06% | 0.478 | 13,048 (31.1%) | 155 (28.0%) | 11 (9.8%) |
| FC int, unroll 8 | 97.06% | **0.172** | 16,050 (38.3%) | 198 (35.8%) | 53 (47.3%) |
| FC int, fixed point | 97.06% | 0.501 | 8,982 (21.4%) | 154 (27.8%) | 17 (15.2%) |
| CNN int | 92.99% | **0.390** | 17,157 (40.9%) | 298 (53.9%) | 29 (25.9%) |

## Findings (2026-12-24)

- **Latency is kernel time.** Each OpenCL host (`src/opencl/host/main_*.cpp`) reads `CL_PROFILING_COMMAND_START/END` of the kernel events (conv plus head for the CNN) and averages over all 10,000 images. Normalising, `clEnqueueWriteBuffer` and `clEnqueueReadBuffer` are not counted. The ARM-only programs (`src/opencl/cpu/main_*_cpu.cpp`, added by the user) time only the forward pass with `std::chrono`, also averaged. Both compare with the hls4ml wrapper's start-to-scores counter (tutorial, section 8).
- **Which int8 CNN:** the user confirmed 92.99% is the committed `cnn_int.cl`.
- **FC int, 90.40% in software:** not reproducible. The TFLite model `saved_model/mnist_fc_int8_ptq/model_int8.tflite` gives 97.06% on the 10,000 test images, and `src/opencl/cpu/main_fc_i8_cpu.cpp` with `weights/fc_int` also gives 97.06% on the PC, the same as the FPGA. The notebook's saved outputs mix runs (a CNN model summary next to the FC's float accuracy), so its printed numbers cannot be trusted as a pair. A 32-bit `long` on the ARM (the CPU program multiplies in `long`) would give 10%, so that is not the source either.
- **CNN int, 92.99% on the FPGA vs 98.37% in software: a bug in the OpenCL int CNN.** TFLite quantizes the Conv2D weights **per output channel** (16 scales, 0.0017 to 0.0051), but `weights/cnn_int/quant_params_cnn_int.h` keeps only channel 0's scale, and `main_cnn_int.cpp` computes one requantization multiplier (`M0`) for all 16 channels. Channels 1 to 15 are rescaled wrongly. A bit-faithful copy of the kernel's integer arithmetic (`assets/opencl-int-check/cnn_int_emu.py`) gives **92.99%** with one scale, exactly the FPGA result, and **98.37%** with the 16 scales, the same as TFLite. The Dense layers use one scale per tensor, which is why the int FC is not affected.
  - Fix, if wanted (in the user's OpenCL code, not done here): export the 16 conv scales, compute 16 `(mult, shift)` pairs on the host, and pass them to `cnn16_conv_relu_pool_int8` as a small buffer indexed by `oc`. The kernel otherwise stays the same.
- `assets/opencl-int-check/tfl_eval.py` evaluates both TFLite models. Run both scripts from the repo root with `src/hls4ml/.venv/bin/python`.

## Answer (2026-12-24)

All OpenCL reference numbers are recorded above. Latency is kernel time (compare with the hls4ml start-to-scores counter); the 92.99% of the int CNN is a per-channel scale bug in its host program; the 90.40% FC software figure is not reproducible (97.06% from the same model).

**Kernel clocks**, from `acl_quartus_report.txt` in the user's `aoc` build folders (`src/opencl/output/`, not committed). `build_kernel.sh` runs `aoc` without `-fmax`, so each kernel runs at the clock its fitter reached:

| Design | Kernel fmax (actual clock) | Resources in the report |
|---|---|---|
| FC fp32 | 135.88 MHz | 9,060 ALMs, 163 RAM blocks, 5 DSPs |
| FC fp32, unroll 4 | 135.98 MHz | 15,091 ALMs, 196 RAM blocks, 14 DSPs |
| CNN fp32 | 136.22 MHz | 22,171 ALMs, 349 RAM blocks, 8 DSPs |

The resources match the user's table. The other six designs (FC fp32 unroll 8, CNN fp32 unroll 4, and the int ones) have no build folder on this PC; with the same tools and settings they are likely near 136 MHz too, but that is not measured. So the OpenCL kernels run about 2.7 times faster clocks than the hls4ml designs (50 MHz).

`src/opencl/output/` also holds a stray folder named `fc_fp32\u200b.aocx` (with an invisible zero-width space in its name): an `aoc` project folder from a build whose output name was mistyped.
