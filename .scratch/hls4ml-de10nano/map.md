# MNIST on the DE10-Nano with hls4ml

Label: wayfinder:map

## Destination

Both MNIST networks (FC and CNN) run on the DE10-Nano through hls4ml, driven by ARM Linux. Each is built twice: converted directly, and retrained at 8 bits. All four builds fit the FPGA, run at 50 MHz or more, and stay within 0.5 points of the float model's accuracy on the 10,000 test images. They are compared with the OpenCL fp32 and int8 kernels and documented as course Module 4.4.

## Notes

**This map includes execution.** The destination is a working system, so tickets may build things as well as decide them.

Skills: `grilling` and `domain-modeling` for discussions, `prototype` for trial builds, `research` for outside facts.

### Settled while charting (2026-12-21)

- **Compiler:** hls4ml 1.3.1, `oneAPI` backend, oneAPI 2024.2.x with its matching FPGA support package. All pinned. Changed from 2025.0 on 2026-12-21 so the installed Quartus Standard 22.1 can be used. Fallbacks, in order: oneAPI 2025.0 with Quartus Standard 23.1std, then Intel HLS Compiler Pro with hls4ml's `Quartus` backend.
- **Quartus:** prove the flow with the installed Standard 22.1std.1 (build 917) plus Cyclone V device files, then test Lite. Pro 22.4 is not used: Intel does not list Cyclone V for it.
- **Install:** directly on the PC. If Ubuntu 24.04 causes failures, move to an Ubuntu 22.04 container.
- **Order:** FC first, then CNN.
- **Direct conversion:** existing `model.h5` weights converted to fixed-point.
- **Retrained:** QKeras at 8 bits, starting from the `model.h5` weights.
- **Weights:** built into the FPGA design, one bitstream per build.
- **Data path:** the ARM writes pixels through the lightweight bridge, using one wrapper shared by both networks.
- **Softmax:** removed from the hardware. The ARM picks the highest score.
- **Board Linux:** the OpenCL SD image (Angstrom 2014.12, kernel 3.10.31-ltsi, from the boot log) on a second card. FPGA design loaded at boot at first.
- **Code:** `src/hls4ml/` on branch `feature/hls4ml`. Leave the uncommitted OpenCL and MATLAB changes alone.
- **Course material:** in English. Module 4.4 page, notebook and scripts, host program, Quartus project, results table. Prebuilt bitstreams only if the licences allow it.

### Terms

- **IP-only latency:** time from the first input pixel entering the IP to the last output score leaving it, from a hardware cycle counter.
- **End-to-end latency:** time measured on the ARM from starting to send an image to having the predicted digit.
- **OpenCL kernel time:** what the OpenCL host prints today (FC fp32: 0.359 ms). Never compare it with end-to-end latency.

### Useful facts

- **Start every session's tools with** `source .scratch/hls4ml-de10nano/assets/env.sh`.
- FPGA part: `5CSEBA6U23I7`.
- Models: `saved_model/mnist_fc/model.h5`, `saved_model/mnist_cnn/model.h5`. Measured float accuracy: FC 97.05%, CNN 98.37%.
- hls4ml's docs and source never mention Cyclone V. Intel lists Cyclone V for oneAPI 2024 with Quartus Standard 22.1std or 23.1std. hls4ml 1.3.1 accepts oneAPI 2024.1 to 2025.0, but its tests default to 2025.0.1.
- With `io_stream` both networks take one pixel per transfer (confirmed in the generated code).
- Limit memory with `ulimit -v` before compiling a new design: the oneAPI compiler can use over 88 GB.
- The oneAPI backend supports only the `Resource` strategy.
- The SD image has `gcc`, `g++`, Python 2.7, `scp` and `dtc`.
- `../../opencl/de10_nano/de10_nano_sharedonly/iface/acl_iface_system.qsys` (relative to the repo root) contains ARM settings for this board, made with Quartus 16.1.
- Requirements and licences: [requirements page](../../docs/module4-designflows-hls4ml-requirements.md).
- Course page and board steps: [Module 4.4 tutorial](../../docs/module4-designflows-hls4ml.md). Board design: `src/hls4ml/board/`. Build outputs go in `build/hls4ml/` (ignored by git), not in the scratchpad, which gets cleared.

## Decisions so far

<!-- one line per resolved ticket: gist + link -->

- [Install the pinned toolchain](issues/01-install-toolchain.md): oneAPI 2024.2.1, Quartus Standard 22.1std.1 and the existing Mentor Questa 2020.4 all work for `5CSEBA6U23I7` on Ubuntu 24.04, after a small Questa workaround.
- [Go/no-go: does hls4ml build for Cyclone V?](issues/02-go-no-go-cyclone-v.md): **go**. A tiny network simulates correctly and meets 50 MHz in Quartus (Fmax 75 MHz). Two fixes to hls4ml's generated test program are needed. Whether the real networks fit is still open.
- [Pinned Python environment and accuracy baseline](issues/04-python-env-and-baseline.md): one locked Python 3.10 environment in `src/hls4ml/` runs hls4ml and QKeras. Float accuracy: FC 97.05%, CNN 98.37%, so the builds must reach at least 96.55% and 97.87%.
- [FC, converted directly: which settings fit?](issues/06-fc-direct-settings.md): **8-bit weights and activations, one raw pixel byte per cycle.** 97.10% accuracy, 74.7 MHz, 17.8 us IP-only latency (simulated), 30% of ALMs, 95% of DSPs. hls4ml's Dense layer had to be replaced (`src/hls4ml/fixes.py`).
- [CNN, converted directly: which settings fit?](issues/09-cnn-direct-settings.md): **8-bit, Conv2D reuse factor 1, no DSPs.** 98.30% accuracy, 62.4 MHz, 56.5 us IP-only latency (simulated), 18% of ALMs. hls4ml's pooling gives wrong scores for overlapping images, so it was replaced too.
- [8-bit retraining with QKeras](issues/10-qkeras-retraining.md): **4 epochs from the float weights.** FC 97.81%, CNN 98.51%, both above float. hls4ml matches QKeras on all 10,000 images, and both builds fit and meet 50 MHz.
- [ARM-to-IP wrapper on the board](issues/07-arm-wrapper.md): **all four networks run on the board** with scores identical to emulation on all 10,000 images. FC 97.10% / 97.81%, CNN 98.30% / 98.51%. End-to-end 0.10 ms (FC) and 0.14 to 0.16 ms (CNN), mostly the ARM writing pixels.
- hls4ml problems and their fixes are documented in [the known-issues page](../../docs/module4-designflows-hls4ml-known-issues.md).

## Not yet specified

- **Final comparison:** drafted in the tutorial, section 8 (OpenCL kernel time vs the hls4ml start-to-scores counter). It only waits for the OpenCL kernel clocks ([Collect the OpenCL reference numbers](issues/05-opencl-baseline.md)). The odd OpenCL int CNN accuracy is explained there: a per-channel scale bug in its host program.
- **Course page:** structure, exercises, and how much students build themselves. Depends on the Lite result, the licence answers and the build times.
- **Loading a new design without rebooting:** only matters if switching between four builds becomes tedious.

## Out of scope

- Matching the int8 kernels bit for bit: hls4ml uses a different number format from TFLite.
- Loading weights at run time: hls4ml's oneAPI backend builds them in.
- DMA transfers: the simple ARM-driven path is enough for this destination.
- Other boards.
