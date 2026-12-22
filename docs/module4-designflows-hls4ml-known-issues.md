# hls4ml on the DE10-Nano: known issues and fixes

This page lists the problems we hit when building the course's MNIST networks with hls4ml 1.3.1 and its `oneAPI` backend, using oneAPI 2024.2.1 and Quartus Prime Standard 22.1std.1 for the DE10-Nano (Cyclone V, `5CSEBA6U23I7`).

The fixes are in [`src/hls4ml/fixes.py`](../src/hls4ml/fixes.py). Call `fixes.write(hls_model)` instead of `hls_model.write()`, and `fixes.compile(hls_model)` instead of `hls_model.compile()`. The build scripts [`fc_direct.py`](../src/hls4ml/fc_direct.py) and [`cnn_direct.py`](../src/hls4ml/cnn_direct.py) already do this.

> **Status, 22 December 2026.** Problems 1 to 5 are still in hls4ml's `main` branch, where the backend is now called `Altera`. We found no issue, pull request or paper that reports them. The closest reports are [#1709](https://github.com/fastmachinelearning/hls4ml/issues/1709) (a streaming Reshape gives wrong results) and [#1592](https://github.com/fastmachinelearning/hls4ml/issues/1592) (max pooling gives wrong results on Vitis, from a different cause).

| # | Problem | Effect | Fixed by |
|---|---|---|---|
| 1 | Wrong results for images sent back to back (pooling) | Wrong scores on the FPGA, correct in emulation | `fixes.py` |
| 2 | Weight array declared too small | Does not compile | `fixes.py` |
| 3 | Weights copied by value into each layer | Compiler memory above 88 GB | `fixes.py` |
| 4 | Weights split across too many memories | 2,787 to 4,160 RAM blocks needed, 553 available | `fixes.py` |
| 5 | Compiler crash with a Conv2D reuse factor of 1 | Does not compile | `fixes.py` |
| 6 | Test program crashes | Emulation and simulation stop | `fixes.py` |
| 7 | Test program rejects the Cyclone V simulator | Simulation stops | `fixes.py` |
| 8 | Hold timing missed by a few picoseconds | Timing report fails | Quartus constraint |
| 9 | Questa 2020.4 cannot link on Ubuntu 24.04 | Simulation stops | `vsim` wrapper |

---

## 1. Wrong results for images sent back to back

**Problem.** The CNN gave correct scores when images were sent one at a time, but wrong scores when the next image started before the previous one had finished. In a Questa simulation of the exported IP, 0 of 20 images sent back to back matched emulation, against 20 of 20 sent one at a time. Emulation always gives the right answer, so the problem only shows in simulation or on the FPGA. The FC network is not affected.

**Cause.** hls4ml's max-pooling layer, `pooling2d_cl_stream`, is not pipelined. The compiler's loop report gives the reason: "Out-of-order inner loop". Each layer runs as its own task, and a task can start the next image while the current one is still inside. When the loop runs out of order, the two images' values get mixed. The report says the same of Conv2D with a reuse factor of 3 or 9.

How we know: replacing only the pooling layer made all 20 back-to-back images correct, with nothing else changed. Conv2D at reuse factors 3 and 9 was not tested with the new pooling, so whether Conv2D also mixes images is suspected, not shown.

**Fix.** `fixes.py` replaces the pooling layer with `max_pool_stream`. It handles one value per clock cycle, strictly in order, and keeps one running maximum per output column. It is also smaller and faster than the original: 18% instead of 44% of the ALMs, and 2,825 instead of 3,533 cycles per image. As a precaution, `fixes.py` rejects any Conv2D reuse factor other than 1.

**Lesson.** Always test the exported IP with images sent back to back, not only in emulation. The trial scripts `latency.sh` and `compare.py` in `.scratch/hls4ml-de10nano/assets/` do this.

## 2. Weight array declared too small

**Problem.** The FC network did not compile:

```
weights/w3.h: error: excess elements in array initializer
```

**Cause.** For a Dense layer with more than 2,048 weights and a reuse factor that is not a power of two, hls4ml pads the weights up to the next power of two. The first FC layer has a reuse factor of 784, which becomes 1,024, so 65,536 values are written. The array type in `defines.h` is still declared with the unpadded size, 50,176.

No power of two divides 784 and still allows a usable number of multipliers, so the FC network always hits this. The code is in `hls4ml/backends/oneapi/passes/resource_strategy.py`.

**Fix.** `fixes.py` no longer uses hls4ml's weight arrays for Dense layers (see problem 4).

## 3. Weights copied by value into each layer

**Problem.** With problem 2 worked around, compiling the FC network for hardware made the oneAPI optimizer (`aocl-opt`) use more and more memory. It reached 88 GB within a minute, still growing, and was stopped before it exhausted the PC. On the FPGA, the same weights take about 50 KB.

**Cause.** hls4ml passes each layer's weights to its task **by value**, as in `dense_resource_stream(weight_t weights, bias_t biases)`. For the first FC layer that is an array of 65,536 numbers. The compiler seems to treat each number as its own value instead of as one memory, and its internal model of the design explodes.

How we know: changing only this, so that the layer reads the constant array directly, brought the same compiler step down to about 0.2 GB. That the compiler treats each number separately is our interpretation.

**Fix.** `fixes.py` gives the weights to each Dense and Conv2D task as compile-time constants, in the form of template parameters, instead of function arguments.

**Lesson.** Limit compiler memory before trying a new design, for example `ulimit -v 40000000` (40 GB). A failed build then stops instead of freezing the PC.

## 4. Weights split across too many memories

**Problem.** With problems 2 and 3 fixed, the compiler estimated that the FC network needs 4,160 RAM blocks. The FPGA has 553. Adding Intel memory attributes to control the layout crashed the compiler (`aocl-llc`, segmentation fault). Storing each input's weights as one wide row still needed 2,787 RAM blocks.

**Cause.** The layer reads one weight for each of its 64 outputs in every clock cycle, all from the same constant array. The compiler gives each of those 64 reads its own copy of the memory: 64 copies of about 43 RAM blocks each. hls4ml's own memory attributes (`numbanks(32768)`, two values per bank) make no difference.

**Fix.** `fixes.py` replaces hls4ml's Dense layer with `dense_serial_stream`. Each output has its own small weight table, so each table needs only one read per cycle. The layer handles one input value per cycle, multiplied by its weight for every output at once. The arithmetic is unchanged.

The FC network then needs 52 RAM blocks. This also removes the very wide value that `Flatten` would otherwise build: 12,544 bits for FC, 43,264 for the CNN. The values are used as they arrive.

This layer requires the reuse factor to equal the number of inputs. That is also the fastest useful choice here, because pixels arrive one per cycle.

## 5. Compiler crash with a Conv2D reuse factor of 1

**Problem.** With a Conv2D reuse factor of 1, the oneAPI compiler stopped with:

```
Error: Assert failure at .../FPGATransforms/HardenedDot.cpp(1395)
Error: Optimizer FAILED.
```

**Cause.** An internal error in the oneAPI 2024.2 compiler, while it was trying to pack the layer's multiplications into DSP blocks. We have not looked further.

**Fix.** `fixes.py` adds `-Xsdsp-mode=prefer-softlogic` to designs with a Conv2D layer. The multipliers are then built from logic, which works well here: with a reuse factor of 1, every weight is a constant. The whole CNN uses no DSPs and 18% of the ALMs.

## 6. Test program crashes

**Problem.** The test program hls4ml generates (`src/myproject_test.cpp`) crashed with a segmentation fault after its first image, in emulation and in simulation.

**Cause.** A bug in hls4ml's test program template. The line `std::copy(pr.cbegin(), pr.cend(), predictions.back().begin());` copies into the last element of an empty vector. The result is never used.

**Fix.** `fixes.py` removes the line.

## 7. Test program rejects the Cyclone V simulator

**Problem.** Simulation stopped at once with: "This design must either target a board that supports USM Host/Shared allocations, or IP Component Authoring."

**Cause.** The test program requires USM host memory. The simulator's Cyclone V device model does not offer it, and these designs do not use it: data moves only through pipes.

**Fix.** `fixes.py` removes the check.

## 8. Hold timing missed by a few picoseconds (Quartus)

**Problem.** The full Quartus compile of the FC network failed timing. The hold slack was -0.006 ns, on paths from a weight RAM to its multiplier, at the -40 °C corner. Other placement seeds gave -0.010 and -0.027 ns.

**Cause.** The fitter does not add enough routing delay on these very short paths. Asking for extra hold margin with `set_clock_uncertainty -hold` in the fitter had no effect at all: the result was identical.

**Fix.** A fitter-only minimum delay in the timing constraints (`.sdc`). Final timing analysis still uses the normal limits.

```tcl
if {[string match "quartus_fit*" $::quartus(nameofexecutable)]} {
    set_min_delay -from [get_registers *] -to [get_registers *] 0.3
}
```

The FC network then met all timing (worst hold slack +0.226 ns, 74.7 MHz).

## 9. Questa 2020.4 cannot link on Ubuntu 24.04

**Problem.** Simulation builds stopped while linking.

**Cause.** The GCC 7.4 linker bundled with Questa 2020.4 cannot read Ubuntu 24.04's system libraries.

**Fix.** A wrapper for `vsim` makes Questa use the system's GCC. It is in `.scratch/hls4ml-de10nano/assets/bin/vsim`, and `.scratch/hls4ml-de10nano/assets/env.sh` puts it on the `PATH`. Newer Questa versions may not need it.
