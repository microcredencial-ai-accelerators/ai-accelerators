# Go/no-go: does hls4ml build for Cyclone V?

Type: prototype
Status: resolved
Blocked by: 01

## Question

Can hls4ml 1.3.1 with oneAPI 2024.2 and Quartus Standard 22.1std turn a tiny network (one small Dense layer, `io_stream`) into an IP for `5CSEBA6U23I7`?

Set up the tools with `source .scratch/hls4ml-de10nano/assets/env.sh`.

Check in order: emulation, resource report, IP export, simulation, then a standalone Quartus compile.

**Go** if the IP simulates correctly and Quartus compiles it at 50 MHz or more. **No-go** if not: note whether the cause is Ubuntu 24.04 (try the 22.04 container) or the tools themselves (try oneAPI 2025.0 with Quartus 23.1std, then the Intel HLS fallback), and return to the map before doing more.

## Answer

**Go** (2026-12-21). hls4ml 1.3.1 with oneAPI 2024.2.1 and Quartus Standard 22.1std.1 builds a working IP for `5CSEBA6U23I7`, directly on Ubuntu 24.04. No container or fallback compiler is needed.

Test network: Dense 8→4 plus ReLU, `io_stream`, `fixed<16,6>`, 20 ns clock.

| Check | Result |
|---|---|
| Emulation | 20 of 20 inputs, largest difference from Keras 0.0053 |
| Resource report | Built. Estimate: 2,274 ALUTs, 16 DSPs |
| IP export | Built, 11 s |
| Questa simulation | 20 of 20 inputs, identical to emulation |
| Quartus full compile | About 1 min. 813 ALMs, 16 DSPs (32 multiplications), timing met at 50 MHz. Slowest-corner Fmax 75.2 MHz |

### Workarounds needed

Both are in the test program hls4ml generates (`src/myproject_test.cpp`). The firmware is unchanged. `gen.py` applies them:

1. Remove the `std::copy(... predictions.back() ...)` line. It writes into an empty vector and crashes. This is an hls4ml bug.
2. Skip the `usm_host_allocations` check. It aborts the Cyclone V simulation, but the design never uses USM.

Set `CL_CONTEXT_MPSIM_DEVICE_INTELFPGA=1` for simulation only. It makes the emulator fail.

### IP interface

Plain clock and active-low reset, start/done handshake pairs, and one Avalon streaming port each for input and output. A Platform Designer file (`*_di_hw.tcl`) is exported too, not tried yet.

### Limits of this result

It says nothing about whether the real networks fit. The 75 MHz is for a tiny design in a throwaway top level with untimed pins. Nothing ran on the board.

Code generation (not compilation) was also tried on both real models:

- Input is one 16-bit pixel per transfer for both, as expected.
- `Flatten` then collects the whole image into one value: 784 x 16 = 12,544 bits for FC, 2,704 x 16 = 43,264 bits for CNN. The chip has 167,640 registers, so this is a fitting risk, mainly for the CNN.

### Files

[gen.py](../assets/go-no-go/gen.py), [top.sv](../assets/go-no-go/top.sv), [quartus.sh](../assets/go-no-go/quartus.sh): throwaway.
