# ARM-to-IP wrapper on the board

Type: prototype
Status: resolved
Blocked by: 02

## Question

What does the shared wrapper look like: register map, start and done signalling, back-pressure, cycle counter, and how the ARM reaches it?

Test it on the board with the tiny network from ticket 02, using the OpenCL SD image on a second card and the design loaded at boot. Try reusing the ARM settings from the OpenCL board project.

Done when an ARM program sends inputs, reads correct scores, and reports both IP-only and end-to-end latency. The user must be at the board.

## Comments

- From [the go/no-go build](02-go-no-go-cyclone-v.md): IP ports: clock, active-low reset, start/done handshake pairs, and one Avalon streaming port each for input and output. Both networks take one 16-bit pixel per transfer.
- From [the FC settings ticket](06-fc-direct-settings.md): the FC IP takes **one raw 8-bit pixel** per transfer, not 16 bits, and returns all ten 16-bit scores in one 160-bit transfer. Keep the wrapper free of DSPs: only 6 are left. Copy the `set_min_delay` rule from `assets/go-no-go/quartus.sh`.
- From [the CNN settings ticket](09-cnn-direct-settings.md): the CNN IP has the same data widths as the FC IP. Pulse `start` **once per image**. In simulation, an early CNN version that was started again without new pixels held back the previous result.
- From [the QKeras ticket](10-qkeras-retraining.md): all four IPs share the same data widths, but their port names differ (`Input1PipeID`, `Flatten2InputPipeID`, `Conv2DInputPipeID`). Make the wrapper's connection to the IP easy to switch.

## Progress (2026-12-22): built and simulated, board test pending

Built for all four networks, not the tiny one: the real IPs exist now, so there was no reason to test with the tiny network first. Steps for the board: [tutorial, sections 6 and 7](../../../docs/module4-designflows-hls4ml.md).

- **How the ARM reaches it:** the lightweight bridge at 0xFF200000, through an Avalon bridge in a Platform Designer system made by `src/hls4ml/board/hps_system.tcl`. The ARM block takes all 520 settings from the OpenCL board system (`hps_params.tcl`, made by `make_hps_params.py`), including its unused 256-bit FPGA-to-memory port, so the design matches the boot loader on the OpenCL card.
- **Register map:** in the header of `src/hls4ml/board/nn_wrapper.sv`. The ARM writes 196 words of four pixels, then START, polls DONE and reads five words of scores.
- **Start and back-pressure:** the wrapper stores the image in one RAM block, then streams it into the IP at one pixel per clock, honouring the IP's ready signal. It pulses the IP's start once per image. No back-pressure reaches the ARM.
- **Cycle counters:** IP-only (first pixel in to scores out) and START to scores. Because the image is stored first, the IP-only count does not include the ARM's write speed.
- **Switching networks:** `make_nn_ip.sh` reads the pipe names from each IP, so the wrapper never changes.
- **Loading:** U-Boot on the OpenCL card loads `opencl.rbf` (compressed) from the FAT partition, then enables the bridges. `make_sd_image.sh` makes a card image with all four designs and a script to switch between them.
- **Simulation** (Questa, the testbench writes registers like the ARM program): retrained FC and CNN, 20 of 20 images identical to emulation, 892 and 2,823 IP cycles.
- **Found in the OpenCL board project:** its pin settings never place the 50 MHz clock (`PIN_Y13 -to PIN_V11` assigns nothing). This design places `fpga_clk_50` on PIN_V11.
- **Checked on the SD image:** U-Boot's script loads `opencl.rbf` then runs `bridge_enable_handoff`; busybox has `devmem`; `gcc` is installed; the OpenCL driver loads only when `init_opencl.sh` is sourced.
- **Quartus, full board designs** (ARM block, bridge, wrapper and IP; 50 MHz from FPGA_CLK1_50). All four meet timing in every corner; the wrapper adds one RAM block.

  | Design | ALMs | RAM blocks | DSPs | Fmax | Worst setup / hold slack |
  |---|---|---|---|---|---|
  | direct_fc | 13,015 (31%) | 53 | 106 | 78.1 MHz | 7.20 / 0.23 ns |
  | direct_cnn | 7,946 (19%) | 119 | 0 | 61.7 MHz | 3.78 / 0.30 ns |
  | qat_fc | 15,123 (36%) | 53 | 106 | 68.2 MHz | 5.33 / 0.23 ns |
  | qat_cnn | 8,783 (21%) | 119 | 0 | 62.2 MHz | 3.92 / 0.26 ns |

- **SD card image:** `build/hls4ml/hls4ml_sd.img` (not committed), boots `qat_fc`. Checked: the boot bitstream is the `qat_fc` one, and the Linux partition is byte-identical to the OpenCL image.

## Answer (2026-12-24)

**The wrapper works on the board, for all four networks.** The design above is the answer to the question: the lightweight bridge at 0xFF200000, the register map in `nn_wrapper.sv`, the image stored in the wrapper and streamed at one pixel per clock, start pulsed once per image, two cycle counters.

Measured by the user on the DE10-Nano, 10,000 test images per design (`run.sh`; raw output in `src/hls4ml/results/`):

| Design | Accuracy | IP-only latency | End-to-end | Pixel writes | Start to digit | Images/s |
|---|---|---|---|---|---|---|
| direct_fc | 97.10% | 17.8 us (892 cycles) | 0.101 ms | 0.080 ms | 0.021 ms | 9,690 |
| direct_cnn | 98.30% | 56.5 us (2,823 cycles) | 0.140 ms | 0.080 ms | 0.060 ms | 7,037 |
| qat_fc | 97.81% | 17.8 us (892 cycles) | 0.102 ms | 0.081 ms | 0.021 ms | 9,627 |
| qat_cnn | 98.51% | 56.5 us (2,823 cycles) | 0.157 ms | 0.097 ms | 0.060 ms | 6,287 |

- `compare_scores.py`: all 10,000 score sets identical to emulation, for all four designs.
- IP-only cycles equal the simulation exactly; the counter shows no variation (min = max).
- Exception register 0 in every run.
- The ARM settings copied from the OpenCL system matched the card's boot loader: no hang at boot.
- Pixel writes over the bridge take about 0.08 ms, most of the end-to-end time.

**Problems at the board, both with the SD card, not the design:**
- A first `dd` without `conv=fsync` finished in 0.9 s and left the card half written: the kernel stopped with `JBD2: no valid journal superblock found`. The image itself was fine (Linux partition identical to the OpenCL image, `e2fsck` clean).
- A Netac 64 GB card never started: the image's kernel (3.10.31-ltsi, not 4.5 as noted earlier) reports `host doesn't support card's voltages`. A Kingston 128 GB card shows the same message once, then starts.
- Both are now in the tutorial (section 6 and the troubleshooting table).
