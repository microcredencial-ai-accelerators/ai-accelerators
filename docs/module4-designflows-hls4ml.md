# Deploying the MNIST Networks on a FPGA with hls4ml
## [Back to Module 4](module4-designflows.md)

This section turns the course's two Keras models (FC and CNN) into FPGA hardware with [hls4ml](https://fastmachinelearning.org/hls4ml/), runs them on the DE10-Nano SoC board, and measures their accuracy and latency. Unlike the OpenCL flow of Module 4.3, hls4ml builds each network as its own circuit, with the weights built in. The ARM processor only sends pixels and reads back ten scores.

Each network can be quantized in two ways:

- **Direct conversion:** the float weights of `model.h5` are rounded to 8-bit fixed point. No retraining.
- **8-bit retraining (QKeras):** the model is trained for a few more epochs with 8-bit weights and activations, then converted.

That gives four designs: `direct_fc`, `direct_cnn`, `qat_fc` and `qat_cnn`.

Software, versions and licences: [requirements page](module4-designflows-hls4ml-requirements.md). Problems found in hls4ml and how this flow works around them: [known issues](module4-designflows-hls4ml-known-issues.md).

---

## 1. How the pieces fit together

```
 PC                                                     DE10-Nano
 ─────────────────────────────────────────────          ──────────────────────────────────────
 model.h5 ──► quantize + convert (Python, hls4ml)        ARM (Linux)
                  │   src/hls4ml/*_direct.py              mnist_hls4ml: writes 784 pixels,
                  │   src/hls4ml/qkeras_retrain.py        starts, reads 10 scores
                  ▼                                            │ lightweight bridge 0xFF200000
          oneAPI project ──► IP (make fpga_ip_export)          ▼
                                   │                     FPGA: nn_wrapper ──► hls4ml IP
                                   ▼                            (stores the image,
          board design (Quartus 22.1) ──► opencl.rbf ──────►   streams it, counts cycles)
                 src/hls4ml/board/build_board.sh        loaded by U-Boot at boot
```

The board runs the Linux of the OpenCL SD card. Use a **second** SD card, so the OpenCL card stays as it is. U-Boot on that card loads the file `opencl.rbf` from the boot partition into the FPGA, so the hls4ml design simply takes its place.

| File | What it does |
|---|---|
| `src/hls4ml/fc_direct.py`, `cnn_direct.py` | Direct conversion: chooses the 8-bit formats and writes the oneAPI project |
| `src/hls4ml/qkeras_retrain.py` | 8-bit retraining with QKeras (`train`), then conversion (`build`) |
| `src/hls4ml/fixes.py` | Patches the code hls4ml generates so it fits and works on Cyclone V |
| `src/hls4ml/baseline.py` | Float accuracy of the original models (the reference) |
| `src/hls4ml/board/build_board.sh` | Builds the FPGA design around one IP and writes `opencl.rbf` |
| `src/hls4ml/board/nn_wrapper.sv` | Connects the IP to the ARM. Its header lists the registers |
| `src/hls4ml/board/sim/sim_wrapper.sh` | Simulates wrapper and IP the way the ARM program drives them |
| `src/hls4ml/board/make_sd_image.sh` | Makes a ready-to-write SD card image with all four designs |
| `src/hls4ml/board/host/mnist_hls4ml.c` | The ARM program: accuracy and latency over the 10,000 test images |
| `src/hls4ml/board/host/compare_scores.py` | Checks the board's scores against hls4ml's emulation, image by image |

---

## 2. Set up the PC

Install the tools listed on the [requirements page](module4-designflows-hls4ml-requirements.md): oneAPI 2024.2.1 with FPGA support, Quartus Standard 22.1std.1 with Cyclone V support, and Python 3.10. Then create the Python environment:

```bash
python3.10 -m venv src/hls4ml/.venv
src/hls4ml/.venv/bin/pip install --require-hashes -r src/hls4ml/requirements.txt
src/hls4ml/.venv/bin/python src/hls4ml/baseline.py     # expect FC 97.05 %, CNN 98.37 %
```

Every new terminal needs the tools on its path:

```bash
source /opt/intel/oneapi/setvars.sh
export QUARTUS_ROOTDIR=<quartus 22.1std folder>/quartus
export PATH=$QUARTUS_ROOTDIR/bin:$QUARTUS_ROOTDIR/sopc_builder/bin:$PATH
```

On the course PC, `source .scratch/hls4ml-de10nano/assets/env.sh` does all of this.

The oneAPI compiler can use a lot of memory on a design it cannot fit. Limit it before compiling: `ulimit -v 40000000` (40 GB).

---

## 3. Quantize and convert

All commands run from the repository root, with `PY=src/hls4ml/.venv/bin/python`.

### Option A: direct conversion

```bash
$PY src/hls4ml/fc_direct.py  build/hls4ml/direct_fc  --check    # emulates: expect 97.10 %
$PY src/hls4ml/cnn_direct.py build/hls4ml/direct_cnn --check    # expect 98.30 %
```

`--check` writes the project, compiles hls4ml's C++ emulation, runs the 10,000 test images and saves the scores as `scores.npy`. Keep that file: it is the reference for the board. Without `--check` the script only writes the project.

What the scripts choose, and why: the inputs are the raw pixel bytes (the IP reads them as pixel/256), the weights are 8-bit, and each activation gets enough integer bits for the largest value seen on the training set. The CNN script also accepts `--weight-bits` and `--activation-bits` to try other widths.

### Option B: 8-bit retraining with QKeras

```bash
$PY src/hls4ml/qkeras_retrain.py train fc        # about 4 epochs from the float weights
$PY src/hls4ml/qkeras_retrain.py train cnn
$PY src/hls4ml/qkeras_retrain.py build fc  build/hls4ml/qat_fc  --check    # expect 97.81 %
$PY src/hls4ml/qkeras_retrain.py build cnn build/hls4ml/qat_cnn --check    # expect 98.51 %
```

`train` saves `saved_model/mnist_<net>_hls4ml_qat/model.h5`. The retrained models are in the repository, so you can skip `train`. `--check` also confirms that hls4ml gives the same digit as QKeras on every image.

### Export the IP

For each project (the parentheses bring you back to the repository root afterwards):

```bash
(mkdir -p build/hls4ml/qat_fc/build && cd build/hls4ml/qat_fc/build && cmake .. && make fpga_ip_export)
```

This takes under a minute per network.

The IP is the folder `myproject.fpga_ip_export.prj`. Its HTML report is in `reports/report.html`.

---

## 4. Optional: simulate before going to the board

This runs the first 20 test images through the wrapper and the IP in Questa, with the same register writes as the ARM program. Every image should match emulation:

```bash
src/hls4ml/board/sim/sim_wrapper.sh build/hls4ml/qat_fc/build/myproject.fpga_ip_export.prj \
    build/hls4ml/sim_qat_fc build/hls4ml/qat_fc/scores.npy
# ... OUT 19 ... | ipcyc 892 totcyc 894
# 20 images, 20 identical to emulation
```

---

## 5. Build the FPGA design

```bash
src/hls4ml/board/build_board.sh build/hls4ml/qat_fc/build/myproject.fpga_ip_export.prj build/hls4ml/board_qat_fc
```

This takes 10 to 15 minutes per design. Set `JOBS=<cores>` to share the processor if you build several at once. The script:

1. gives the IP fixed port names (`make_nn_ip.sh`), because each network names its ports differently;
2. generates the Platform Designer system (`hps_system.tcl`): the 50 MHz clock, the ARM with the settings of the OpenCL board (`hps_params.tcl`), and the lightweight bridge;
3. compiles `top.sv` with Quartus, using the pin settings of the OpenCL board project (`pins.qsf`);
4. writes the compressed bitstream `opencl.rbf`, which the board's switch setting (MSEL 01010) requires.

At the end it prints the resources and the timing. Check that the setup and hold slacks of `clk50` are positive in `output_files/top.sta.rpt`. The report also contains DDR panels titled "Before Calibration" with negative slacks: Quartus labels them "Negative slacks are OK", because the memory controller calibrates itself at boot.

---

## 6. Prepare the second SD card

Make one image with all four designs. The last argument pairs are `<name>=<bitstream>`, and the third argument chooses the design loaded at boot:

```bash
B=build/hls4ml
src/hls4ml/board/make_sd_image.sh <path>/de10_nano_opencl.img $B/hls4ml_sd.img qat_fc \
    direct_fc=$B/board_direct_fc/opencl.rbf direct_cnn=$B/board_direct_cnn/opencl.rbf \
    qat_fc=$B/board_qat_fc/opencl.rbf       qat_cnn=$B/board_qat_cnn/opencl.rbf
```

It copies the OpenCL image and changes only its boot (FAT) partition: `opencl.rbf` becomes the chosen design, and a folder `hls4ml/` holds the four bitstreams, the ARM program's source, the MNIST test files and two scripts. No root rights are needed.

Write it to the **second** card. Check the device name with `lsblk` first: writing to the wrong one erases it.

```bash
sudo umount /dev/sdX?*          # if Ubuntu mounted the card's partitions
sudo dd if=build/hls4ml/hls4ml_sd.img of=/dev/sdX bs=4M status=progress conv=fsync
sync
```

Writing 1.6 GB takes one to three minutes. If `dd` finishes in a second, the data is still in the PC's memory: keep `conv=fsync` and run `sync` before removing the card, or the card ends up half written.

To check the copy, remove the card, insert it again (so the PC reads the card, not its memory) and compare checksums:

```bash
md5sum build/hls4ml/hls4ml_sd.img
sudo head -c $(stat -c %s build/hls4ml/hls4ml_sd.img) /dev/sdX | md5sum    # must be the same
```

On Windows, use Balena Etcher or Win32 Disk Imager, which check the card after writing.

The card's Linux kernel (3.10) is old and does not work with every modern card. A 32 GB or smaller SDHC card is the safest choice; one 64 GB card tried during this module never started.

---

## 7. Run on the board

1. Set SW10 to `MSEL[4:0] = 01010`, as for OpenCL. Insert the card, connect the UART cable and open a terminal at 115200 baud (see [Module 4.3, step 2.3](module4-designflows-opencl.md)). Log in as `root`.
2. **Check that the design loaded:** LED0 on the FPGA side blinks, about 1.5 times a second. Then read the wrapper's ID register:

   ```sh
   busybox devmem 0xFF200000        # expect 0x484C5334 ("HLS4")
   ```

   If the LEDs stay dark, U-Boot did not load the design: look for `fpga load` in the boot messages.
3. Do **not** run `init_opencl.sh` or `aocl`: they would load an OpenCL design over the hls4ml one.
4. Mount the boot partition and run all 10,000 images:

```sh
mkdir -p /mnt/boot && mount /dev/mmcblk0p1 /mnt/boot
cd /mnt/boot/hls4ml
sh run.sh
```

`run.sh` compiles the program the first time (`gcc` is on the card), runs it, and keeps `result_<design>.txt` and `scores_<design>.bin` on the boot partition. You can read them later on the PC from the card. Output measured on the board:

```
design: qat_fc
image 0: label 7, predicted 7, scores -3.918 -5.264 0.775 2.375 -5.938 -7.203 -14.799 10.141 -7.621 -0.248
...
images:                 10000
accuracy:               97.81 % (9781 correct)
IP-only latency:        17.8 us (892 cycles at 50 MHz, min 892, max 892)
start to scores:        17.9 us (wrapper counter)
end-to-end latency:     0.102 ms per image (ARM clock)
  writing 784 pixels:   0.081 ms
  start to digit:       0.021 ms
whole run:              1.04 s, 9627 images/s
exception register:     0x00000000
```

5. Switch to another design (it reboots; mount and run again after the reboot):

```sh
sh /mnt/boot/hls4ml/switch.sh qat_cnn       # or direct_fc, direct_cnn, qat_fc
```

### What the numbers mean

- **IP-only latency:** clock cycles from the first pixel entering the IP to the scores leaving it, counted in the FPGA. The wrapper stores the image first and then streams it at one pixel per clock, so this measures the network alone. It should equal the simulation: 892 cycles for FC and 2,823 for CNN.
- **End-to-end latency:** measured with the ARM's clock, from writing the first pixel to having the digit. It includes 196 writes over the lightweight bridge. Compare it with the time the OpenCL host measures around its whole call, not with OpenCL's kernel time.
- **Exception register:** should read 0. Anything else means the IP flagged an internal error.

### Check the scores against emulation (on the PC)

Take the card back to the PC, copy `hls4ml/scores_<design>.bin` from its boot partition, and run:

```bash
$PY src/hls4ml/board/host/compare_scores.py scores_qat_fc.bin build/hls4ml/qat_fc/scores.npy
# scores identical:       10000 (100.00 %)
```

The FPGA computes in exactly the same fixed-point format as the emulation, so every score should be identical, not just close.

### If something goes wrong

| Symptom | Likely cause and what to do |
|---|---|
| Boot stops at `host doesn't support card's voltages` and `Waiting for root device /dev/mmcblk0p2...` | The old kernel cannot start this card. Use another card, ideally SDHC of 32 GB or less. The same message followed by `new high speed SD... card` is harmless: the kernel retried and succeeded. |
| `JBD2: no valid journal superblock found`, then `Unable to mount root fs` | The card was not written completely. Write it again with `conv=fsync` and check the checksum (section 6). |
| `ID register reads 0x...` | The hls4ml design is not loaded, or the lightweight bridge is off. Check LED0, and that `opencl.rbf` on the card is an hls4ml bitstream. |
| The board hangs at boot after U-Boot loads the FPGA | The ARM settings of the design do not match the card's boot loader. Report the U-Boot messages. Put the OpenCL card back to recover. |
| `image N: no result` | The IP never finished that image. The message shows the status register (bit 1: busy), how many of the 784 pixels the IP took, and the exception register. Press KEY0 to reset the network and run again; report the message if it repeats. |
| `the network stays in reset` | KEY0 held down, or the design is not running from the 50 MHz clock. |
| Accuracy far below the expected value | Pixel order or format: the program sends raw bytes, first pixel first. Compare with `compare_scores.py` to see which images differ. |

---

## 8. Results

Measured on the DE10-Nano over the 10,000 test images. On the board, every score of every image was identical to hls4ml's emulation (`compare_scores.py`), so the accuracy equals the emulation's. The FPGA resources include the ARM's interface and the wrapper. hls4ml clock: 50 MHz on the board (Fmax is the fastest the design could run).

| Design | Accuracy (board) | IP-only latency | End-to-end latency | Images/s | ALMs | RAM blocks | DSPs | Fmax |
|---|---|---|---|---|---|---|---|---|
| hls4ml FC, direct | 97.10% | 17.8 µs (892 cycles) | 0.101 ms | 9,690 | 13,015 (31%) | 53 (10%) | 106 (95%) | 78.1 MHz |
| hls4ml CNN, direct | 98.30% | 56.5 µs (2,823 cycles) | 0.140 ms | 7,037 | 7,946 (19%) | 119 (22%) | 0 | 61.7 MHz |
| hls4ml FC, QKeras | 97.81% | 17.8 µs (892 cycles) | 0.102 ms | 9,627 | 15,123 (36%) | 53 (10%) | 106 (95%) | 68.2 MHz |
| hls4ml CNN, QKeras | 98.51% | 56.5 µs (2,823 cycles) | 0.157 ms | 6,287 | 8,783 (21%) | 119 (22%) | 0 | 62.2 MHz |

The IP-only latency on the board equals the simulation, cycle for cycle. Most of the end-to-end latency is the ARM writing 784 pixels over the lightweight bridge: about 0.08 ms for every design. The network itself adds 0.02 ms (FC) or 0.06 ms (CNN). The exception register read 0 in every run.

### Comparison with OpenCL (Module 4.3)

**What each latency measures.** The OpenCL host programs (`src/opencl/host/main_*.cpp`) time only the kernels. They read the start and end of each kernel from OpenCL's profiling events, add the two kernels of the CNN, and average over the 10,000 images. They do not count normalising the pixels, copying them to the FPGA or reading the scores back. The hls4ml number that measures the same thing is **start to scores**: from the start command, with the image already in the FPGA, to the scores. The OpenCL kernel still reads its input image from DDR memory, while hls4ml reads it from the wrapper's RAM block. That is a small advantage for hls4ml, but not enough to explain the difference below.

The ARM-only programs (`src/opencl/cpu/`) also time only the forward pass, from the normalised image to the scores, averaged over the 10,000 images. The hls4ml whole-image latency has no OpenCL counterpart: the OpenCL programs never timed their whole call.

| Network | Design | Accuracy | Compute latency (ms) | Speed-up of hls4ml | ALMs | RAM blocks | DSPs |
|---|---|---|---|---|---|---|---|
| FC | ARM only, fp32 | 97.05% | 0.485 | 27× | | | |
| FC | OpenCL fp32, unroll 8 | 97.05% | 0.171 | 9.6× | 23,638 (56%) | 232 (42%) | 26 (23%) |
| FC | OpenCL int, unroll 8 | 97.06% | 0.172 | 9.6× | 16,050 (38%) | 198 (36%) | 53 (47%) |
| FC | **hls4ml, QKeras** | **97.81%** | **0.0179** | | 15,123 (36%) | 53 (10%) | 106 (95%) |
| FC | hls4ml, direct | 97.10% | 0.0179 | | 13,015 (31%) | 53 (10%) | 106 (95%) |
| CNN | ARM only, fp32 | 98.37% | 0.959 | 17× | | | |
| CNN | OpenCL fp32, unroll 4 | 98.37% | 0.755 | 13× | 25,380 (61%) | 292 (53%) | 17 (15%) |
| CNN | OpenCL int ¹ | 92.99% | 0.390 | 6.9× | 17,157 (41%) | 298 (54%) | 29 (26%) |
| CNN | **hls4ml, QKeras** | **98.51%** | **0.0565** | | 8,783 (21%) | 119 (22%) | 0 |
| CNN | hls4ml, direct | 98.30% | 0.0565 | | 7,946 (19%) | 119 (22%) | 0 |

¹ The OpenCL int CNN loses accuracy because of a bug, not because of 8-bit arithmetic. TFLite gives each of the 16 Conv2D filters its own weight scale, but the OpenCL host program uses filter 0's scale for all 16. Copying the kernel's integer arithmetic on the PC gives exactly 92.99% with one scale and 98.37% with the 16 scales, the same as the TFLite model.

The speed-up compares each design with hls4ml's QKeras build of the same network. Resource percentages are of the whole Cyclone V: 41,910 ALMs, 553 RAM blocks and 112 DSPs. The OpenCL numbers include the OpenCL board logic; the hls4ml numbers include the ARM interface and the wrapper.

What the table shows:

- **Speed:** hls4ml computes an image 10 times faster than the best OpenCL FC and 7 to 13 times faster than the OpenCL CNNs, even at 50 MHz. Even counting the 0.08 ms the ARM spends writing pixels, its whole-image time (0.10 ms FC, 0.16 ms CNN) is below OpenCL's compute-only time.
- **Why:** hls4ml builds every layer as its own circuit, with the weights stored on chip, and the layers work on different pixels at the same time. The OpenCL kernels compute the layers one after another and read the weights from DDR memory (`__global` buffers). The OpenCL CNN also passes its 2,704 feature values from one kernel to the next through DDR.
- **Accuracy:** both QKeras builds are more accurate than the float models. The 8-bit OpenCL FC matches its TFLite model (97.06%). The OpenCL int CNN loses 5.4 points, from the bug in note ¹.
- **Resources:** hls4ml needs fewer RAM blocks, because the weights are spread over logic and DSPs instead of RAM. The FC uses 95% of the DSPs, so a larger fully connected network would not fit this way. The CNN uses no DSPs at all.

- **Clock:** the OpenCL kernels were built with `aoc`'s default settings, so each runs at the clock its fitter reached: 135.9 MHz (FC fp32), 136.0 MHz (FC fp32, unroll 4) and 136.2 MHz (CNN fp32), from the "Kernel fmax" line of `acl_quartus_report.txt` in each `aoc` build folder. That is 2.7 times the hls4ml clock of 50 MHz, so per clock cycle hls4ml's advantage is even larger.

One limit of the comparison: the OpenCL whole-call time was not measured.
