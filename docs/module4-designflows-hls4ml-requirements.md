# hls4ml on the DE10-Nano SoC: Software Requirements and Licences
## [Back to Module 4](module4-designflows.md)

> **Status: draft, checked on 2026-12-21.** The flow has not yet been run on the board. Items marked ⚠️ could not be confirmed from an official source and must be checked before the course relies on them. This page is a technical summary, not legal advice.

This page lists what you need to turn the course's MNIST networks into an FPGA accelerator with [hls4ml](https://fastmachinelearning.org/hls4ml/) on the Terasic DE10-Nano (Cyclone V SoC, part `5CSEBA6U23I7`).

## 1. How the tools fit together

| Step | Tool | Result |
|---|---|---|
| 1. Load or retrain the network | TensorFlow / Keras, QKeras | Keras model |
| 2. Convert the network to HLS code | hls4ml | SYCL C++ project |
| 3. Convert the HLS code to hardware | Intel oneAPI compiler + FPGA support package | RTL IP component |
| 4. Simulate the IP | Questa | Verified behaviour, cycle counts |
| 5. Connect the IP to the ARM processor and build | Platform Designer + Quartus Prime | FPGA bitstream |
| 6. Run on the board | Linux on the DE10-Nano | Accuracy and latency |

hls4ml stops at step 3. It provides no ready-made design for Intel SoC boards, so step 5 is part of the work.

## 2. Choosing the compiler

hls4ml has had three ways to target Intel/Altera FPGAs:

| hls4ml backend | Compiler | Cyclone V | Situation |
|---|---|---|---|
| **oneAPI** (proposed) | Intel oneAPI 2024.2 | Listed by Intel [1] | In hls4ml 1.3.1, which accepts oneAPI 2024.1 to 2025.0. Intel removed FPGA support from 2025.1 onwards [9] |
| Quartus | Intel HLS Compiler Pro | Supported from v20.4, according to a distributor [2] | In hls4ml 1.3.1, but deprecated. Intel has discontinued the compiler [3] |
| Altera | Altera HLS IP Gen 2026.1 | ⚠️ Not confirmed | Only in the hls4ml development branch, not in release 1.3.1 |

The oneAPI route is proposed because it is the only one with both a released hls4ml backend and an official Intel statement of Cyclone V support. **Its versions must be pinned**: oneAPI 2025.1 and later will not work.

The course uses oneAPI 2024.2 because Intel pairs it with Quartus Prime Standard 22.1std or 23.1std for Cyclone V [1]. For oneAPI 2025.0, Intel lists only Quartus Standard 23.1std [9]. That pair is the backup if 2024.2 causes problems.

Neither hls4ml's documentation nor its source code mentions Cyclone V. We tested the combination with a very small network: it simulated correctly and met 50 MHz in Quartus Standard. hls4ml's generated test program needed two small fixes. Both MNIST networks also compile and meet 50 MHz, but only after replacing hls4ml's Dense and max-pooling layers (see [known issues and fixes](module4-designflows-hls4ml-known-issues.md)). Neither has run on the board yet.

## 3. Software requirements

### On the PC

| Software | Version | Needed for |
|---|---|---|
| Linux | Ubuntu 22.04. Intel's 2024 requirements list 20.04 and 22.04 [1] | Everything |
| Python | 3.10 | Meets the course's `Pipfile` and hls4ml's minimum |
| CMake | 3.7.2 or later (minimum in hls4ml's project template) | Building the HLS project |
| GCC / G++ | 7.5 or later (stated for oneAPI 2025 [9]) | oneAPI compiler |
| Intel oneAPI DPC++/C++ Compiler | **2024.2.x** | HLS compilation |
| FPGA Support Package for oneAPI | **2024.2.x**, matching the compiler | HLS compilation |
| Quartus Prime | Standard **22.1std**, with the **Cyclone V device files** [1] | Hardware and simulation builds |
| Questa for Intel/Altera FPGAs | Version supplied with Quartus | Simulation |
| ARM cross-compiler | `arm-linux-gnueabihf` | Host program, unless compiled on the board |

Notes:

- ⚠️ **Quartus Lite.** Altera lists Cyclone V among the Lite edition's families. We have not confirmed that Lite covers this exact part, or that oneAPI accepts Lite in place of Standard.
- **Package names.** On 2026-12-21, Intel's APT repository still offered `intel-oneapi-compiler-dpcpp-cpp-2024.2` and `intel-oneapi-compiler-fpga-2024.2` (latest: 2024.2.3). Nothing guarantees they will stay there.
- **Cyclone V device files.** Quartus installs device families separately. The device file must match your exact Quartus version and build.
- ⚠️ **Ubuntu 24.04.** Intel does not list it for oneAPI 2024.2. A small test design compiled and simulated correctly on it, but only after a workaround for an older Questa version (2020.4). If you have problems, use an Ubuntu 22.04 container or virtual machine.

### Python packages

| Package | Version | Licence | Needed for |
|---|---|---|---|
| `hls4ml` | 1.3.1 | Apache-2.0 | Conversion |
| `tensorflow` | 2.11.0 (course version; hls4ml's QKeras option allows 2.8 to 2.14.1) | Apache-2.0 | Loading the models |
| `keras` | 2.11.0 | Apache-2.0 | Loading the models |
| `numpy` | 1.26.4 | BSD-3-Clause | All steps |
| `qkeras` | 0.9.0 | Apache-2.0 | Quantization-aware training |
| `tensorflow-model-optimization` | 0.7.5 | Apache-2.0 | QKeras |
| `pyparsing` | 3.3.4 | MIT | QKeras option of hls4ml |

hls4ml also installs `h5py`, `pyyaml`, `pydigitalwavetools` 1.1 and `quantizers` (earlier than 2). `quantizers` 1.2.2 is under LGPL-3.0; the packages in the table have permissive licences.

These versions are tested together. Install them, with all their dependencies, from the lock file:

```bash
python3.10 -m venv src/hls4ml/.venv
src/hls4ml/.venv/bin/pip install --require-hashes -r src/hls4ml/requirements.txt
```

The environment takes about 2 GB. To check it, run `src/hls4ml/.venv/bin/python src/hls4ml/baseline.py`. It should report 97.05% for the FC network and 98.37% for the CNN.

Keras 2 and Keras 3 cannot share a Python environment [4]. hls4ml does not list TFLite among its input formats, so start from the Keras `model.h5` files, not the `model_int8.tflite` files.

### Hardware

- Terasic DE10-Nano board and power supply
- microSD card with a Linux image for the board
- USB cable for the serial console, plus the on-board USB-Blaster connection if programming over JTAG

## 4. Licences

| Software | Cost | Licence file | Restrictions to know about |
|---|---|---|---|
| hls4ml | Free | No | Apache-2.0: keep the licence and copyright notices when redistributing |
| oneAPI compiler | ⚠️ Not confirmed | ⚠️ Not confirmed | Intel's Developer Tools licence [8] forbids passing the tools on to others, except files Intel lists as redistributable |
| FPGA Support Package 2024.2 | No licence needed, according to Intel [5] | No | Deprecated. ⚠️ Redistribution terms not checked |
| Quartus Prime Lite | Free [6] | No | Limited device and feature support. The edition Altera's University Program recommends for teaching [6] |
| Quartus Prime Standard | Paid [6] | Yes | One order covers the Standard and Pro editions [6] |
| Questa Starter Edition | Free [6] | **Yes** | Altera's licensing page indicates a 12-month expiry, so plan to renew |

### What this means for the course

- **Do not share tool installers, or containers and virtual machines with the Intel tools inside,** because Intel's oneAPI licence forbids passing the compiler on to others [8]. The Quartus and Questa terms still need checking. Share the installation instructions or a Dockerfile instead, so that each student downloads the tools and accepts the terms.
- ⚠️ **Prebuilt bitstreams and generated RTL.** We found no official statement on sharing these with students. Check the Quartus and oneAPI licence agreements first.
- **Avoid Altera IP cores that need a paid licence.** Without one, Quartus produces only a time-limited programming file (`*_time_limited.sof`) [7].
- **Students can do steps 1 and 2 with open-source software only.** The Intel tools are needed from step 3.

## 5. Still to be confirmed

1. Both networks run correctly on the board.
2. Quartus Prime Lite 22.1std can replace the Standard edition.
3. Whether generated RTL and bitstreams may be shared, and the Quartus and Questa licence terms.
4. Questa Starter Edition works for simulation in this flow.

## Sources

1. [Intel oneAPI DPC++/C++ Compiler 2024: system requirements](https://www.intel.com/content/www/us/en/developer/articles/system-requirements/oneapi-dpcpp/2024.html)
2. [Macnica: Can I use Cyclone V with the Intel HLS Compiler?](https://www.macnica.co.jp/en/business/semiconductor/support/faqs/intel/136208/)
3. [Intel HLS Compiler: discontinuation notice](https://www.intel.com/content/www/us/en/docs/programmable/683349/24-1/discontinuation-of-the.html)
4. [hls4ml: setup](https://fastmachinelearning.org/hls4ml/intro/setup.html)
5. [Intel: FPGA Support Package for oneAPI](https://www.intel.com/content/www/us/en/developer/tools/oneapi/fpga.html)
6. [Altera: summary of software licences](https://docs.altera.com/r/docs/683472/26.1/altera-fpga-software-installation-and-licensing/summary-of-altera-fpga-software-licenses-required)
7. [Altera: IP licences](https://docs.altera.com/r/docs/683472/26.1/altera-fpga-software-installation-and-licensing/intellectual-property-ip-licenses)
8. Intel End User License Agreement for Developer Tools (Version April 2023), included in Intel's package `intel-oneapi-common-licensing-2024.2`
9. [Intel oneAPI DPC++/C++ Compiler 2025: system requirements](https://www.intel.com/content/www/us/en/developer/articles/system-requirements/oneapi-dpcpp/2025.html)

hls4ml versions, dependencies and backends were read from the [hls4ml source code](https://github.com/fastmachinelearning/hls4ml), release 1.3.1 and the `main` branch.
