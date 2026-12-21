# Install the pinned toolchain

Type: task
Status: resolved

## Question

Which exact set of tool versions installs and starts on this PC (Ubuntu 24.04)?

Needed: Python 3.10 (through `pyenv`), oneAPI compiler and FPGA support package 2024.2.x, Cyclone V device files for the installed Quartus Standard 22.1std.1 (build 917), Questa, and a working CMake (the current `~/.local/bin/cmake` is broken).

The user must provide sudo access, accept Intel's terms, and confirm that their Quartus Standard licence works. Leave Quartus Pro 22.4 alone.

Done when each tool prints its version and Quartus lists `5CSEBA6U23I7`. Record versions, install paths and setup commands.

## Comments

### 2026-12-21: partly done, waiting for the user

**Done and checked**

- Python 3.10.21 installed at `~/.pyenv/versions/3.10.21` (the `pyenv` global version is unchanged). No Tk support, which only matters for pop-up plot windows.
- CMake 3.28.3 works at `/usr/bin/cmake`. The broken `~/.local/bin/cmake` comes first in `PATH`, so call `/usr/bin/cmake` or put `/usr/bin` first.

**Found**

- The shell sets `CC=riscv32-unknown-elf-gcc`. This broke the Python build. Run `unset CC` before any build in this project.
- Quartus Standard 22.1 has device files for Arria 10 only.
- Pinned oneAPI packages: `intel-oneapi-compiler-dpcpp-cpp-2025.0` and `intel-oneapi-compiler-fpga-2025.0`, both 2025.0.4-1519. At least 0.8 GB to download and 3.5 GB installed.
- The Quartus 23.1std installer links tried on `downloads.intel.com` now redirect to a support page. `altera.com` refuses automated access, so the user must download these files in a browser.
- Licence coverage for Quartus Standard 23.1std is unknown: none of the five configured licence servers answered `lmstat`.
- `lmutil` from Quartus does not start directly on Ubuntu 24.04 (missing `/lib64/ld-lsb-x86-64.so.3`). It does start through `/lib64/ld-linux-x86-64.so.2`. Other tools using the same loader may be affected.

**Still to do**

- [x] User: accept Intel's licence and install the two oneAPI packages (needs `sudo`)
- [x] User: add the Cyclone V device files for 22.1std.1 (build 917) to Quartus Standard 22.1
- [x] User: confirm the Quartus Standard licence works
- [x] User: get Questa and its licence (needed for simulation only)
- [x] Agent: check that `icpx`, Quartus and Questa print their versions, and that Quartus lists `5CSEBA6U23I7`

### 2026-12-21: plan changed to oneAPI 2024.2 with Quartus Standard 22.1

The user chose to use the Quartus version already installed. This replaces the 2025.0 packages and the Quartus 23.1std download listed above.

- Intel's oneAPI 2024 system requirements pair Cyclone V with "Quartus Prime Standard Edition version 22.1 std or version 23.1std": https://www.intel.com/content/www/us/en/developer/articles/system-requirements/oneapi-dpcpp/2024.html
- Packages: `intel-oneapi-compiler-dpcpp-cpp-2024.2` and `intel-oneapi-compiler-fpga-2024.2`, latest 2024.2.3-35 in Intel's APT index.
- Ubuntu 24.04 is not listed for 2024.2 (20.04 and 22.04 appear to be). Quartus 22.1 starts on this PC, but a full build is untested.
- Quartus Pro 22.4 does not start here: `libncurses.so.5` is missing. Not needed for this project.
- Mentor Questa Core Prime 2020.4 is installed. Whether oneAPI accepts it is unknown.

## Answer

Resolved 2026-12-21. This set installs and works on this PC (Ubuntu 24.04):

| Tool | Version |
|---|---|
| Python | 3.10.21 (`pyenv`) |
| CMake | 3.28.3 (`/usr/bin/cmake`) |
| oneAPI compiler and FPGA support | 2024.2.1 (packages 2024.2.3-35) |
| Quartus Prime Standard | 22.1std.1 build 917, with Cyclone V device files |
| Questa | Mentor Questa Core Prime 2020.4, already installed |

**Setup:** `source .scratch/hls4ml-de10nano/assets/env.sh` ([env.sh](../assets/env.sh)). It changes only the current shell.

**Checked for `5CSEBA6U23I7`:**

- Quartus: full compile of a small multiply-accumulate design, which also shows the Standard licence works. About 25 s.
- oneAPI: a small [test design](../assets/toolchain-check.cpp) gives the right answer in emulation and in Questa simulation, and generates RTL and a report.

**Ubuntu 24.04 workaround:** Questa 2020.4's bundled GCC 7.4 linker cannot read the system libraries (`.relr.dyn` error). A [vsim wrapper](../assets/bin/vsim) makes Questa use `/usr/bin/gcc`. `env.sh` puts it on `PATH`.

**Not checked:** any hls4ml design, compiling oneAPI's RTL in Quartus, and Questa Starter Edition (students would need it; see the Quartus Lite ticket).
