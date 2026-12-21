# Tool environment for the hls4ml DE10-Nano work on this PC.
# Usage: source .scratch/hls4ml-de10nano/assets/env.sh   (affects only the current shell)
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

unset CC CXX                          # the login shell sets CC to a RISC-V compiler
unset COREDLA_ROOT SOPC_KIT_NIOS2     # point at Quartus Pro 22.4 / FPGA AI Suite tools
source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1

# Quartus Standard 22.1, ahead of Quartus Pro 22.4
export QUARTUS_ROOTDIR=/opt/FPGA/Intel/intelFPGA/22.1std/quartus
export QUARTUS_ROOTDIR_OVERRIDE="$QUARTUS_ROOTDIR"
export QSYS_ROOTDIR="$QUARTUS_ROOTDIR/sopc_builder/bin"

# _here/bin: vsim wrapper for Ubuntu 24.04. /usr/bin: working cmake, ahead of ~/.local/bin
export PATH="$_here/bin:$QUARTUS_ROOTDIR/bin:$QSYS_ROOTDIR:$HOME/.pyenv/versions/3.10.21/bin:/usr/bin:$PATH"
unset _here
