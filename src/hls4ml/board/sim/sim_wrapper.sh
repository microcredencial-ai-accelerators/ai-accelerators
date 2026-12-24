#!/bin/bash
# Simulates nn_wrapper.sv with one exported hls4ml IP in Questa, driven like the ARM program.
#
# Usage: sim_wrapper.sh <myproject.fpga_ip_export.prj folder> <new work folder> [scores.npy]
#
# With scores.npy (from the build script's emulation), it also counts how many of the first
# 20 images give scores identical to emulation.
# Run "source .scratch/hls4ml-de10nano/assets/env.sh" first.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ip=$(realpath "$1"); scores=${3:+$(realpath "$3")}
mkdir "$2"; cd "$2"
Q=${QUESTA_BIN:-/eda/mentor/2020-21/RHELx86/QUESTA-CORE-PRIME_2020.4/questasim/linux_x86_64}
L=$QUARTUS_ROOTDIR/eda/sim_lib
py=$here/../../.venv/bin/python

# first 20 test images, one byte per line
$py - "$here/../../../../data/t10k-images.idx3-ubyte" <<'P'
import sys
d = open(sys.argv[1], "rb").read()[16:16 + 20 * 784]
open("px.hex", "w").write("\n".join("%02x" % b for b in d))
P

"$here/../make_nn_ip.sh" "$ip" nn_ip.sv > /dev/null
files=$(sed -n '/QUARTUS_SYNTH QUARTUS_SYNTH/,/SIM_VERILOG/p' "$ip"/*_di_hw.tcl |
  awk '/^add_fileset_file/{gsub(/"/,"");sub(/^\.\//,"",$5);print $5}' | awk '!s[$0]++')
for f in $(echo "$files" | grep "hex$"); do ln -sf "$ip/$f" .; done
echo "$files" | grep -v "hex$\|svh$" | sed "s#^#$ip/#" > src.f

$Q/vlib work > /dev/null
$Q/vlog -quiet $L/altera_mf.v $L/220model.v
$Q/vlog -quiet -sv $L/altera_lnsim.sv
$Q/vlog -quiet -sv +incdir+$ip/ip +incdir+$ip/kernel_hdl -f src.f nn_ip.sv "$here/../nn_wrapper.sv" "$here/tb_wrapper.sv"
vsim -c -quiet -suppress 3009 tb -do "run -all; quit -f" > sim.log 2>&1 || true
grep -E "^# (ID|OUT|NIMG|EXC|TIMEOUT)|\*\* (Error|Fatal)" sim.log | sed 's/^# //' | head -30

if [ -n "$scores" ]; then
  $py - "$scores" <<'P'
import re, sys
import numpy as np
want = np.load(sys.argv[1])[:20]
got = np.array([[int(v) for v in m.group(1).split()]
                for m in re.finditer(r"# OUT \d+ (.*?) \|", open("sim.log").read())]) / 512
print(len(got), "images,", int((got == want[:len(got)]).all(1).sum()), "identical to emulation")
P
fi
