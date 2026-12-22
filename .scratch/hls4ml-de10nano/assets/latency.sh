#!/bin/bash
# PROTOTYPE. latency.sh <ip_export.prj dir> <new work dir> <input pipe id> <output pipe id>
# Runs fc-direct/latency_tb.sv on an exported IP: first with one image at a time (GAP=1), then back to back.
A=$(cd "$(dirname "$0")" && pwd); X=$(realpath "$1"); mkdir -p "$2"; cd "$2"
Q=/eda/mentor/2020-21/RHELx86/QUESTA-CORE-PRIME_2020.4/questasim/linux_x86_64; L=$QUARTUS_ROOTDIR/eda/sim_lib
$A/../../../src/hls4ml/.venv/bin/python - <<'P' 2>/dev/null
import tensorflow as tf
_,(x,y)=tf.keras.datasets.mnist.load_data(); open("px.hex","w").write("\n".join("%02x"%v for v in x[:20].flatten()))
P
F=$(sed -n '/QUARTUS_SYNTH QUARTUS_SYNTH/,/SIM_VERILOG/p' $X/*_di_hw.tcl | awk '/^add_fileset_file/{gsub(/"/,"");sub(/^\.\//,"",$5);print $5}' | awk '!s[$0]++')
for f in $(echo "$F" | grep "hex$"); do ln -sf $X/$f .; done
echo "$F" | grep -v "hex$\|svh$" | sed "s#^#$X/#" > src.f
sed "s/Flatten2InputPipeID/$3/g; s/Layer9OutPipeID/$4/g; s/N\*3000 + 5000/N*40000/" $A/fc-direct/latency_tb.sv > tb.sv
$Q/vlib work >/dev/null; $Q/vlog -quiet $L/altera_mf.v $L/220model.v; $Q/vlog -quiet -sv $L/altera_lnsim.sv
$Q/vlog -quiet -sv +incdir+$X/ip +incdir+$X/kernel_hdl -f src.f tb.sv 2>&1 | grep Error | head
for g in 1 0; do vsim -c -quiet -suppress 3009 tb +GAP=$g -do "run -all; quit -f" > lat$g.log 2>&1; done
for g in 1 0; do echo "GAP=$g"; grep -E "OUT|TIMEOUT|\*\* (Error|Fatal)" lat$g.log | sed 's/.*|//' | head -4; done
