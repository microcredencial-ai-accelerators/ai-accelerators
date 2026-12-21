#!/bin/bash
# PROTOTYPE, throwaway. Usage: quartus.sh <ip_export.prj dir> <new build dir>
set -e; here=$(cd "$(dirname "$0")" && pwd); P=$(realpath "$1"); mkdir "$2"; cd "$2"
{ echo 'set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
set_global_assignment -name TOP_LEVEL_ENTITY top
set_global_assignment -name NUM_PARALLEL_PROCESSORS 8
set_global_assignment -name SDC_FILE top.sdc'
echo "set_global_assignment -name SYSTEMVERILOG_FILE ${TOP:-$here/top.sv}"
echo "set_global_assignment -name SEARCH_PATH $P/ip"
sed -n '/QUARTUS_SYNTH QUARTUS_SYNTH/,/SIM_VERILOG/p' $P/*_di_hw.tcl | awk '/^add_fileset_file/{gsub(/"/,"",$0);
 t=($3=="SYSTEM_VERILOG")?"SYSTEMVERILOG_FILE":($3=="VERILOG")?"VERILOG_FILE":($3=="VHDL")?"VHDL_FILE":($3=="SDC")?"SDC_FILE":"MISC_FILE"; print t,$5}' |
 sort -u -k2 --stable | while read t f; do echo "set_global_assignment -name $t $P/${f#./}"; done; } > top.qsf
cat > top.sdc <<'SDC'
create_clock -period 20 [get_ports clk]
derive_clock_uncertainty
set_false_path -from [all_inputs]
set_false_path -to [all_outputs]
# Fitter only: extra hold margin. Without it, paths from weight RAM to multiplier miss hold by a few ps
# at -40 C. The fitter ignores set_clock_uncertainty -hold here, so use a minimum delay.
if {[string match "quartus_fit*" $::quartus(nameofexecutable)]} {
 set_min_delay -from [get_registers *] -to [get_registers *] 0.3
}
SDC
quartus_sh --flow compile top > compile.log 2>&1 || { grep -E "^ *Error" compile.log | head; exit 1; }
grep -E "Logic utilization|DSP|block memory bits|registers" output_files/top.fit.summary top.fit.summary 2>/dev/null || true
R=$(ls top.sta.rpt output_files/top.sta.rpt 2>/dev/null | head -1)
grep -A6 "Fmax Summary  " $R; grep -A8 "Multicorner Timing" $R; grep -iE "unconstrained|critical warning" compile.log | head
ls *.sof output_files/*.sof 2>/dev/null || true
