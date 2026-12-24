#!/bin/bash
# Builds the DE10-Nano board design around one exported hls4ml IP.
#
# Usage: build_board.sh <myproject.fpga_ip_export.prj folder> <new build folder>
#
# Run "source .scratch/hls4ml-de10nano/assets/env.sh" first (Quartus 22.1 Standard).
# Result: <build folder>/opencl.rbf, a compressed bitstream. Copy it to the FAT partition of
# the OpenCL SD card under that name; U-Boot loads it at boot.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ip=$(realpath "$1")
mkdir "$2"; cd "$2"

# 1. nn_ip.sv: gives the IP the fixed port names nn_wrapper.sv expects
"$here/make_nn_ip.sh" "$ip" nn_ip.sv

# 2. Platform Designer system: clock, ARM, lightweight bridge
qsys-script --cmd="set board_dir $here" --script="$here/hps_system.tcl" > qsys.log 2>&1
qsys-generate hps_system.qsys --synthesis=VERILOG --part=5CSEBA6U23I7 >> qsys.log 2>&1 ||
  { grep -E "Error" qsys.log | head; exit 1; }

# 3. Quartus project
{
  echo 'set_global_assignment -name FAMILY "Cyclone V"'
  echo 'set_global_assignment -name DEVICE 5CSEBA6U23I7'
  echo 'set_global_assignment -name TOP_LEVEL_ENTITY top'
  echo 'set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files'
  echo "set_global_assignment -name NUM_PARALLEL_PROCESSORS ${JOBS:-8}"
  echo 'set_global_assignment -name SDC_FILE top.sdc'
  echo 'set_global_assignment -name QIP_FILE hps_system/synthesis/hps_system.qip'
  echo "set_global_assignment -name SYSTEMVERILOG_FILE $here/top.sv"
  echo "set_global_assignment -name SYSTEMVERILOG_FILE $here/nn_wrapper.sv"
  echo 'set_global_assignment -name SYSTEMVERILOG_FILE nn_ip.sv'
  echo "set_global_assignment -name SEARCH_PATH $ip/ip"
  # the IP's own files, as listed in its Platform Designer description
  sed -n '/QUARTUS_SYNTH QUARTUS_SYNTH/,/SIM_VERILOG/p' "$ip"/*_di_hw.tcl | awk '/^add_fileset_file/{gsub(/"/,"",$0);
    t=($3=="SYSTEM_VERILOG")?"SYSTEMVERILOG_FILE":($3=="VERILOG")?"VERILOG_FILE":($3=="VHDL")?"VHDL_FILE":($3=="SDC")?"SDC_FILE":"MISC_FILE"; print t,$5}' |
    sort -u -k2 --stable | while read -r t f; do echo "set_global_assignment -name $t $ip/${f#./}"; done
  # compressed bitstream, as the OpenCL SD card's MSEL setting expects
  echo 'set_global_assignment -name ON_CHIP_BITSTREAM_DECOMPRESSION ON'
  cat "$here/pins.qsf"
} > top.qsf
cat > top.sdc <<'SDC'
create_clock -name clk50 -period 20 [get_ports fpga_clk_50]
derive_pll_clocks
derive_clock_uncertainty
set_false_path -from [get_ports fpga_reset_n]
set_false_path -to [get_ports fpga_led_output[*]]
# Fitter only: extra hold margin inside the 50 MHz domain. Without it, paths from weight RAM to
# multiplier can miss hold by a few ps at -40 C, and the fitter ignores set_clock_uncertainty -hold.
if {[string match "quartus_fit*" $::quartus(nameofexecutable)]} {
  set_min_delay -from [get_clocks clk50] -to [get_clocks clk50] 0.3
}
SDC

# 4. Compile. The DDR pin settings come from a script Platform Designer generated;
#    it needs the netlist from analysis first.
run() { "$@" >> compile.log 2>&1 || { grep -E "^ *Error" compile.log | head; exit 1; }; }
run quartus_map top
run quartus_sta -t hps_system/synthesis/submodules/hps_sdram_p0_pin_assignments.tcl top
run quartus_fit top
run quartus_asm top
run quartus_sta top
run quartus_cpf -c -o bitstream_compression=on output_files/top.sof opencl.rbf

# 5. Summary: resources, and the 50 MHz clock's worst slack over the four timing corners
grep -E "Logic utilization|Total registers|Total RAM Blocks|Total DSP Blocks" output_files/top.fit.summary
for k in Setup Hold; do
  awk -v k="$k" '$0 ~ "^; .* Model " k " Summary" {f=1} f && /^; clk50 / {split($0, a, ";"); print a[3] + 0; f=0}' \
    output_files/top.sta.rpt | sort -g | head -1 | sed "s/^/clk50 worst $k slack (ns): /"
done
ls -l opencl.rbf
