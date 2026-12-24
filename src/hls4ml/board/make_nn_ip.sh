#!/bin/bash
# Usage: make_nn_ip.sh <myproject.fpga_ip_export.prj folder> <output .sv>
# Writes module nn_ip: the exported hls4ml IP with the fixed port names nn_wrapper.sv expects.
# The pipe names differ between networks (Input1PipeID, Conv2DInputPipeID, ...).
set -euo pipefail
ip=$(realpath "$1")
top=$ip/myproject_fpga_ip_export_di.sv
in=$(grep -oE 'avm_channel_id_acl_c_[A-Za-z0-9]+_pipe_channel_read_data' "$top" | head -1 | sed 's/_read_data$//')
out=$(grep -oE 'avm_channel_id_acl_c_[A-Za-z0-9]+_pipe_channel_write_data' "$top" | head -1 | sed 's/_write_data$//')
grep -qE "\[7:0\] ${in}_read_data" "$top" || { echo "input is not 8 bits wide: $in"; exit 1; }
grep -qE "\[159:0\] ${out}_write_data" "$top" || { echo "output is not 160 bits wide: $out"; exit 1; }
cat > "$2" <<EOF
// Made by make_nn_ip.sh for $ip
module nn_ip (
    input  logic clock, resetn, start, out_ready, in_valid,
    output logic start_ready, in_ready, out_valid,
    input  logic [7:0] in_data,
    output logic [159:0] out_data,
    output logic [63:0] exception);
  myproject_fpga_ip_export_di u (
      .clock(clock), .resetn(resetn), .device_exception_bus(exception),
      .Myproject_streaming_start(start), .Myproject_streaming_ready_out(start_ready),
      .Myproject_streaming_done(), .Myproject_streaming_ready_in(1'b1),
      .${in}_read_data(in_data), .${in}_read_valid(in_valid), .${in}_read_ready(in_ready),
      .${out}_write_data(out_data), .${out}_write_valid(out_valid), .${out}_write_ready(out_ready));
endmodule
EOF
echo "IP pipes: ${in#avm_channel_id_acl_c_} -> ${out#avm_channel_id_acl_c_}"

