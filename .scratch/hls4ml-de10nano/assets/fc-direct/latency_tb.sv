// PROTOTYPE, throwaway: feeds N images to the exported IP, prints scores and cycle counts.
`timescale 1ns/1ps
module tb;
  parameter N = 20;
  reg clk = 0, rstn = 0; always #10 clk = ~clk;
  reg [7:0] px [0:N*784-1]; reg [7:0] d; reg v = 0; wire rdy; wire [159:0] q; wire ov;
  wire sr, dn; reg start = 0; int cyc = 0, i = 0, n = 0, started = 0, first [0:N-1], last [0:N-1], prev = 0;
  always @(posedge clk) cyc <= cyc + 1;
  myproject_fpga_ip_export_di u(.clock(clk), .resetn(rstn),
    .Myproject_streaming_start(start), .Myproject_streaming_ready_out(sr), .Myproject_streaming_done(dn), .Myproject_streaming_ready_in(1'b1), .device_exception_bus(),
    .avm_channel_id_acl_c_Flatten2InputPipeID_pipe_channel_read_data(px[i < N*784 ? i : 0]), .avm_channel_id_acl_c_Flatten2InputPipeID_pipe_channel_read_ready(rdy), .avm_channel_id_acl_c_Flatten2InputPipeID_pipe_channel_read_valid(v),
    .avm_channel_id_acl_c_Layer9OutPipeID_pipe_channel_write_data(q), .avm_channel_id_acl_c_Layer9OutPipeID_pipe_channel_write_ready(1'b1), .avm_channel_id_acl_c_Layer9OutPipeID_pipe_channel_write_valid(ov));
  // GAP=1: next image only after the previous result. GAP=0: back to back.
  int gap = 1, allowed = 1;
  initial begin
    $readmemh("px.hex", px); void'($value$plusargs("GAP=%d", gap)); if (!gap) allowed = N;
    repeat (50) @(posedge clk); rstn <= 1;
  end
  always @(posedge clk) if (rstn && cyc > 300) begin
    if (start && sr) started++; // one start per image: a start without its pixels holds back the previous result
    start <= started < allowed && started < N;
    if (v && rdy) begin if (i % 784 == 0) first[i/784] = cyc; if (i % 784 == 783) last[i/784] = cyc; i = i + 1; end
    if (ov) begin
      $write("OUT %0d", n); for (int k = 0; k < 10; k++) $write(" %0d", $signed(q[16*k +: 16]));
      $display(" | latency %0d after_last_pixel %0d interval %0d", cyc - first[n], cyc - last[n], cyc - prev);
      prev = cyc; n++; if (gap) allowed++;
      if (n == N) $finish;
    end
    v <= i < allowed * 784 && i < N*784;
    if (cyc > N*3000 + 5000) begin $display("TIMEOUT in=%0d out=%0d", i, n); $finish; end
  end
endmodule
