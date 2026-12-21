// PROTOTYPE, throwaway: registers around the exported IP so it compiles with few pins.
module top(input clk, input rst_n, input sin, input start, input in_valid, input out_ready, input load,
           output start_ready, output done, output in_ready, output out_valid, output reg sout);
  reg [7:0] in_sr; reg [159:0] out_sr; reg [63:0] exc_r; reg [3:0] c; reg [1:0] rs;
  reg sr_r, dn_r, ir_r, ov_r; wire sr, dn, ir, ov; wire [159:0] od; wire [63:0] exc;
  always @(posedge clk) begin
    rs <= {rs[0], rst_n}; c <= {start, in_valid, out_ready, load};
    in_sr <= {in_sr[6:0], sin};
    if (c[0]) out_sr <= od; else out_sr <= {out_sr[158:0], ^exc_r};
    exc_r <= exc; sout <= out_sr[159]; sr_r <= sr; dn_r <= dn; ir_r <= ir; ov_r <= ov;
  end
  assign {start_ready, done, in_ready, out_valid} = {sr_r, dn_r, ir_r, ov_r};
  myproject_fpga_ip_export_di u(
    .Myproject_streaming_start(c[3]), .Myproject_streaming_ready_out(sr),
    .Myproject_streaming_done(dn), .Myproject_streaming_ready_in(1'b1),
    .clock(clk), .resetn(rs[1]), .device_exception_bus(exc),
    .avm_channel_id_acl_c_Flatten2InputPipeID_pipe_channel_read_data(in_sr),
    .avm_channel_id_acl_c_Flatten2InputPipeID_pipe_channel_read_ready(ir),
    .avm_channel_id_acl_c_Flatten2InputPipeID_pipe_channel_read_valid(c[2]),
    .avm_channel_id_acl_c_Layer9OutPipeID_pipe_channel_write_data(od),
    .avm_channel_id_acl_c_Layer9OutPipeID_pipe_channel_write_ready(c[1]),
    .avm_channel_id_acl_c_Layer9OutPipeID_pipe_channel_write_valid(ov));
endmodule
