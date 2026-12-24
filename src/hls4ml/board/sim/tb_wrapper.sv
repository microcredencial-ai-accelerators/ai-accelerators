// Testbench: drives nn_wrapper over Avalon-MM the way the ARM program does
// (196 pixel writes, START, poll STATUS, read the scores), for the first N test images.
// Prints one line per image: "OUT <n> <ten scores> | ipcyc <c> totcyc <c>".
`timescale 1ns/1ps
module tb;
  parameter N = 20;
  logic clk = 0, rst_n = 0; always #10 clk = ~clk;
  logic [7:0] address = 0; logic read = 0, write = 0; logic [31:0] writedata = 0;
  wire [31:0] readdata; wire readdatavalid, waitrequest; wire [3:0] leds;
  logic [7:0] px [0:N*784-1];

  nn_wrapper dut(.clk(clk), .reset_n(rst_n), .address(address), .read(read), .write(write),
      .writedata(writedata), .readdata(readdata), .readdatavalid(readdatavalid),
      .waitrequest(waitrequest), .leds(leds));

  task automatic wr(input [7:0] a, input [31:0] d);
    @(posedge clk); address <= a; writedata <= d; write <= 1;
    do @(posedge clk); while (waitrequest);
    write <= 0;
    repeat (3) @(posedge clk);          // the bridge is slow; leave gaps like the real one
  endtask
  task automatic rd(input [7:0] a, output [31:0] d);
    @(posedge clk); address <= a; read <= 1;
    do @(posedge clk); while (waitrequest);
    read <= 0;
    while (!readdatavalid) @(posedge clk);
    d = readdata;
  endtask

  initial begin
    logic [31:0] v, s [0:4], ipc, totc;
    $readmemh("px.hex", px);
    repeat (20) @(posedge clk); rst_n <= 1; repeat (20) @(posedge clk);
    rd(8'h00, v); $display("ID %h", v);
    wr(8'h04, 32'h2); wr(8'h04, 32'h0);                  // reset, as the ARM program does
    do rd(8'h04, v); while (v[3]);
    for (int n = 0; n < N; n++) begin
      for (int w = 0; w < 196; w++)
        wr(8'h08, {px[n*784 + 4*w + 3], px[n*784 + 4*w + 2], px[n*784 + 4*w + 1], px[n*784 + 4*w]});
      wr(8'h04, 32'h1);
      do rd(8'h04, v); while (!v[0]);
      for (int k = 0; k < 5; k++) rd(8'h10 + 4*k, s[k]);
      rd(8'h24, ipc); rd(8'h28, totc);
      $write("OUT %0d", n);
      for (int k = 0; k < 10; k++) $write(" %0d", $signed(s[k/2][16*(k%2) +: 16]));
      $display(" | ipcyc %0d totcyc %0d", ipc, totc);
    end
    rd(8'h34, v); $display("NIMG %0d", v);
    rd(8'h30, v); $display("EXC %h", v);
    $finish;
  end
  initial begin #(N * 200us); $display("TIMEOUT"); $finish; end
endmodule
