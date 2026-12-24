// Connects an exported hls4ml IP (module nn_ip, made by build_board.sh) to the ARM's
// lightweight bridge. The same wrapper serves all four networks.
//
// Register map, byte offsets from 0xFF200000. All registers are 32 bits.
//   0x00  ID       read   0x484C5334 ("HLS4")
//   0x04  CTRL     write  bit 0: START. Streams the stored image into the IP and starts it once.
//                         bit 1: RESET. Resets the IP and the wrapper (write 0 afterwards).
//         STATUS   read   bit 0: DONE, scores valid.  bit 1: BUSY.  bit 2: IP ready for a start.
//                         bit 3: IN RESET, wait for it to clear before writing pixels.
//                         bits 25:16: pixels stored so far.
//   0x08  PIXELS   write  four pixels, first pixel in bits 7:0. 196 writes make one image.
//                         The write position returns to 0 at every START.
//   0x10  SCORE0   read   digit 0 in bits 15:0, digit 1 in bits 31:16 (signed, 9 fraction bits)
//   0x14  SCORE1   read   digits 2 and 3     ...   0x20 SCORE4: digits 8 and 9
//   0x24  IPCYC    read   clock cycles from the first pixel entering the IP to the scores leaving it
//   0x28  TOTCYC   read   clock cycles from START to the scores leaving the IP
//   0x2C  NPIX     read   pixels the IP has taken since START
//   0x30  EXC      read   bits 31:0 of the IP's device_exception_bus (0 when healthy)
//   0x34  NIMG     read   images finished since reset
//
// The image is stored first and then streamed at one pixel per clock, so IPCYC measures
// the IP alone, as in simulation, and not the speed of the ARM's writes.
module nn_wrapper (
    input  logic        clk,
    input  logic        reset_n,
    // Avalon-MM slave (from the lightweight bridge)
    input  logic [7:0]  address,
    input  logic        read,
    input  logic        write,
    input  logic [31:0] writedata,
    output logic [31:0] readdata,
    output logic        readdatavalid,
    output logic        waitrequest,
    output logic [3:0]  leds
);
  localparam int NPIXELS = 784, NWORDS = NPIXELS / 4;

  // ---- reset: power-on, plus the RESET bit -------------------------------------------
  // Any reset request holds the IP and the wrapper in reset for 256 clocks.
  logic soft_reset = 1'b0;
  logic [2:0] rst_sync = '0;
  logic [8:0] rst_count = '0;
  always_ff @(posedge clk) begin
    rst_sync <= {rst_sync[1:0], reset_n & ~soft_reset};
    if (!rst_sync[2]) rst_count <= '0;
    else if (!rst_count[8]) rst_count <= rst_count + 9'd1;
  end
  wire rst_n = rst_count[8];

  // ---- IP --------------------------------------------------------------------------------
  logic        ip_start, ip_start_ready, in_valid, in_ready, out_valid;
  logic [7:0]  in_data;
  logic [159:0] out_data;
  logic [63:0] exc;
  nn_ip u_ip (
      .clock(clk), .resetn(rst_n),
      .start(ip_start), .start_ready(ip_start_ready),
      .in_data(in_data), .in_valid(in_valid), .in_ready(in_ready),
      .out_data(out_data), .out_valid(out_valid), .out_ready(1'b1),
      .exception(exc));

  // ---- image store: 196 words of four pixels, one M10K block -----------------------------
  logic [31:0] image [0:NWORDS-1];
  logic [7:0]  wptr, raddr;
  logic [31:0] q;
  wire pix_write = write && address == 8'h08;
  always_ff @(posedge clk) begin
    if (pix_write) image[wptr] <= writedata;
    q <= image[raddr];
  end

  // ---- control ---------------------------------------------------------------------------
  wire start_cmd = write && address == 8'h04 && writedata[0];
  logic        busy, done, streaming, counting_ip;
  logic [1:0]  fetch;          // waits for the first word to come out of the store
  logic [31:0] word;
  logic [9:0]  npix;
  logic [31:0] ipcyc, totcyc, nimg;
  logic [159:0] scores;

  assign in_data = word[8*npix[1:0] +: 8];

  always_ff @(posedge clk) begin
    if (write && address == 8'h04) soft_reset <= writedata[1];
    if (!rst_n) begin
      wptr <= '0; raddr <= '0; busy <= 1'b0; done <= 1'b0; streaming <= 1'b0; fetch <= '0;
      in_valid <= 1'b0; ip_start <= 1'b0; counting_ip <= 1'b0; npix <= '0;
      ipcyc <= '0; totcyc <= '0; nimg <= '0; scores <= '0;
    end else begin
      if (pix_write) wptr <= (wptr == NWORDS - 1) ? 8'd0 : wptr + 8'd1;

      if (start_cmd && !busy) begin
        busy <= 1'b1; done <= 1'b0; ip_start <= 1'b1; wptr <= '0;
        raddr <= '0; fetch <= 2'd2; streaming <= 1'b1; npix <= '0;
        ipcyc <= '0; totcyc <= '0; counting_ip <= 1'b0;
      end

      if (ip_start && ip_start_ready) ip_start <= 1'b0;    // exactly one start per image

      // first word: raddr was set to 0 two cycles ago, so q now holds word 0
      if (streaming && fetch != 0) begin
        fetch <= fetch - 2'd1;
        if (fetch == 2'd1) begin word <= q; in_valid <= 1'b1; raddr <= 8'd1; end
      end

      if (in_valid && in_ready) begin
        counting_ip <= 1'b1;
        npix <= npix + 10'd1;
        if (npix == NPIXELS - 1) begin in_valid <= 1'b0; streaming <= 1'b0; end
        else if (npix[1:0] == 2'd3) begin word <= q; raddr <= raddr + 8'd1; end
      end

      if (busy) totcyc <= totcyc + 32'd1;
      if (counting_ip || (in_valid && in_ready)) ipcyc <= ipcyc + 32'd1;

      if (out_valid) begin
        scores <= out_data; done <= 1'b1; busy <= 1'b0; counting_ip <= 1'b0; nimg <= nimg + 32'd1;
      end
    end
  end

  // ---- reads: one cycle latency ----------------------------------------------------------
  assign waitrequest = 1'b0;
  always_ff @(posedge clk) begin
    readdatavalid <= read;
    case (address)
      8'h00: readdata <= 32'h484C_5334;
      8'h04: readdata <= {6'd0, wptr * 10'd4, 12'd0, ~rst_n, ip_start_ready, busy, done};
      8'h10: readdata <= scores[31:0];
      8'h14: readdata <= scores[63:32];
      8'h18: readdata <= scores[95:64];
      8'h1C: readdata <= scores[127:96];
      8'h20: readdata <= scores[159:128];
      8'h24: readdata <= ipcyc;
      8'h28: readdata <= totcyc;
      8'h2C: readdata <= {22'd0, npix};
      8'h30: readdata <= exc[31:0];
      8'h34: readdata <= nimg;
      default: readdata <= 32'h0;
    endcase
  end

  // ---- LEDs: 0 blinks when this design is loaded, 1 busy, 2 done, 3 toggles per image ----
  logic [24:0] blink;
  always_ff @(posedge clk) blink <= blink + 25'd1;
  assign leds = {nimg[0], done, busy, blink[24]};
endmodule
