// Top level of the hls4ml board design for the DE10-Nano.
// Port names match the DE10-Nano OpenCL board project, so its pin settings (pins.qsf) apply.
module top (
    input  wire        fpga_clk_50,
    input  wire        fpga_reset_n,       // KEY0: press to reset the network
    output wire [3:0]  fpga_led_output,
    // DDR3 of the ARM
    output wire [14:0] memory_mem_a,
    output wire [2:0]  memory_mem_ba,
    output wire        memory_mem_ck,
    output wire        memory_mem_ck_n,
    output wire        memory_mem_cke,
    output wire        memory_mem_cs_n,
    output wire        memory_mem_ras_n,
    output wire        memory_mem_cas_n,
    output wire        memory_mem_we_n,
    output wire        memory_mem_reset_n,
    inout  wire [31:0] memory_mem_dq,
    inout  wire [3:0]  memory_mem_dqs,
    inout  wire [3:0]  memory_mem_dqs_n,
    output wire        memory_mem_odt,
    output wire [3:0]  memory_mem_dm,
    input  wire        memory_oct_rzqin,
    // ARM peripherals: Ethernet, USB, SD card, UART, I2C, LED
    inout  wire        emac_mdio,
    output wire        emac_mdc,
    output wire        emac_tx_ctl,
    output wire        emac_tx_clk,
    output wire [3:0]  emac_txd,
    input  wire        emac_rx_ctl,
    input  wire        emac_rx_clk,
    input  wire [3:0]  emac_rxd,
    inout  wire        hps_usb1_D0, hps_usb1_D1, hps_usb1_D2, hps_usb1_D3,
    inout  wire        hps_usb1_D4, hps_usb1_D5, hps_usb1_D6, hps_usb1_D7,
    input  wire        hps_usb1_CLK,
    output wire        hps_usb1_STP,
    input  wire        hps_usb1_DIR,
    input  wire        hps_usb1_NXT,
    inout  wire        sd_cmd,
    output wire        sd_clk,
    inout  wire [3:0]  sd_d,
    input  wire        uart_rx,
    output wire        uart_tx,
    inout  wire        led,
    inout  wire        i2c_scl,
    inout  wire        i2c_sda
);
  wire [7:0]  lw_address;
  wire [31:0] lw_writedata, lw_readdata;
  wire        lw_read, lw_write, lw_readdatavalid, lw_waitrequest;
  wire [3:0]  leds;

  // power-on reset for the bridge side of the system
  reg [3:0] por = 4'd0;
  always @(posedge fpga_clk_50) if (!por[3]) por <= por + 4'd1;

  hps_system u_sys (
      .clk_clk(fpga_clk_50),
      .reset_reset_n(por[3]),
      .lw_address(lw_address), .lw_read(lw_read), .lw_write(lw_write),
      .lw_writedata(lw_writedata), .lw_readdata(lw_readdata),
      .lw_readdatavalid(lw_readdatavalid), .lw_waitrequest(lw_waitrequest),
      .lw_byteenable(), .lw_burstcount(), .lw_debugaccess(),
      // FPGA-to-memory port: present to match the boot loader, never used
      .sdram0_address(27'd0), .sdram0_burstcount(8'd1), .sdram0_read(1'b0), .sdram0_write(1'b0),
      .sdram0_writedata(256'd0), .sdram0_byteenable(32'd0),
      .sdram0_waitrequest(), .sdram0_readdata(), .sdram0_readdatavalid(),
      .memory_mem_a(memory_mem_a), .memory_mem_ba(memory_mem_ba), .memory_mem_ck(memory_mem_ck),
      .memory_mem_ck_n(memory_mem_ck_n), .memory_mem_cke(memory_mem_cke), .memory_mem_cs_n(memory_mem_cs_n),
      .memory_mem_ras_n(memory_mem_ras_n), .memory_mem_cas_n(memory_mem_cas_n), .memory_mem_we_n(memory_mem_we_n),
      .memory_mem_reset_n(memory_mem_reset_n), .memory_mem_dq(memory_mem_dq), .memory_mem_dqs(memory_mem_dqs),
      .memory_mem_dqs_n(memory_mem_dqs_n), .memory_mem_odt(memory_mem_odt), .memory_mem_dm(memory_mem_dm),
      .memory_oct_rzqin(memory_oct_rzqin),
      .peripheral_hps_io_emac1_inst_MDIO(emac_mdio), .peripheral_hps_io_emac1_inst_MDC(emac_mdc),
      .peripheral_hps_io_emac1_inst_TX_CLK(emac_tx_clk), .peripheral_hps_io_emac1_inst_TX_CTL(emac_tx_ctl),
      .peripheral_hps_io_emac1_inst_TXD0(emac_txd[0]), .peripheral_hps_io_emac1_inst_TXD1(emac_txd[1]),
      .peripheral_hps_io_emac1_inst_TXD2(emac_txd[2]), .peripheral_hps_io_emac1_inst_TXD3(emac_txd[3]),
      .peripheral_hps_io_emac1_inst_RX_CLK(emac_rx_clk), .peripheral_hps_io_emac1_inst_RX_CTL(emac_rx_ctl),
      .peripheral_hps_io_emac1_inst_RXD0(emac_rxd[0]), .peripheral_hps_io_emac1_inst_RXD1(emac_rxd[1]),
      .peripheral_hps_io_emac1_inst_RXD2(emac_rxd[2]), .peripheral_hps_io_emac1_inst_RXD3(emac_rxd[3]),
      .peripheral_hps_io_sdio_inst_CMD(sd_cmd), .peripheral_hps_io_sdio_inst_CLK(sd_clk),
      .peripheral_hps_io_sdio_inst_D0(sd_d[0]), .peripheral_hps_io_sdio_inst_D1(sd_d[1]),
      .peripheral_hps_io_sdio_inst_D2(sd_d[2]), .peripheral_hps_io_sdio_inst_D3(sd_d[3]),
      .peripheral_hps_io_uart0_inst_RX(uart_rx), .peripheral_hps_io_uart0_inst_TX(uart_tx),
      .peripheral_hps_io_gpio_inst_GPIO53(led),
      .peripheral_hps_io_i2c1_inst_SDA(i2c_sda), .peripheral_hps_io_i2c1_inst_SCL(i2c_scl),
      .peripheral_hps_io_usb1_inst_D0(hps_usb1_D0), .peripheral_hps_io_usb1_inst_D1(hps_usb1_D1),
      .peripheral_hps_io_usb1_inst_D2(hps_usb1_D2), .peripheral_hps_io_usb1_inst_D3(hps_usb1_D3),
      .peripheral_hps_io_usb1_inst_D4(hps_usb1_D4), .peripheral_hps_io_usb1_inst_D5(hps_usb1_D5),
      .peripheral_hps_io_usb1_inst_D6(hps_usb1_D6), .peripheral_hps_io_usb1_inst_D7(hps_usb1_D7),
      .peripheral_hps_io_usb1_inst_CLK(hps_usb1_CLK), .peripheral_hps_io_usb1_inst_STP(hps_usb1_STP),
      .peripheral_hps_io_usb1_inst_DIR(hps_usb1_DIR), .peripheral_hps_io_usb1_inst_NXT(hps_usb1_NXT));

  nn_wrapper u_nn (
      .clk(fpga_clk_50), .reset_n(por[3] & fpga_reset_n),
      .address(lw_address), .read(lw_read), .write(lw_write), .writedata(lw_writedata),
      .readdata(lw_readdata), .readdatavalid(lw_readdatavalid), .waitrequest(lw_waitrequest),
      .leds(leds));

  assign fpga_led_output = leds;
endmodule
