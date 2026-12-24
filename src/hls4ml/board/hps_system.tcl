# Platform Designer system for the hls4ml board design.
# Run with: qsys-script --cmd="set board_dir <this folder>" --script=<this folder>/hps_system.tcl
# in the build folder. It writes hps_system.qsys there.
#
#   clk_0  : 50 MHz clock from the FPGA_CLK1_50 pin
#   hps_0  : the ARM, with the settings of the OpenCL board system (hps_params.tcl)
#   lw     : Avalon bridge on the ARM's lightweight bridge (address 0xFF200000).
#            Its master side is exported as "lw" and drives nn_wrapper.sv.

package require -exact qsys 18.0
source [file join $board_dir hps_params.tcl]

create_system hps_system
set_project_property DEVICE_FAMILY {Cyclone V}
set_project_property DEVICE 5CSEBA6U23I7

add_instance clk_0 clock_source
set_instance_parameter_value clk_0 clockFrequency 50000000
set_instance_parameter_value clk_0 clockFrequencyKnown true
set_instance_parameter_value clk_0 resetSynchronousEdges DEASSERT

add_instance hps_0 altera_hps
set ok 0; set skipped {}
foreach {name value} $hps_params {
    if {[catch {set_instance_parameter_value hps_0 $name $value}]} { lappend skipped $name } else { incr ok }
}
send_message info "HPS: $ok parameters copied, [llength $skipped] skipped (derived or renamed): $skipped"
# The ones this design depends on, set explicitly:
set_instance_parameter_value hps_0 LWH2F_Enable true
set_instance_parameter_value hps_0 S2F_Width 0
set_instance_parameter_value hps_0 F2S_Width 0

add_instance lw altera_avalon_mm_bridge
set_instance_parameter_value lw DATA_WIDTH 32
set_instance_parameter_value lw ADDRESS_WIDTH 8
set_instance_parameter_value lw ADDRESS_UNITS SYMBOLS
set_instance_parameter_value lw MAX_BURST_SIZE 1
set_instance_parameter_value lw MAX_PENDING_RESPONSES 1
set_instance_parameter_value lw PIPELINE_COMMAND 0
set_instance_parameter_value lw PIPELINE_RESPONSE 0

foreach c {hps_0.h2f_lw_axi_clock hps_0.f2h_sdram0_clock lw.clk} { add_connection clk_0.clk $c }
add_connection clk_0.clk_reset lw.reset
add_connection hps_0.h2f_reset lw.reset
add_connection hps_0.h2f_lw_axi_master lw.s0
set_connection_parameter_value hps_0.h2f_lw_axi_master/lw.s0 baseAddress 0x0000

set_interface_property clk EXPORT_OF clk_0.clk_in
set_interface_property reset EXPORT_OF clk_0.clk_in_reset
set_interface_property memory EXPORT_OF hps_0.memory
set_interface_property peripheral EXPORT_OF hps_0.hps_io
set_interface_property lw EXPORT_OF lw.m0
# Present only so the FPGA-to-memory port matches the boot loader; the top level leaves it idle.
set_interface_property sdram0 EXPORT_OF hps_0.f2h_sdram0_data

save_system hps_system.qsys
