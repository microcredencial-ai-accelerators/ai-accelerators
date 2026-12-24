"""Write hps_params.tcl from the HPS (ARM) settings of a Platform Designer system.

Usage: python make_hps_params.py <system.qsys> [hps_params.tcl]

hps_params.tcl was made from the DE10-Nano OpenCL board system,
opencl/de10_nano/de10_nano_sharedonly/iface/acl_iface_system.qsys (Quartus 16.1),
so the FPGA design matches the boot loader on the OpenCL SD card.
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def esc(s):
    return s.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def main(src, dst):
    hps = next(m for m in ET.parse(src).getroot().iter("module") if m.get("kind") == "altera_hps")
    out = [
        "# HPS (ARM) settings copied from the DE10-Nano OpenCL board system (Quartus 16.1):",
        "#   opencl/de10_nano/de10_nano_sharedonly/iface/acl_iface_system.qsys",
        "# They match the boot loader on the OpenCL SD card. Made by make_hps_params.py; do not edit by hand.",
        "# List settings, stored there as comma-separated text, are written here as Tcl lists.",
        "set hps_params {",
    ]
    for p in hps.findall("parameter"):
        name, value = p.get("name"), p.get("value")
        if value is not None:
            val = "{%s}" % esc(value)
        elif "{" in (p.text or ""):  # already a Tcl list
            val = "{%s}" % p.text
        else:  # comma-separated list
            val = "{%s}" % " ".join("{%s}" % esc(x) for x in (p.text or "").split(","))
        out.append("  %s %s" % (name, val))
    Path(dst).write_text("\n".join(out + ["}"]) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else Path(__file__).with_name("hps_params.tcl"))
