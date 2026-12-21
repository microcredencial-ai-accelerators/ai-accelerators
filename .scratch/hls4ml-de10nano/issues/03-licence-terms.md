# What may we share with students?

Type: research
Status: open

## Question

What do the oneAPI 2024.2, FPGA support package, Quartus and Questa licence agreements say about:

1. sharing containers or virtual machines that contain the tools;
2. sharing generated RTL and bitstreams;
3. use in teaching, and cost?

Use the agreement texts themselves. Update the ⚠️ items in the requirements page.

## Comments

### 2026-12-21: oneAPI part, found while installing the toolchain

Source: `license.htm` in Intel's package `intel-oneapi-common-licensing-2025.0` (2025.0.1-15), "Intel End User License Agreement for Developer Tools (Version August 2024)".

- 2.1.A-B: allows internal copies and use "solely for Your personal or business use to develop Your Product". Teaching is not mentioned in the parts read (sections 1 to 3.3 and 10).
- 2.1.D: only files listed in the `redist.txt` files may be distributed, and only as part of "Your Product".
- 3.1: otherwise forbids sharing or distributing the Materials to any third party.

The 2024.2 package, now the chosen version, has an older text (Version April 2023). Its sections 2.1.A-B, 2.1.D and 3.1 (i)-(ii) set the same limits. It adds that "Your Product" must "add significant primary functionality" beyond the redistributable files.

So a container or virtual machine with the oneAPI compiler inside should not be given to students. Still open: whether the generated RTL contains Intel files covered by these terms, plus the Quartus and Questa agreements.
