# FC, converted directly: which settings fit?

Type: prototype
Status: open
Blocked by: 02, 04

## Question

Which fixed-point widths and reuse factors let the directly converted FC network fit `5CSEBA6U23I7`, reach 50 MHz or more, and stay within 0.5 points of the float accuracy?

Find the widths in emulation first, then compare a few reuse factors using reports, then confirm the best with a full Quartus compile. Leave room for the ARM wrapper.

## Comments

- From [the go/no-go build](02-go-no-go-cyclone-v.md): `Flatten` creates a 12,544-bit value (784 pixels x 16 bits) inside the design. Check its register cost in the first resource report, before tuning anything else. Patch the generated test program as `assets/go-no-go/gen.py` does.
