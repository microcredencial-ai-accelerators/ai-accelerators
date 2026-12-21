# CNN, converted directly: which settings fit?

Type: prototype
Status: open
Blocked by: 06

## Question

Which fixed-point widths and reuse factors let the directly converted CNN fit `5CSEBA6U23I7`, reach 50 MHz or more, and stay within 0.5 points of the float accuracy?

Follow the method from ticket 06. Watch the 2704-to-16 Dense layer: it holds 43,264 of the network's weights.

## Comments

- From [the go/no-go build](02-go-no-go-cyclone-v.md): `Flatten` creates a 43,264-bit value (2,704 x 16 bits), about a quarter of the chip's 167,640 registers for each registered copy. Check this first: it may decide whether the CNN fits. Patch the generated test program as `assets/go-no-go/gen.py` does.
- From [the Python environment ticket](04-python-env-and-baseline.md): accept 97.87% or more.
