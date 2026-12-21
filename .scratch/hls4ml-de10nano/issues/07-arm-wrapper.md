# ARM-to-IP wrapper on the board

Type: prototype
Status: open
Blocked by: 02

## Question

What does the shared wrapper look like: register map, start and done signalling, back-pressure, cycle counter, and how the ARM reaches it?

Test it on the board with the tiny network from ticket 02, using the OpenCL SD image on a second card and the design loaded at boot. Try reusing the ARM settings from the OpenCL board project.

Done when an ARM program sends inputs, reads correct scores, and reports both IP-only and end-to-end latency. The user must be at the board.

## Comments

- From [the go/no-go build](02-go-no-go-cyclone-v.md): IP ports: clock, active-low reset, start/done handshake pairs, and one Avalon streaming port each for input and output. Both networks take one 16-bit pixel per transfer.
- From [the FC settings ticket](06-fc-direct-settings.md): the FC IP takes **one raw 8-bit pixel** per transfer, not 16 bits, and returns all ten 16-bit scores in one 160-bit transfer. Keep the wrapper free of DSPs: only 6 are left. Copy the `set_min_delay` rule from `assets/go-no-go/quartus.sh`.
