# Collect the OpenCL reference numbers

Type: task
Status: open

## Question

What accuracy, latency and FPGA resources do the four OpenCL designs (FC and CNN, fp32 and int8) achieve?

Only FC fp32 is recorded today: 97.05%, 0.359 ms kernel time. The user supplies or reruns the rest, because `aoc` is not on this PC. For each design, record accuracy over 10,000 images, kernel time, end-to-end time, logic, DSPs, RAM blocks and clock.

Also settle which int8 CNN is the reference: the committed `cnn_int.cl` or the uncommitted `cnn_int8.cl`.
