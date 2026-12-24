# Collect the OpenCL reference numbers

Type: task
Status: open (numbers recorded, some points left)

## Question

What accuracy, latency and FPGA resources do the four OpenCL designs (FC and CNN, fp32 and int8) achieve?

Only FC fp32 is recorded today: 97.05%, 0.359 ms kernel time. The user supplies or reruns the rest, because `aoc` is not on this PC. For each design, record accuracy over 10,000 images, kernel time, end-to-end time, logic, DSPs, RAM blocks and clock.

Also settle which int8 CNN is the reference: the committed `cnn_int.cl` or the uncommitted `cnn_int8.cl`.

## Numbers received (2026-12-22)

From the user's own runs. "Latency" is the user's column "Latency (ms) over 10000". Resource percentages are of the whole FPGA (41,910 ALMs, 553 RAM blocks, 112 DSPs) and include the OpenCL board logic.

| Design | Accuracy | Latency (ms) | ALMs | RAM blocks | DSPs |
|---|---|---|---|---|---|
| FC fp32, software (ARM) | 97.05% | 0.485 | | | |
| CNN fp32, software (ARM) | 98.37% | 0.959 | | | |
| FC int, PTQ in software | 90.40% | | | | |
| CNN int, PTQ in software | 98.40% | | | | |
| FC fp32 | 97.05% | 28.598 | 9,060 (21.6%) | 163 (29.5%) | 5 (4.5%) |
| FC fp32, unroll 4 | 97.05% | 0.377 | 15,091 (36.0%) | 196 (35.4%) | 14 (12.5%) |
| FC fp32, unroll 8 | 97.05% | **0.171** | 23,638 (56.4%) | 232 (42.0%) | 26 (23.2%) |
| CNN fp32 | 98.37% | 4.616 | 22,171 (52.9%) | 349 (63.1%) | 8 (7.1%) |
| CNN fp32, unroll 4 | 98.37% | **0.755** | 25,380 (60.6%) | 292 (52.8%) | 17 (15.2%) |
| FC int | 97.06% | 0.478 | 13,048 (31.1%) | 155 (28.0%) | 11 (9.8%) |
| FC int, unroll 8 | 97.06% | **0.172** | 16,050 (38.3%) | 198 (35.8%) | 53 (47.3%) |
| FC int, fixed point | 97.06% | 0.501 | 8,982 (21.4%) | 154 (27.8%) | 17 (15.2%) |
| CNN int | 92.99% | **0.390** | 17,157 (40.9%) | 298 (53.9%) | 29 (25.9%) |

Still open, for the final comparison:
- ~~Is "latency" kernel time or the whole call?~~ **Settled 2026-12-24:** kernel time. Each host (`src/opencl/host/main_*.cpp`) reads `CL_PROFILING_COMMAND_START/END` of the kernel events (conv plus head for the CNN) and averages over all images in the file (10,000). Normalising, `clEnqueueWriteBuffer` and `clEnqueueReadBuffer` are not counted. It compares with the hls4ml wrapper's start-to-scores counter; the comparison is in the tutorial, section 8. The ARM-only times have no source in the repo.
- The clock of each OpenCL design is not given.
- Which int8 CNN gave 92.99%: the committed `cnn_int.cl` or the uncommitted `cnn_int8.cl`?
- Two results look odd and are worth a second look: FC int scores 90.40% in software but 97.06% on the FPGA, and CNN int scores 98.40% in software but 92.99% on the FPGA.
- The 0.359 ms recorded earlier for FC fp32 does not appear in this table; the closest is unroll 4 at 0.377 ms.
