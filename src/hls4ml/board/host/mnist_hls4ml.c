/*
 * Runs the MNIST test images through the hls4ml network in the FPGA and reports
 * accuracy and latency. Runs on the DE10-Nano's ARM, as root.
 *
 * Build on the board:  gcc -O2 -std=gnu99 -o mnist_hls4ml mnist_hls4ml.c
 * Run:                 ./mnist_hls4ml [-n images] [-d scores.bin] [-v] [images.idx3 labels.idx1]
 *
 *   -n N         use the first N test images (default: all 10000)
 *   -d FILE      also write the raw scores: 10 signed 16-bit values per image, little-endian
 *   -v           print the scores of the first 5 images
 *
 * The register map is described in nn_wrapper.sv.
 */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define LW_BRIDGE 0xFF200000u
#define FPGA_HZ   50000000.0

enum { ID = 0x00, CTRL = 0x04, PIXELS = 0x08, SCORE0 = 0x10, IPCYC = 0x24, TOTCYC = 0x28, EXC = 0x30 };
#define REG(off) (*(volatile uint32_t *)((volatile uint8_t *)regs + (off)))

static volatile void *regs;

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static uint8_t *read_file(const char *path, size_t skip, size_t want)
{
    FILE *f = fopen(path, "rb");
    uint8_t *buf = malloc(want);
    if (!f || !buf || fseek(f, (long)skip, SEEK_SET) || fread(buf, 1, want, f) != want) {
        fprintf(stderr, "cannot read %zu bytes from %s\n", want, path);
        exit(1);
    }
    fclose(f);
    return buf;
}

int main(int argc, char **argv)
{
    int n = 10000, verbose = 0, opt;
    const char *dump = NULL, *img_path = "t10k-images.idx3-ubyte", *lbl_path = "t10k-labels.idx1-ubyte";
    while ((opt = getopt(argc, argv, "n:d:v")) != -1) {
        if (opt == 'n') n = atoi(optarg);
        else if (opt == 'd') dump = optarg;
        else if (opt == 'v') verbose = 1;
        else { fprintf(stderr, "usage: %s [-n images] [-d scores.bin] [-v] [images labels]\n", argv[0]); return 1; }
    }
    if (optind + 2 <= argc) { img_path = argv[optind]; lbl_path = argv[optind + 1]; }
    if (n < 1 || n > 10000) { fprintf(stderr, "-n must be 1 to 10000\n"); return 1; }

    uint8_t *images = read_file(img_path, 16, (size_t)n * 784);   /* idx files: 16- and 8-byte headers */
    uint8_t *labels = read_file(lbl_path, 8, (size_t)n);

    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) { perror("open /dev/mem (run as root)"); return 1; }
    regs = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, LW_BRIDGE);
    if (regs == MAP_FAILED) { perror("mmap"); return 1; }

    uint32_t id = REG(ID);
    if (id != 0x484C5334u) {
        fprintf(stderr, "ID register reads 0x%08x, expected 0x484c5334: the hls4ml design is not loaded,\n"
                        "or the lightweight bridge is not enabled.\n", id);
        return 1;
    }
    REG(CTRL) = 2; REG(CTRL) = 0;                                    /* reset the network */
    for (int k = 0; REG(CTRL) & 8; k++)                              /* wait until out of reset */
        if (k > 1000000) { fprintf(stderr, "the network stays in reset\n"); return 1; }

    FILE *df = dump ? fopen(dump, "wb") : NULL;
    if (dump && !df) { perror(dump); return 1; }

    int correct = 0;
    uint64_t ipcyc_sum = 0, totcyc_sum = 0;
    uint32_t ipcyc_min = UINT32_MAX, ipcyc_max = 0;
    double t_write = 0, t_wait = 0, t0_all = now();

    for (int i = 0; i < n; i++) {
        const uint8_t *px = images + (size_t)i * 784;
        double t0 = now();
        for (int w = 0; w < 196; w++) {
            uint32_t v;
            memcpy(&v, px + 4 * w, 4);                               /* first pixel in bits 7:0 */
            REG(PIXELS) = v;
        }
        double t1 = now();
        REG(CTRL) = 1;                                               /* START */
        for (long k = 0; !(REG(CTRL) & 1); k++)                      /* wait for DONE */
            if (k > 10000000) {
                fprintf(stderr, "image %d: no result. STATUS 0x%08x, pixels taken %u, exception 0x%08x\n",
                        i, REG(CTRL), REG(0x2C), REG(EXC));
                return 1;
            }
        int16_t s[10];
        for (int k = 0; k < 5; k++) {
            uint32_t v = REG(SCORE0 + 4 * k);
            s[2 * k] = (int16_t)(v & 0xFFFF);
            s[2 * k + 1] = (int16_t)(v >> 16);
        }
        int best = 0;
        for (int k = 1; k < 10; k++)
            if (s[k] > s[best]) best = k;                            /* Softmax is not needed for the digit */
        double t2 = now();

        uint32_t ipc = REG(IPCYC);
        ipcyc_sum += ipc; totcyc_sum += REG(TOTCYC);
        if (ipc < ipcyc_min) ipcyc_min = ipc;
        if (ipc > ipcyc_max) ipcyc_max = ipc;
        t_write += t1 - t0; t_wait += t2 - t1;
        correct += best == labels[i];
        if (df) fwrite(s, sizeof s, 1, df);
        if (verbose && i < 5) {
            printf("image %d: label %d, predicted %d, scores", i, labels[i], best);
            for (int k = 0; k < 10; k++) printf(" %.3f", s[k] / 512.0);
            printf("\n");
        }
    }
    double t_all = now() - t0_all;
    if (df) fclose(df);

    printf("images:                 %d\n", n);
    printf("accuracy:               %.2f %% (%d correct)\n", 100.0 * correct / n, correct);
    printf("IP-only latency:        %.1f us (%.0f cycles at 50 MHz, min %u, max %u)\n",
           ipcyc_sum / (double)n / FPGA_HZ * 1e6, ipcyc_sum / (double)n, ipcyc_min, ipcyc_max);
    printf("start to scores:        %.1f us (wrapper counter)\n", totcyc_sum / (double)n / FPGA_HZ * 1e6);
    printf("end-to-end latency:     %.3f ms per image (ARM clock)\n", (t_write + t_wait) / n * 1e3);
    printf("  writing 784 pixels:   %.3f ms\n", t_write / n * 1e3);
    printf("  start to digit:       %.3f ms\n", t_wait / n * 1e3);
    printf("whole run:              %.2f s, %.0f images/s\n", t_all, n / t_all);
    printf("exception register:     0x%08x\n", REG(EXC));
    return 0;
}
