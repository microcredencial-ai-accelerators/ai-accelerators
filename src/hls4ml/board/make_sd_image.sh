#!/bin/bash
# Makes an SD card image for the hls4ml tests from the DE10-Nano OpenCL SD card image.
#
# Usage: make_sd_image.sh <de10_nano_opencl.img> <new image> <boot design> <name>=<opencl.rbf> ...
#   e.g. make_sd_image.sh de10_nano_opencl.img hls4ml_sd.img qat_fc \
#          direct_fc=build/hls4ml/board_direct_fc/opencl.rbf qat_fc=build/hls4ml/board_qat_fc/opencl.rbf
#
# The new image is the OpenCL image with these changes on its FAT (boot) partition:
#   opencl.rbf        the <boot design>; U-Boot loads it into the FPGA at boot
#   hls4ml/<name>.rbf every design given, to switch between them (hls4ml/switch.sh)
#   hls4ml/           the ARM program's source, the MNIST test files and the run scripts
# The Linux partition is not changed. Needs mtools; no root rights, nothing is mounted.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
data=$here/../../../data
src=$1; img=$2; boot=$3; shift 3
[ -e "$img" ] && { echo "$img already exists"; exit 1; }

# FAT partition: first MBR entry, start sector at byte 454
start=$(od -An -tu4 -j454 -N4 "$src" | tr -d ' ')
cp --sparse=always "$src" "$img"
fat="$img@@$((start * 512))"

mmd -i "$fat" ::hls4ml
found=0
for d in "$@"; do
  name=${d%%=*}; rbf=${d#*=}
  mcopy -i "$fat" "$rbf" "::hls4ml/$name.rbf"
  if [ "$name" = "$boot" ]; then mcopy -o -i "$fat" "$rbf" ::opencl.rbf; found=1; fi
done
[ $found = 1 ] || { echo "boot design $boot is not among the designs given"; rm "$img"; exit 1; }
mcopy -i "$fat" "$here/host/mnist_hls4ml.c" "$data/t10k-images.idx3-ubyte" "$data/t10k-labels.idx1-ubyte" ::hls4ml/

tmp=$(mktemp -d)
cat > "$tmp/switch.sh" <<'EOF'
#!/bin/sh
# Usage: sh switch.sh <design>   loads hls4ml/<design>.rbf at the next boot, then reboots.
cd "$(dirname "$0")"
[ -f "$1.rbf" ] || { echo "designs:"; ls *.rbf; exit 1; }
cp "$1.rbf" ../opencl.rbf && echo "$1" > ../hls4ml_design.txt && sync && reboot
EOF
cat > "$tmp/run.sh" <<'EOF'
#!/bin/sh
# Usage: sh run.sh   compiles the program once, runs all 10000 images, keeps the scores.
cd "$(dirname "$0")"
[ -x mnist_hls4ml ] || gcc -O2 -std=gnu99 -o mnist_hls4ml mnist_hls4ml.c || exit 1
d=$(cat ../hls4ml_design.txt 2>/dev/null || echo unknown)
echo "design: $d"
./mnist_hls4ml -v -d "scores_$d.bin" | tee "result_$d.txt"
EOF
echo "$boot" > "$tmp/hls4ml_design.txt"
mcopy -i "$fat" "$tmp/switch.sh" "$tmp/run.sh" ::hls4ml/
mcopy -i "$fat" "$tmp/hls4ml_design.txt" ::
rm -r "$tmp"
mdir -i "$fat" ::hls4ml
echo "boot design: $boot. Write $img to a second SD card (see the tutorial)."
