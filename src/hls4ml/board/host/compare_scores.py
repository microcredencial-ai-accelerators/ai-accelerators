"""Compare the scores the board wrote (mnist_hls4ml -d scores.bin) with hls4ml's emulation.

Usage: python compare_scores.py <scores.bin from the board> <scores.npy from the build script's --check>

The board's scores should be identical to emulation, image by image.
"""
import sys
from pathlib import Path

import numpy as np

board = np.fromfile(sys.argv[1], dtype="<i2").reshape(-1, 10) / 512   # 9 fraction bits
emu = np.load(sys.argv[2])[: len(board)]
labels = np.frombuffer(
    (Path(__file__).resolve().parents[4] / "data" / "t10k-labels.idx1-ubyte").read_bytes()[8:], np.uint8
)[: len(board)]

same = (board == emu).all(axis=1)
print(f"images:                 {len(board)}")
print(f"scores identical:       {same.sum()} ({100 * same.mean():.2f} %)")
print(f"same predicted digit:   {(board.argmax(1) == emu.argmax(1)).sum()}")
print(f"accuracy, board:        {100 * (board.argmax(1) == labels).mean():.2f} %")
print(f"accuracy, emulation:    {100 * (emu.argmax(1) == labels).mean():.2f} %")
if not same.all():
    i = int(np.flatnonzero(~same)[0])
    print(f"first difference, image {i}:\n  board     {board[i]}\n  emulation {emu[i]}")
