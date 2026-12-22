"""PROTOTYPE. compare.py <latency work dir> <scores.npy>: are the IP's scores identical to emulation?"""
import re, sys
import numpy as np
want = np.load(sys.argv[2])[:20]
for gap in (1, 0):
    got = [[int(v) for v in m.group(1).split()] for m in re.finditer(r"# OUT \d+ (.*?) \|", open(f"{sys.argv[1]}/lat{gap}.log").read())]
    got = np.array(got) / 512
    print("one at a time:" if gap else "back to back: ", len(got), "images,", (got == want[:len(got)]).all(1).sum(), "identical")
