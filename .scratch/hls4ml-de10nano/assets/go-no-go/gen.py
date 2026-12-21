"""PROTOTYPE, throwaway: tiny Dense(8->4)+ReLU through hls4ml's oneAPI backend for Cyclone V.
Usage: python gen.py <output_dir>"""
import os, sys
import numpy as np
from tensorflow import keras
import hls4ml

out = sys.argv[1]
rng = np.random.default_rng(1)
inp = keras.Input((8,))
x = keras.layers.Dense(4, name="fc")(inp)
model = keras.Model(inp, keras.layers.ReLU(name="relu")(x))
model.layers[1].set_weights([rng.uniform(-1, 1, (8, 4)), rng.uniform(-.5, .5, 4)])

X = rng.uniform(0, 1, (20, 8)).astype("float32")
os.makedirs(out, exist_ok=True)
np.save(f"{out}/X.npy", X); np.save(f"{out}/Y.npy", model.predict(X, verbose=0))

cfg = hls4ml.utils.config_from_keras_model(model, granularity="name", backend="oneAPI",
                                           default_precision="fixed<16,6>")
hls = hls4ml.converters.convert_from_keras_model(
    model, hls_config=cfg, backend="oneAPI", io_type="io_stream", output_dir=f"{out}/prj",
    part="5CSEBA6U23I7", clock_period=20,
    input_data_tb=f"{out}/X.npy", output_data_tb=f"{out}/Y.npy")
hls.write()

# Two workarounds in the generated *test program* only; src/firmware is untouched.
tb = f"{out}/prj/src/myproject_test.cpp"
s = open(tb).read()
# 1. hls4ml bug: copies into the last element of an empty vector -> segfault. Result is never used.
bad = "std::copy(pr.cbegin(), pr.cend(), predictions.back().begin());"
# 2. Cyclone V device model reports no USM host memory; this design uses only pipes, so skip the check.
usm = "if (!device.has(sycl::aspect::usm_host_allocations)) {"
assert s.count(bad) == 1 and s.count(usm) == 1
open(tb, "w").write(s.replace(bad, "").replace(usm, "if (false) {"))
