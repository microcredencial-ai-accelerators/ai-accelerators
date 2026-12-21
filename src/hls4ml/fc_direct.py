"""FC network converted directly from saved_model/mnist_fc/model.h5, for the DE10-Nano.

Usage: python src/hls4ml/fc_direct.py <output_dir> [--check]
Writes the oneAPI project. --check also emulates it on the 10,000 test images (about 40 s).
Then export the IP: mkdir <output_dir>/build && cd <output_dir>/build && cmake .. && make fpga_ip_export

Input: each pixel as its raw unsigned byte, which the IP reads as pixel/256.
Output: ten signed 16-bit scores with 9 fractional bits, digit 0 in the lowest bits.
"""
import sys

import fixes
import hls4ml
import numpy as np
from baseline import PART, load_test_set, load_without_softmax

WEIGHT_BITS = 8
ACTIVATION_BITS = 8
CLOCK_NS = 20


def build(output_dir):
    _, model = load_without_softmax("mnist_fc")
    config = hls4ml.utils.config_from_keras_model(
        model, granularity="name", backend="oneAPI", default_precision="fixed<16,6>")
    layers = config["LayerName"]
    for name in layers:
        if name.startswith("flatten"):  # the input and the Flatten layer
            layers[name]["Precision"] = {"result": "ufixed<8,0>"}
        elif name.startswith("dense_8"):  # the output scores
            layers[name]["Precision"]["result"] = "fixed<16,7>"
    # Integer bits cover each layer's weights (largest magnitude: 0.79, 1.07, 0.87).
    # Reuse factor = number of inputs: one input value per clock cycle.
    for name, integer_bits, n_in in (("dense_6", 1, 784), ("dense_7", 2, 64), ("dense_8", 1, 32)):
        precision = f"fixed<{WEIGHT_BITS},{integer_bits},RND,SAT>"
        layers[name]["Precision"].update(weight=precision, bias=precision)
        layers[name]["ReuseFactor"] = n_in
    # Integer bits cover the largest activations on the training set (15.0 and 24.0).
    for name, integer_bits in (("re_lu_4", 4), ("re_lu_5", 5)):
        layers[name]["Precision"]["result"] = f"ufixed<{ACTIVATION_BITS},{integer_bits},RND,SAT>"
    return model, hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, backend="oneAPI", io_type="io_stream", output_dir=output_dir,
        part=PART, clock_period=CLOCK_NS)


if __name__ == "__main__":
    model, hls_model = build(sys.argv[1])
    if "--check" not in sys.argv:
        fixes.write(hls_model)
    else:
        images, labels = load_test_set()
        fixes.compile(hls_model)
        scores = hls_model.predict(np.ascontiguousarray(images * (255 / 256))).reshape(-1, 10)
        same = (scores.argmax(1) == model.predict(images, batch_size=1000, verbose=0).argmax(1)).sum()
        print(f"accuracy {100 * (scores.argmax(1) == labels).mean():.2f}%, same digit as float on {same} of {len(labels)}")
        np.save(f"{sys.argv[1]}/scores.npy", scores)
