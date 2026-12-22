"""CNN converted directly from saved_model/mnist_cnn/model.h5, for the DE10-Nano.

Usage: python src/hls4ml/cnn_direct.py <output_dir> [--check] [--weight-bits N] [--activation-bits N]
Writes the oneAPI project. --check also emulates it on the 10,000 test images.
Then export the IP: mkdir <output_dir>/build && cd <output_dir>/build && cmake .. && make fpga_ip_export

Input and output format: same as fc_direct.py.
"""
import argparse

import fixes
import hls4ml
import numpy as np
from baseline import PART, load_test_set, load_without_softmax

CLOCK_NS = 20


def build(output_dir, weight_bits=8, activation_bits=8):
    _, model = load_without_softmax("mnist_cnn")
    config = hls4ml.utils.config_from_keras_model(
        model, granularity="name", backend="oneAPI", default_precision="fixed<16,6>")
    layers = config["LayerName"]
    activation = f"ufixed<{activation_bits},{{}},RND,SAT>"
    for name in layers:
        if name.endswith("input"):
            layers[name]["Precision"] = {"result": "ufixed<8,0>"}
        elif name.startswith("dense_1"):  # the output scores
            layers[name]["Precision"]["result"] = "fixed<16,7>"
    # Integer bits cover each layer's weights (largest magnitude: 1.04, 0.74, 1.07).
    # Reuse factors required by fixes.py: 1 for Conv2D, the number of inputs for Dense.
    for name, integer_bits, reuse in (("conv2d", 2, 1), ("dense", 1, 2704), ("dense_1", 2, 16)):
        precision = f"fixed<{weight_bits},{integer_bits},RND,SAT>"
        layers[name]["Precision"].update(weight=precision, bias=precision)
        layers[name]["ReuseFactor"] = reuse
    # Integer bits cover the largest activations on the training set (1.64 and 20.1).
    layers["re_lu"]["Precision"]["result"] = activation.format(1)
    layers["max_pooling2d"]["Precision"] = {"result": activation.format(1), "accum": activation.format(1)}
    layers["flatten"]["Precision"] = {"result": activation.format(1)}
    layers["re_lu_1"]["Precision"]["result"] = activation.format(5)
    return model, hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, backend="oneAPI", io_type="io_stream", output_dir=output_dir,
        part=PART, clock_period=CLOCK_NS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument("--activation-bits", type=int, default=8)
    args = parser.parse_args()
    model, hls_model = build(args.output_dir, args.weight_bits, args.activation_bits)
    if not args.check:
        fixes.write(hls_model)
    else:
        images, labels = load_test_set()
        fixes.compile(hls_model)
        scores = hls_model.predict(np.ascontiguousarray(images * (255 / 256))).reshape(-1, 10)
        same = (scores.argmax(1) == model.predict(images, batch_size=1000, verbose=0).argmax(1)).sum()
        print(f"accuracy {100 * (scores.argmax(1) == labels).mean():.2f}%, same digit as float on {same} of {len(labels)}")
        np.save(f"{args.output_dir}/scores.npy", scores)
