"""Retrain the course's MNIST models at 8 bits with QKeras, then convert them with hls4ml for the DE10-Nano.

Usage:
  python src/hls4ml/qkeras_retrain.py train {fc,cnn} [--bits 8] [--epochs 4]
      Starts from saved_model/mnist_<net>/model.h5, saves saved_model/mnist_<net>_hls4ml_qat/model.h5.
  python src/hls4ml/qkeras_retrain.py build {fc,cnn} <output_dir> [--check]
      Writes the oneAPI project. --check emulates it on the 10,000 test images and compares with QKeras.

Input and output format of the IP: same as fc_direct.py.
"""
import argparse

import fixes
import hls4ml
import numpy as np
import tensorflow as tf
from baseline import PART, ROOT, load_test_set, load_without_softmax
from qkeras import QActivation, QConv2D, QDense
from qkeras.utils import _add_supported_quantized_objects

CLOCK_NS = 20
L = tf.keras.layers


def weights(bits, integer):
    """Signed fixed point: `integer` bits besides the sign, the rest fractional."""
    return dict(kernel_quantizer=f"quantized_bits({bits},{integer},alpha=1)",
                bias_quantizer=f"quantized_bits({bits},{integer},alpha=1)")


def relu(bits, integer, name):
    return QActivation(f"quantized_relu({bits},{integer})", name=name)


def quantized_model(net, bits):
    # Integer bits as in fc_direct.py / cnn_direct.py, from the float model's weights and activations.
    if net == "fc":
        layers = [L.Flatten(name="flatten"), QDense(64, name="fc1", **weights(bits, 0)), relu(bits, 4, "relu1"),
                  QDense(32, name="fc2", **weights(bits, 1)), relu(bits, 5, "relu2"),
                  QDense(10, name="fc3", **weights(bits, 0))]
    else:
        layers = [QConv2D(16, 3, name="conv", **weights(bits, 1)), relu(bits, 1, "relu1"),
                  L.MaxPooling2D(2, name="pool"), L.Flatten(name="flatten"),
                  QDense(16, name="fc1", **weights(bits, 0)), relu(bits, 5, "relu2"),
                  QDense(10, name="fc2", **weights(bits, 1))]
    return tf.keras.Sequential([L.Input((28, 28, 1))] + layers, name=f"mnist_{net}_qat")


def hardware_inputs(images):
    return images * (255 / 256)  # the IP reads pixel byte p as p/256


def accuracy(model, images, labels):
    return 100 * (model.predict(images, batch_size=1000, verbose=0).argmax(1) == labels).mean()


def path(net):
    return ROOT / "saved_model" / f"mnist_{net}_hls4ml_qat" / "model.h5"


def load(net):
    objects = {}
    _add_supported_quantized_objects(objects)
    return tf.keras.models.load_model(path(net), custom_objects=objects, compile=False)


def train(net, bits, epochs):
    tf.keras.utils.set_random_seed(0)
    _, original = load_without_softmax(f"mnist_{net}")
    model = quantized_model(net, bits)
    source = [layer for layer in original.layers if layer.get_weights()]
    for layer, src in zip([layer for layer in model.layers if layer.get_weights()], source):
        layer.set_weights(src.get_weights())
    (x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
    x_train = hardware_inputs((x_train.astype("float32") / 255.0)[..., np.newaxis])
    x_test, y_test = load_test_set()
    x_test = hardware_inputs(x_test)
    print(f"float model: {accuracy(original, x_test, y_test):.2f}%")
    print(f"{bits}-bit, before retraining: {accuracy(model, x_test, y_test):.2f}%")
    schedule = tf.keras.optimizers.schedules.CosineDecay(1e-4, epochs * len(x_train) // 128)
    model.compile(tf.keras.optimizers.Adam(schedule),
                  tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), ["accuracy"])
    model.fit(x_train, y_train, batch_size=128, epochs=epochs, verbose=2)
    print(f"{bits}-bit, after retraining: {accuracy(model, x_test, y_test):.2f}%")
    path(net).parent.mkdir(exist_ok=True)
    model.save(path(net))
    print("saved", path(net))


def build(net, output_dir):
    model = load(net)
    config = hls4ml.utils.config_from_keras_model(
        model, granularity="name", backend="oneAPI", default_precision="fixed<16,6>")
    layers = config["LayerName"]
    first, last = next(iter(layers)), model.layers[-1].name
    for name in layers:
        if name == first or (net == "fc" and name == "flatten"):  # the input: raw pixel bytes
            layers[name]["Precision"] = {"result": "ufixed<8,0>"}
        elif name.startswith(last):  # the output scores, as in the direct builds
            layers[name]["Precision"]["result"] = "fixed<16,7>"
    for layer in model.layers:  # reuse factors required by fixes.py
        if isinstance(layer, QDense):
            layers[layer.name]["ReuseFactor"] = layer.input_shape[-1]
        elif isinstance(layer, QConv2D):
            layers[layer.name]["ReuseFactor"] = 1
    if net == "cnn":  # max pooling and Flatten carry the first ReLU's values
        precision = layers["relu1"]["Precision"]["result"]
        layers["pool"]["Precision"] = {"result": precision, "accum": precision}
        layers["flatten"]["Precision"] = {"result": precision}
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, backend="oneAPI", io_type="io_stream", output_dir=str(output_dir),
        part=PART, clock_period=CLOCK_NS)
    return model, hls_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "build"))
    parser.add_argument("net", choices=("fc", "cnn"))
    parser.add_argument("output_dir", nargs="?")
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.action == "train":
        train(args.net, args.bits, args.epochs)
    else:
        model, hls_model = build(args.net, args.output_dir)
        if not args.check:
            fixes.write(hls_model)
        else:
            images, labels = load_test_set()
            images = np.ascontiguousarray(hardware_inputs(images))
            fixes.compile(hls_model)
            scores = hls_model.predict(images).reshape(-1, 10)
            reference = model.predict(images, batch_size=1000, verbose=0)
            print(f"accuracy {100 * (scores.argmax(1) == labels).mean():.2f}%, same digit as QKeras on "
                  f"{(scores.argmax(1) == reference.argmax(1)).sum()} of {len(labels)}, "
                  f"largest score difference {abs(scores - reference).max():.4f}")
            np.save(f"{args.output_dir}/scores.npy", scores)
