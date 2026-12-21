"""Float accuracy of the course's MNIST models, and a check that hls4ml converts them.

Usage: python src/hls4ml/baseline.py [output_dir]
The accuracies are the reference for the hls4ml builds. The Softmax layer is removed
before conversion: it does not change which score is highest.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import hls4ml
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
PART = "5CSEBA6U23I7"  # DE10-Nano


def load_without_softmax(name):
    model = tf.keras.models.load_model(ROOT / "saved_model" / name / "model.h5", compile=False)
    last = model.layers[-1]
    assert last.get_config().get("activation") == "softmax", f"{name}: last layer is not Softmax"
    return model, tf.keras.Model(model.inputs, model.layers[-2].output, name=name)


def load_test_set():
    _, (x, y) = tf.keras.datasets.mnist.load_data()
    return (x.astype("float32") / 255.0)[..., np.newaxis], y  # same scaling as src/py/train.py


def convert(model, output_dir):
    config = hls4ml.utils.config_from_keras_model(
        model, granularity="name", backend="oneAPI", default_precision="fixed<16,6>")
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, backend="oneAPI", io_type="io_stream",
        output_dir=str(output_dir), part=PART, clock_period=20)
    hls_model.write()
    return hls_model


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="hls4ml_"))
    x, y = load_test_set()
    for name in ("mnist_fc", "mnist_cnn"):
        original, model = load_without_softmax(name)
        reference = original.predict(x, batch_size=1000, verbose=0).argmax(1)
        predicted = model.predict(x, batch_size=1000, verbose=0).argmax(1)
        assert (reference == predicted).all(), f"{name}: removing Softmax changed predictions"
        correct = int((predicted == y).sum())
        layers = [layer.class_name for layer in convert(model, out / name).get_layers()]
        assert "Softmax" not in layers
        print(f"{name}: {correct}/{len(y)} = {100 * correct / len(y):.2f}%  hls4ml layers: {layers}")
    print("Generated projects:", out)
