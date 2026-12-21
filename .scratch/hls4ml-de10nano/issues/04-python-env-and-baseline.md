# Pinned Python environment and accuracy baseline

Type: task
Status: open
Blocked by: 01

## Question

Which pinned package set loads both `model.h5` files, converts them with hls4ml 1.3.1, and also runs QKeras?

Start from Python 3.10, TensorFlow 2.11.0, Keras 2.11.0 and NumPy 1.26.4.

Done when there is a lock file, the float accuracy of FC and CNN on all 10,000 test images is recorded, and both models convert without Softmax. These float accuracies are the reference for the 0.5-point limit.
