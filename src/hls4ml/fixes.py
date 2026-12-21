"""Post-processing that makes hls4ml 1.3.1's oneAPI output build for the DE10-Nano (Cyclone V).

Use write(hls_model) instead of hls_model.write(), and compile(hls_model) instead of hls_model.compile().

Dense layers: hls4ml's own version does not build for the MNIST networks. Its weight arrays are declared
too small when the reuse factor is not a power of two, are copied by value into each task (over 88 GB of
compiler memory), and are split in a way that needs thousands of RAM blocks. SERIAL_DENSE replaces it:
one input value per clock cycle, multiplied by that input's weight for every output at once. Each output
has its own weight table, so that each table needs one read per cycle and no duplicated memory.
The arithmetic is the same. It requires ReuseFactor == number of inputs. A Flatten before a Dense layer
is dropped, because the values are used as they arrive.

Test program: remove a copy into an empty vector, which crashes, and a check for USM host memory, which
the Cyclone V device model does not have and this pipe-only design does not use.
"""
import re
from pathlib import Path

SERIAL_DENSE = """
// Added by src/hls4ml/fixes.py
template <typename CONFIG_T, template <std::size_t> class weights, class product, class acc_T, class value_T, std::size_t... out>
[[gnu::always_inline]] inline void multiply_accumulate(acc_T &acc, const value_T &value, unsigned in,
                                                       std::index_sequence<out...>) {
    ((acc[out] += (typename CONFIG_T::accum_t)product::product(value, weights<out>::values[in])), ...);
}

template <class data_pipe, class res_pipe, typename CONFIG_T, template <std::size_t> class weights, const auto &biases>
void dense_serial_stream() {
    using data_T = typename ExtractPipeType<data_pipe>::value_type;
    using res_T = typename ExtractPipeType<res_pipe>::value_type;
    using product = typename CONFIG_T::template product<typename data_T::value_type,
                                                        typename CONFIG_T::weight_t::value_type>;
    constexpr unsigned beat = std::tuple_size<data_T>{}; // input values per pipe transfer
    static_assert(CONFIG_T::reuse_factor == CONFIG_T::n_in && CONFIG_T::n_in % beat == 0);

    [[intel::fpga_register]] typename CONFIG_T::accum_t acc[CONFIG_T::n_out];
    #pragma unroll
    for (unsigned i = 0; i < CONFIG_T::n_out; i++)
        acc[i] = (typename CONFIG_T::accum_t)biases[i];

    [[intel::fpga_register]] data_T data;
    [[intel::initiation_interval(1), intel::speculated_iterations(0)]]
    for (unsigned in = 0; in < CONFIG_T::n_in; in++) {
        if (in % beat == 0) {
            data = data_pipe::read();
        } else {
            #pragma unroll
            for (unsigned j = 0; j + 1 < beat; j++)
                data[j] = data[j + 1];
        }
        multiply_accumulate<CONFIG_T, weights, product>(acc, data[0], in, std::make_index_sequence<CONFIG_T::n_out>{});
    }

    [[intel::fpga_register]] res_T res;
    #pragma unroll
    for (unsigned i = 0; i < CONFIG_T::n_out; i++)
        res[i] = cast<typename data_T::value_type, typename res_T::value_type, CONFIG_T>(acc[i]);
    res_pipe::write(res);
}

} // namespace nnet
"""


def _replace(text, old, new):
    assert text.count(old) == 1, f"expected exactly one {old!r}, found {text.count(old)}"
    return text.replace(old, new)


def _weight_tables_header(layer):
    weight = layer.weights["weight"]
    n_in, n_out = layer.get_attr("n_in"), layer.get_attr("n_out")
    # hls4ml stores [output][input], possibly padded along the input axis
    tables = weight.data.reshape(n_out, -1)[:, :n_in]
    lines = ["// Written by src/hls4ml/fixes.py: one weight table per output", "#pragma once", "#include <array>",
             f"template <std::size_t output> struct {weight.name}_tables;"]
    for i, table in enumerate(tables):
        values = ", ".join(f"{v:.9g}" for v in table)
        lines.append(f"template <> struct {weight.name}_tables<{i}> {{\n    static constexpr "
                     f"std::array<{weight.type.name}::value_type, {n_in}> values = {{{{{values}}}}};\n}};")
    return "\n".join(lines) + "\n"


def write(hls_model):
    hls_model.write()
    src = Path(hls_model.config.get_output_dir()) / "src"
    name = hls_model.config.get_project_name()

    header = src / "firmware" / "nnet_utils" / "nnet_dense_stream.h"
    header.write_text(_replace(header.read_text(), "} // namespace nnet", SERIAL_DENSE.strip()))

    top = src / "firmware" / f"{name}.cpp"
    text = top.read_text()
    for layer in hls_model.get_layers():
        if layer.class_name != "Dense":
            continue
        n_in, rf = layer.get_attr("n_in"), layer.get_attr("reuse_factor")
        assert rf == n_in, f"{layer.name}: set ReuseFactor to {n_in} (it is {rf})"
        weight, bias = layer.weights["weight"].name, layer.weights["bias"].name
        config = f"config{layer.index}"
        text = _replace(text, f", {config}>> {layer.name};", f", {config}, {weight}_tables, {bias}>> {layer.name};")
        text = _replace(text, f"{layer.name}.async({weight}, {bias});", f"{layer.name}.async();")
        (src / "firmware" / "weights" / f"{weight}.h").write_text(_weight_tables_header(layer))
    text = text.replace("nnet::dense_resource_stream<", "nnet::dense_serial_stream<")

    flatten = (r" *task_sequence<nnet::repack_stream<(\w+), (\w+), \d+>> (\w+);\n"
               r"( *task_sequence<nnet::dense_serial_stream<)\2, ")
    while match := re.search(flatten, text):
        source, pipe, task, dense = match.groups()
        text = text.replace(match.group(0), f"{dense}{source}, ")
        text = _replace(text, f"    {task}.async();\n", "")
        text, count = re.subn(rf"class {pipe}ID;\nusing {pipe} = .*\n", "", text)
        assert count == 1
    top.write_text(text)

    test = src / f"{name}_test.cpp"
    text = test.read_text()
    text = _replace(text, "std::copy(pr.cbegin(), pr.cend(), predictions.back().begin());", "")
    text = _replace(text, "if (!device.has(sycl::aspect::usm_host_allocations)) {", "if (false) {")
    test.write_text(text)


def compile(hls_model):
    """Build the emulation library, so that hls_model.predict() works."""
    write(hls_model)
    hls_model._compile()  # hls_model.compile() would write the project again, uncorrected
