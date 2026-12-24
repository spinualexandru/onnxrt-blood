"""Generate a rolling sum over the last three rows of a three-column stream."""
from pathlib import Path

import numpy as np
from onnx import TensorProto as T, checker, helper as h, numpy_helper as nh


def info(name, shape):
    return h.make_tensor_value_info(name, T.FLOAT, shape)


# The convolution wants [batch, channels, time]. Keep the public inputs
# and predictions as ordinary row-major matrices, one row per time step.
nodes = [
    h.make_node("Transpose", ["features"], ["channels"]),
    h.make_node("Unsqueeze", ["channels", "axis"], ["x"]),
    h.make_node("CausalConvWithState", ["x", "weights", "", "history"], ["y", "next_history"]),
    h.make_node("Squeeze", ["y", "axis"], ["sums"]),
    h.make_node("Transpose", ["sums"], ["rolling_sum"]),
]
history = np.zeros((1, 3, 2), dtype=np.float32)
weights = np.ones((3, 1, 3), dtype=np.float32)
graph = h.make_graph(
    nodes, "rolling_sum",
    [info("features", ["length", 3]), info("history", history.shape)],
    [info("rolling_sum", ["length", 3]), info("next_history", history.shape)],
    [nh.from_array(history, "history"), nh.from_array(weights, "weights"),
     h.make_tensor("axis", T.INT64, [1], [0])],
)
model = h.make_model(graph, opset_imports=[h.make_opsetid("", 27)], ir_version=13)
checker.check_model(model)
Path(__file__).with_name("stream.onnx").write_bytes(model.SerializeToString())
