"""Regenerate the small, fully embedded example model and its input."""
from pathlib import Path

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper

root = Path(__file__).parent
nodes = [
    helper.make_node("Gemm", ["features", "W", "b"], ["logits"]),
    helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
    helper.make_node("ArgMax", ["probabilities"], ["classes"], axis=1, keepdims=0),
]
weights = [
    numpy_helper.from_array(np.array([[1, 0], [0, 1], [1, -1]], np.float32), "W"),
    helper.make_tensor("b", TensorProto.FLOAT, [2], [0.25, -0.25]),
]
graph = helper.make_graph(
    nodes, "classifier",
    [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 3])],
    [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, ["batch", 2]),
     helper.make_tensor_value_info("classes", TensorProto.INT64, ["batch"])],
    weights,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
checker.check_model(model)
(root / "classifier.onnx").write_bytes(model.SerializeToString())
x = numpy_helper.from_array(np.array([[1, 0, 1], [0, 2, -1]], np.float32), "features")
(root / "features.pb").write_bytes(x.SerializeToString())
