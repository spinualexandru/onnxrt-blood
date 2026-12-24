"""Generate the small linear regression example with embedded TrainingInfo."""
from pathlib import Path

import numpy as np
from onnx import TensorProto as T, checker, helper as h, numpy_helper as nh

root = Path(__file__).parent
training = "ai.onnx.preview.training"


def info(name, shape, dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def tensor(name, value, dtype=np.float32):
    return nh.from_array(np.asarray(value, dtype=dtype), name)


weights = np.zeros((3, 1), dtype=np.float32)
prediction = h.make_graph(
    [h.make_node("MatMul", ["features", "W"], ["prediction"])],
    "linear_regression", [info("features", ["batch", 3])], [info("prediction", ["batch", 1])],
    [tensor("W", weights)],
)
initialize = h.make_graph([
    h.make_node("Constant", [], ["initial_w"], value=tensor("w0", weights)),
    h.make_node("Constant", [], ["initial_v"], value=tensor("v0", weights)),
    h.make_node("Constant", [], ["initial_step"], value=tensor("t0", 0, np.int64)),
], "initialize", [], [info("initial_w", [3, 1]), info("initial_v", [3, 1]), info("initial_step", [], T.INT64)])
algorithm = h.make_graph([
    h.make_node("Sub", ["prediction", "targets"], ["difference"]),
    h.make_node("Mul", ["difference", "difference"], ["squared"]),
    h.make_node("ReduceMean", ["squared"], ["loss"], keepdims=0),
    h.make_node("Gradient", ["W", "features", "targets"], ["gradient"], domain=training,
                xs=["W"], zs=["features", "targets"], y="loss"),
    h.make_node("Momentum", ["rate", "step", "W", "gradient", "velocity"], ["next_w", "next_v"],
                domain=training, alpha=0.25, beta=1., norm_coefficient=0., mode="standard"),
    h.make_node("Add", ["step", "one"], ["next_step"]),
], "fit", [info("targets", ["batch", 1])],
    [info("loss", []), info("next_w", [3, 1]), info("next_v", [3, 1]), info("next_step", [], T.INT64)],
    [tensor("rate", 0.2), tensor("step", 0, np.int64), tensor("one", 1, np.int64), tensor("velocity", weights)])
model = h.make_model(prediction, ir_version=9, opset_imports=[h.make_opsetid("", 18), h.make_opsetid(training, 1)])
model.training_info.append(h.make_training_info(
    algorithm, [("W", "next_w"), ("velocity", "next_v"), ("step", "next_step")],
    initialize, [("W", "initial_w"), ("velocity", "initial_v"), ("step", "initial_step")]))
checker.check_model(model)
(root / "regression.onnx").write_bytes(model.SerializeToString())
