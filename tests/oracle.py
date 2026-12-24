"""Execution through the reference CPU provider for differential tests only."""
import ml_dtypes
import numpy as np
import onnxruntime as ort


def reference(model, inputs):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 4
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    feeds = dict(zip([x.name for x in session.get_inputs()], inputs, strict=True))
    values = session.run(None, feeds)
    # This binding exposes E4M3FN as the underlying byte array. Reinterpret
    # only when the runtime's own output metadata explicitly declares FP8.
    for j, spec in enumerate(session.get_outputs()):
        if spec.type == "tensor(float8e4m3fn)" and values[j].dtype == np.uint8:
            values[j] = values[j].view(ml_dtypes.float8_e4m3fn)
    return values
