"""Reproduce the browser fixture from Google's pinned MediaPipe Selfie Segmenter.

Only this exact square TFLite graph is supported. Preserve its weights and
RGB [0, 1] convention, changing layout from NHWC to NCHW throughout.
"""
import hashlib
from pathlib import Path
import urllib.request

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import tflite

SOURCE = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite"
DIGEST = "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b"
DEST = Path(__file__).resolve().parents[1] / "docs/demo/selfie.onnx"


def convert(data):
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected MediaPipe model")
    model = tflite.Model.GetRootAsModel(data, 0)
    graph = model.Subgraphs(0)
    codes = tflite.BuiltinOperator
    simple = {
        codes.HARD_SWISH: "HardSwish", codes.RELU: "Relu", codes.LOGISTIC: "Sigmoid",
        codes.MUL: "Mul", codes.ADD: "Add", codes.AVERAGE_POOL_2D: "GlobalAveragePool",
    }
    names = {graph.Inputs(0): "rgb", graph.Outputs(0): "mask"}
    weights, nodes, initializers = {}, [], []

    def name(index):
        return names.get(index, f"v{index}")

    def constant(key, array):
        initializers.append(numpy_helper.from_array(np.asarray(array, dtype=np.float32), key))
        return key

    # All three decoder resizes are 2x bilinear with half-pixel centers.
    scale = constant("upsample", [1, 1, 2, 2])
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        entry = model.OperatorCodes(op.OpcodeIndex())
        code = entry.BuiltinCode()
        indices = op.InputsAsNumpy()
        out = op.Outputs(0)
        attrs = {}
        if code == codes.DEQUANTIZE:
            value = graph.Tensors(op.Inputs(0))
            raw = model.Buffers(value.Buffer()).DataAsNumpy()
            weights[out] = raw.view("<f2").reshape(value.ShapeAsNumpy())
            continue
        if code in (codes.CONV_2D, codes.DEPTHWISE_CONV_2D, codes.CUSTOM):
            src, kernel, bias = indices
            if entry.CustomCode() == b"Convolution2DTransposeBias":
                # Final upsampling head. Its 2x2 kernels do not overlap.
                kind = "ConvTranspose"
                attrs["strides"] = [2, 2]
                order = (3, 0, 1, 2)
            else:
                kind = "Conv"
                depthwise = code == codes.DEPTHWISE_CONV_2D
                opts = tflite.DepthwiseConv2DOptions() if depthwise else tflite.Conv2DOptions()
                opts.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
                attrs["strides"] = [opts.StrideH(), opts.StrideW()]
                if opts.Padding() == tflite.Padding.SAME:
                    attrs["auto_pad"] = "SAME_UPPER"
                order = (0, 3, 1, 2)
                if depthwise:
                    order = (3, 0, 1, 2)
                    attrs["group"] = int(weights[kernel].shape[3])
            inputs = [name(src), constant(name(kernel), weights[kernel].transpose(order)),
                      constant(name(bias), weights[bias])]
        elif code == codes.RESIZE_BILINEAR:
            kind = "Resize"
            inputs = [name(indices[0]), "", scale]
            attrs = {"mode": "linear", "coordinate_transformation_mode": "half_pixel"}
        else:
            kind = simple[code]
            inputs = [name(j) for j in indices]
        nodes.append(helper.make_node(kind, inputs, [name(out)], **attrs))

    inputs = [helper.make_tensor_value_info("rgb", TensorProto.FLOAT, [1, 3, 256, 256])]
    outputs = [helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, 256, 256])]
    network = helper.make_graph(nodes, "MediaPipe Selfie Segmentation", inputs, outputs, initializers)
    result = helper.make_model(network, producer_name="onnxrt-blood", ir_version=8,
                               opset_imports=[helper.make_opsetid("", 15)])
    result.doc_string = ("Google MediaPipe Selfie Segmentation, Apache-2.0. Converted to ONNX "
                         "with NCHW layout and float32 weights from " + SOURCE)
    onnx.checker.check_model(result, full_check=True)
    return result


if __name__ == "__main__":
    with urllib.request.urlopen(SOURCE, timeout=60) as response:
        onnx.save(convert(response.read()), DEST)
    print(f"Wrote {DEST.name} ({DEST.stat().st_size} bytes)")
