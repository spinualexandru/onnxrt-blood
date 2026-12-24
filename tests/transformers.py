"""Microsoft-domain transformer nodes and packed weight checks."""
from pathlib import Path
import sys
import tempfile

import numpy as np
from onnx import helper as h, TensorProto as T
from extended import Runner, info, model
from backend import compare


def verify(runner):
    rng = np.random.default_rng(16)

    def data(*shape):
        return rng.standard_normal(shape).astype("f") / 3

    def case(op, inputs, shapes, expected=None, **attrs):
        names = [f"x{i}" if v is not None else "" for i, v in enumerate(inputs)]
        specs = [info(key, v.shape, h.np_dtype_to_tensor_dtype(v.dtype))
                 for key, v in zip(names, inputs) if v is not None]
        outputs = [info(f"y{i}", shape, T.INT32 if op == "EmbedLayerNormalization" and i == 1 else T.FLOAT)
                   for i, shape in enumerate(shapes)]
        node = h.make_node(op, names, [y.name for y in outputs], domain="com.microsoft", **attrs)
        m = model([node], specs, outputs, domains=[("com.microsoft", 1)])
        feeds = [x for x in inputs if x is not None]
        if expected is None:
            runner.check(m, feeds)
        else:
            actual, = runner.run(m, feeds)
            compare(actual, expected)
        print(op, "passed")

    x, w, b = data(2, 3, 8), data(8, 24), data(24)
    mask = np.array([[1, 1, 0], [1, 1, 1]], np.int32)
    case("Attention", [x, w, b, mask], [x.shape, [2, 2, 2, 3, 4]], num_heads=2)
    past = data(2, 2, 2, 4, 4)
    case("Attention", [x, w, b, None, past], [x.shape, [2, 2, 2, 7, 4]], num_heads=2, unidirectional=1)
    case("MultiHeadAttention", [x, data(2, 3, 8), data(2, 3, 8), b, mask],
         [x.shape, [2, 2, 3, 4], [2, 2, 3, 4]], num_heads=2)
    case("MultiHeadAttention", [x, data(2, 4, 8), data(2, 4, 8), None, None, data(1, 2, 3, 4)],
         [x.shape], num_heads=2)
    quant = rng.integers(10, 40, size=x.shape, dtype=np.uint8)
    qw = rng.integers(-15, 15, size=w.shape, dtype=np.int8)
    case("QAttention", [quant, qw, b, np.array(0.01, "f"), np.array(0.03, "f"), mask, np.array(20, np.uint8)],
         [x.shape], num_heads=2)
    ids = np.array([[0, 4, 2], [1, 3, 0]], np.int32)
    case("EmbedLayerNormalization", [ids, np.zeros_like(ids), data(5, 8), data(6, 8), data(2, 8),
                                    data(8), data(8), mask], [x.shape, [2], x.shape], epsilon=1e-5)
    for k in (32, 35):
        block, cols = 16, 5
        a = data(3, k)
        groups = (k + block - 1) // block
        packed = rng.integers(0, 256, size=(cols, groups, block // 2), dtype=np.uint8)
        scales = np.full((cols, groups), 0.125, dtype="f")
        zp = rng.integers(0, 256, size=(cols, (groups + 1)//2), dtype=np.uint8)
        case("MatMulNBits", [a, packed, scales, zp, None, data(cols)], [[3, cols]],
             block_size=block, K=k, N=cols, bits=4, accuracy_level=1)
    # The pinned CPU provider has no CPU kernel for these GPU fusions.
    from math import erf
    bias = data(8)
    left, right = np.split(x + bias, 2, axis=-1)
    expected = (left * 0.5 * right * (1 + np.vectorize(erf)(right / np.sqrt(2.0)))).astype("f")
    case("BiasSplitGelu", [x, bias], [left.shape], expected=expected)
    scores = x + bias
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    case("BiasSoftmax", [x, bias], [x.shape], expected=probs, axis=2, is_inner_broadcast=0)
    q = x @ w + b
    v = 0.5 * q * (1 + np.tanh(np.float32(0.79788456) * (q + np.float32(0.044715) * q ** 3)))
    case("GemmFastGelu", [x, w, b], [q.shape], expected=v)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        verify(Runner(Path(sys.argv[1]).resolve(), Path(work)))
