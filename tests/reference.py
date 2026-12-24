"""Differential checks against Microsoft's ONNX Runtime CPU provider."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
import onnxruntime as ort

from backend import compare, tensor
from oracle import reference


def check(binary, model, inputs, work, options=(), original=None):
    expected = reference(original or model, inputs)
    files = []
    for j, x in enumerate(inputs):
        path = work / f"x{j}.pb"
        path.write_bytes(nh.from_array(x).SerializeToString())
        files.append(path)
    out = work / "out"
    for old in out.glob("output_*.pb"):
        old.unlink()
    subprocess.run([binary, "run", model, *options, "--out", out, *files], check=True, timeout=120)
    assert len(list(out.glob("output_*.pb"))) == len(expected)
    for j, value in enumerate(expected):
        actual = tensor(out / f"output_{j}.pb")
        compare(actual, value)
        diff = np.max(np.abs(actual.astype(float) - value.astype(float)), initial=0)
        print(f"{model.name} output {j} {actual.shape}   max |error| {diff:.3g}")


def generated(binary, work, rng):
    def save(name, nodes, inputs, outputs, weights=(), external=False):
        graph = h.make_graph(nodes, name, inputs, outputs, list(weights))
        model = h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 18)])
        onnx.checker.check_model(model)
        path = work / (name + ".onnx")
        if external:
            onnx.save(model, path, save_as_external_data=True, location="weights.bin", size_threshold=0)
        else:
            onnx.save(model, path)
        return path

    def info(name, shape, dtype=T.FLOAT):
        return h.make_tensor_value_info(name, dtype, shape)

    def array(*dims):
        return rng.standard_normal(dims).astype(np.float32)

    # Two external initializers share a file and have different byte offsets.
    model = save("external", [
        h.make_node("Gemm", ["x", "w", "b"], ["p"], transB=1),
        h.make_node("Tanh", ["p"], ["y"]),
    ], [info("x", ["n", 4])], [info("y", ["n", 6])],
        [nh.from_array(array(6, 4), "w"), nh.from_array(array(6), "b")], external=True)
    check(binary, model, [array(3, 4)], work, ["--data", f"weights.bin={work / 'weights.bin'}"])
    missing = subprocess.run([binary, "inspect", model], capture_output=True)
    assert missing.returncode == 1 and b"missing external data" in missing.stderr

    model = save("residual", [
        h.make_node("Conv", ["x", "kernel"], ["conv"], group=2, auto_pad="SAME_UPPER"),
        h.make_node("Relu", ["conv"], ["relu"]),
        h.make_node("Add", ["x", "relu"], ["sum"]),
        h.make_node("GlobalAveragePool", ["sum"], ["pooled"]),
        h.make_node("Flatten", ["pooled"], ["y"]),
    ], [info("x", ["n", 4, 7, 9])], [info("y", ["n", 4])],
        [nh.from_array(array(4, 2, 3, 3), "kernel")])
    check(binary, model, [array(2, 4, 7, 9)], work)

    model = save("transformer", [
        h.make_node("Transpose", ["k"], ["kt"], perm=[0, 1, 3, 2]),
        h.make_node("MatMul", ["q", "kt"], ["logits"]),
        h.make_node("Mul", ["logits", "scale"], ["scores"]),
        h.make_node("Softmax", ["scores"], ["probs"], axis=-1),
        h.make_node("MatMul", ["probs", "v"], ["context"]),
        h.make_node("Add", ["q", "context"], ["residual"]),
        h.make_node("LayerNormalization", ["residual", "g"], ["y"]),
    ], [info(s, ["batch", 2, "tokens", 4]) for s in ("q", "k", "v")],
        [info("y", ["batch", 2, "tokens", 4]), info("probs", ["batch", 2, "tokens", "tokens"])],
        [nh.from_array(np.array(0.5, np.float32), "scale"), nh.from_array(array(4), "g")])
    check(binary, model, [array(2, 2, 7, 4) for _ in range(3)], work)

    def branch(name, op):
        return h.make_graph([h.make_node(op, ["x"], [name])], name, [], [info(name, [3])])

    model = save("capture", [
        h.make_node("If", ["condition"], ["y"], then_branch=branch("then", "Abs"),
                    else_branch=branch("else", "Neg")),
    ], [info("condition", [], T.BOOL), info("x", [3])], [info("y", [3])])
    for flag in (True, False):
        check(binary, model, [np.array(flag), array(3)], work)


def fusions(binary, work, rng):
    """Run Microsoft-domain nodes directly, including optional input holes."""
    def run(op, inputs, shape, **attrs):
        names = [f"x{j}" if x is not None else "" for j, x in enumerate(inputs)]
        info = [h.make_tensor_value_info(name, h.np_dtype_to_tensor_dtype(x.dtype), x.shape)
                for name, x in zip(names, inputs) if x is not None]
        outputs = ["y"]
        specs = [h.make_tensor_value_info("y", T.FLOAT, shape)]
        if op.startswith("Skip"):
            outputs.extend(["", "", "residual"])
            specs.append(h.make_tensor_value_info("residual", T.FLOAT, shape))
        node = h.make_node(op, names, outputs, domain="com.microsoft", **attrs)
        graph = h.make_graph([node], op, info, specs)
        model = h.make_model(graph, ir_version=9,
                             opset_imports=[h.make_opsetid("", 18), h.make_opsetid("com.microsoft", 1)])
        path = work / f"{op}.onnx"
        onnx.save(model, path)
        check(binary, path, [x for x in inputs if x is not None], work)

    def data(*shape):
        return rng.standard_normal(shape).astype("float32")

    x = data(2, 3, 8)
    bias = data(8)
    for op in ("Gelu", "QuickGelu", "FastGelu", "BiasGelu"):
        run(op, [x, bias] if op in ("FastGelu", "BiasGelu") else [x], x.shape)
    run("SkipLayerNormalization", [x, data(*x.shape), data(8), data(8), bias], x.shape)
    run("SkipSimplifiedLayerNormalization", [x, data(*x.shape), data(8), bias], x.shape)
    run("FusedMatMul", [x, data(1, 5, 8)], [2, 3, 5], transB=1, alpha=0.25)
    run("FusedGemm", [data(4, 3), data(3, 8), bias], [4, 8], activation="Relu")
    run("FusedConv", [data(2, 4, 5, 5), data(3, 4, 2, 2), data(3)],
        [2, 3, 4, 4], activation="Clip", activation_params=[0., 6.])
    w = rng.integers(-32, 32, size=(8, 6), dtype=np.int8)
    scale = np.full((6,), 0.02, np.float32)
    run("DynamicQuantizeMatMul", [x, w, scale, None, data(6)], [2, 3, 6])
    q = rng.integers(0, 100, size=x.shape, dtype=np.uint8)
    run("MatMulIntegerToFloat", [q, w, np.array(0.03, np.float32), scale,
                                np.array(21, np.uint8), None, data(6)], [2, 3, 6])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("models", nargs="*", type=Path, help="additional static float-input models")
    parser.add_argument("--optimized", action="store_true", help="also test ORT extended graph exports")
    parser.add_argument("--nchwc-block", choices=["8", "16"], help="also test machine-specific ORT exports")
    parser.add_argument("--threads", type=int, default=1, help="Blood CPU worker limit for additional models")
    args = parser.parse_args()
    workers = ["--threads", str(args.threads)]
    binary = args.binary.resolve()
    rng = np.random.default_rng(42)
    print(f"ONNX Runtime {ort.__version__}")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        example = Path(__file__).resolve().parents[1] / "examples/classifier.onnx"
        for m in [1, 2, 17]:
            check(binary, example, [rng.normal(size=(m, 3)).astype("f")], work)
        generated(binary, work, rng)
        fusions(binary, work, rng)
        for model in args.models:
            model_rng = np.random.default_rng(42)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            optimized = work / ("optimized-" + model.name)
            if args.optimized:
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
                options.optimized_model_filepath = str(optimized)
            session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
            inputs = [model_rng.random([d if isinstance(d, int) else 1 for d in x.shape], dtype=np.float32) for x in session.get_inputs()]
            check(binary, model, inputs, work, workers)
            if args.optimized:
                check(binary, optimized, inputs, work, workers, original=model)
                for level in ("EXTENDED", "ALL"):
                    if level == "ALL" and not args.nchwc_block:
                        continue
                    target = work / f"{level}-{model.stem}.ort"
                    options.graph_optimization_level = getattr(ort.GraphOptimizationLevel, "ORT_ENABLE_" + level)
                    options.optimized_model_filepath = str(target)
                    ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
                    flags = ["--nchwc-block", args.nchwc_block] if level == "ALL" else []
                    check(binary, target, inputs, work, workers + flags, original=model)


if __name__ == "__main__":
    main()
