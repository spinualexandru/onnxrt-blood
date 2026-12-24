"""Cross-check containers, ML predictors, optimization files and learning graphs."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
import onnxruntime as ort

from backend import compare, tensor, value
from oracle import reference

ML = "ai.onnx.ml"
TRAIN = "ai.onnx.preview.training"


def info(name, shape, dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def model(nodes, inputs, outputs, *, domains=(), **kwargs):
    graph = h.make_graph(nodes, "example", inputs, outputs, **kwargs)
    return h.make_model(graph, ir_version=9, opset_imports=[
        h.make_opsetid("", 18), *(h.make_opsetid(k, v) for k, v in domains)])


class Runner:
    def __init__(self, binary, work):
        self.binary = binary
        self.work = work
        self.count = 0

    def run(self, m, inputs, *, path=None, options=()):
        if path is None:
            path = self.work / "case.onnx"
            onnx.save(m, path)
        files = []
        for j, x in enumerate(inputs):
            p = self.work / f"input{j}.pb"
            p.write_bytes(nh.from_array(x).SerializeToString())
            files.append(p)
        out = self.work / "out"
        for p in out.glob("output_*.pb"):
            p.unlink()
        subprocess.run([self.binary, "run", path, *options, "--out", out, *files],
                       check=True, timeout=30)
        specs = m.graph.output
        if "--fetch" in options:
            specs = [v for v in specs if v.name == options[options.index("--fetch") + 1]]
        assert len(list(out.glob("output_*.pb"))) == len(specs)
        return [value(out / f"output_{j}.pb", spec) for j, spec in enumerate(specs)]

    def check(self, m, inputs, *, ort_format=False):
        onnx.checker.check_model(m)
        source = self.work / "original.onnx"
        onnx.save(m, source)
        expected = reference(source, inputs)
        path = source
        if ort_format:
            path = self.work / "model.ort"
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
            opts.optimized_model_filepath = str(path)
            ort.InferenceSession(str(source), opts, providers=["CPUExecutionProvider"])
            assert path.read_bytes()[4:8] == b"ORTM"
        for actual, ref in zip(self.run(m, inputs, path=path), expected, strict=True):
            if spec_is_zipmap(m):
                # MapProto exposes UTF-8 bytes and scalar tensors. The ORT
                # Python API exposes str keys and untyped Python numbers.
                actual = [{k.decode(): v for k, v in row.items()} for row in actual]
                ref = [{k: np.asarray(v, dtype=np.float32) for k, v in row.items()} for row in ref]
            compare(actual, ref)
        self.count += 1


def spec_is_zipmap(m):
    return len(m.graph.node) == 1 and m.graph.node[0].op_type == "ZipMap"


def classical(runner):
    x = np.array([[-1., 1.], [2., -3.], [0., 0.]], np.float32)

    def check(op, *, classify=False, **attrs):
        outputs = [info("y", [3], T.INT64), info("scores", [3, 2])] if classify else [info("y", [3, 1])]
        node = h.make_node(op, ["x"], [v.name for v in outputs], domain=ML, **attrs)
        m = model([node], [info("x", x.shape)], outputs, domains=[(ML, 3)])
        runner.check(m, [x])

    tree = dict(nodes_treeids=[0]*3, nodes_nodeids=[0, 1, 2], nodes_featureids=[0]*3,
                nodes_values=[0., 0., 0.], nodes_modes=["BRANCH_LEQ", "LEAF", "LEAF"],
                nodes_truenodeids=[1, 0, 0], nodes_falsenodeids=[2, 0, 0])
    check("TreeEnsembleRegressor", **tree, n_targets=1, target_treeids=[0, 0], target_ids=[0, 0],
          target_nodeids=[1, 2], target_weights=[0.1, 0.9], base_values=[0.4])
    for weights in ([0.2, 0.9], [-0.5, 1.3]):
        for transform in ("NONE", "LOGISTIC"):
            check("TreeEnsembleClassifier", classify=True, **tree, classlabels_int64s=[2, 5],
                  class_treeids=[0, 0], class_ids=[0, 0], class_nodeids=[1, 2], class_weights=weights,
                  post_transform=transform)
    common = dict(kernel_params=[0.3, 0.2, 2.], support_vectors=[1., 0., 0., 1.],
                  coefficients=[1., -1.], rho=[0.1])
    for kernel in ("LINEAR", "POLY", "SIGMOID", "RBF"):
        check("SVMRegressor", **common, kernel_type=kernel, n_supports=2)
        check("SVMClassifier", classify=True, **common, kernel_type=kernel,
              classlabels_ints=[2, 5], vectors_per_class=[1, 1])
    check("SVMClassifier", classify=True, **common, kernel_type="LINEAR",
          classlabels_ints=[2, 5], vectors_per_class=[1, 1], prob_a=[-1.0], prob_b=[0.])
    check("LinearClassifier", classify=True, classlabels_ints=[2, 5],
          coefficients=[1., 0., -1., 1.], intercepts=[0.2, -0.5], post_transform="SOFTMAX")
    check("LinearRegressor", coefficients=[1., -2.], intercepts=[0.2])
    map_type = h.make_map_type_proto(T.STRING, h.make_tensor_type_proto(T.FLOAT, []))
    z = h.make_value_info("z", h.make_sequence_type_proto(map_type))
    zipmap = h.make_node("ZipMap", ["x"], ["z"], domain=ML, classlabels_strings=["left", "right"])
    runner.check(model([zipmap], [info("x", x.shape)], [z], domains=[(ML, 3)]), [x])


def formats(runner):
    example = onnx.load("examples/classifier.onnx")
    example.producer_name = 'Tool "X"'
    example.producer_version = "2"
    example.model_version = 12
    example.domain = "example"
    example.doc_string = "Classifier"
    example.graph.doc_string = "A graph"
    h.set_model_props(example, {"lang": "Français", "license": "MIT"})
    runner.check(example, [tensor(Path("examples/features.pb"))], ort_format=True)
    for name in ("original.onnx", "model.ort"):
        info_json = subprocess.check_output([runner.binary, "inspect", runner.work / name, "--json"])
        inspected = json.loads(info_json)
        assert inspected["metadata"] == {
            "producer": 'Tool "X"', "producer_version": "2", "version": 12, "domain": "example",
            "description": "Classifier", "graph_description": "A graph",
            "properties": {"lang": "Français", "license": "MIT"},
        }, inspected
        features, = inspected["inputs"]
        assert features["dims"] == [-1, 3] and features["symbols"] == ["batch", ""]
    data = (runner.work / "model.ort").read_bytes()
    for cut in (8, 24, 160, len(data)//2):
        bad = runner.work / "short.ort"
        bad.write_bytes(data[:cut])
        p = subprocess.run([runner.binary, "inspect", bad], capture_output=True)
        assert p.returncode == 1 and b"onnxrt:" in p.stderr, (p.returncode, p.stderr)

    x = np.array([[-2., 1.], [2., 0.]], np.float32)
    sparse = h.make_sparse_tensor(nh.from_array(np.array([2., 4.], "f"), "w"),
                                  nh.from_array(np.array([[0, 1], [1, 0]], "int64")), [2, 2])
    add = h.make_node("Add", ["x", "w"], ["y"])
    m = model([add], [info("x", [2, 2])], [info("y", [2, 2])], sparse_initializer=[sparse])
    runner.check(m, [x])
    runner.check(m, [x], ort_format=True)

    # A pass-through graph lets us exercise the standalone SparseTensorProto
    # feed and output encodings, including conversion from coordinates to offsets.
    port = h.make_sparse_tensor_value_info("x", T.FLOAT, [2, 2])
    identity = model([], [port], [port])
    onnx.checker.check_model(identity)
    path = runner.work / "sparse.onnx"
    onnx.save(identity, path)
    source = runner.work / "sparse.pb"
    source.write_bytes(sparse.SerializeToString())
    out = runner.work / "sparse"
    subprocess.run([runner.binary, "run", path, "--out", out, source], check=True, timeout=30)
    encoded = onnx.SparseTensorProto.FromString((out / "output_0.pb").read_bytes())
    onnx.checker.check_sparse_tensor(encoded)
    assert list(encoded.dims) == [2, 2] and encoded.values.name == "x"
    np.testing.assert_array_equal(nh.to_array(encoded.indices), [1, 2])
    np.testing.assert_array_equal(nh.to_array(encoded.values), [2., 4.])

    body = h.make_node("LeakyRelu", ["X"], ["Y"])
    body.attribute.append(onnx.AttributeProto(name="alpha", ref_attr_name="slope", type=onnx.AttributeProto.FLOAT))
    fn = h.make_function("example", "Activate", ["X"], ["Y"], [body],
                         [h.make_opsetid("", 18)], attributes=["slope"])
    node = h.make_node("Activate", ["x"], ["y"], domain="example", slope=0.25)
    m = model([node], [info("x", [2, 2])], [info("y", [2, 2])], domains=[("example", 1)])
    m.functions.append(fn)
    runner.check(m, [x])

    def branch(op):
        return h.make_graph([h.make_node(op, ["x"], ["z"])], op, [], [info("z", [2, 2])])

    choose = h.make_node("If", ["cond"], ["y"], then_branch=branch("Abs"), else_branch=branch("Neg"))
    m = model([choose], [info("cond", [], T.BOOL), info("x", [2, 2])], [info("y", [2, 2])])
    runner.check(m, [np.array(False), x], ort_format=True)
    runner.check(m, [np.array(True), x], ort_format=True)


def threaded(runner):
    rng = np.random.default_rng(42)

    def verify(op, inputs, shape, **params):
        names = [f"i{j}" for j in range(len(inputs))]
        graph = model([h.make_node(op, names, ["y"], **params)],
                      [info(name, x.shape) for name, x in zip(names, inputs)], [info("y", shape)])
        runner.check(graph, inputs)
        serial = (runner.work / "out" / "output_0.pb").read_bytes()
        runner.run(graph, inputs, options=["--threads", "3"])
        assert (runner.work / "out" / "output_0.pb").read_bytes() == serial

    def data(*shape):
        return rng.uniform(-0.2, 0.2, shape).astype("f")

    verify("Gemm", [data(37, 43), data(31, 37), data(31)], [43, 31],
           transA=1, transB=1, alpha=0.25, beta=0.5)
    verify("MatMul", [data(2, 41, 37), data(37, 29)], [2, 41, 29])
    verify("Conv", [data(2, 6, 13, 17), data(10, 3, 3, 3), data(10)], [2, 10, 13, 17],
           group=2, pads=[1, 1, 1, 1])
    verify("ConvTranspose", [data(2, 6, 13, 17), data(6, 5, 3, 3)], [2, 10, 15, 19], group=2)
    print("Threaded and serial predictions are byte-identical")


def training(runner):
    # Fit a two-feature linear model. Check each partial derivative against
    # the analytic mean squared error gradient, then feed the update back.
    x = np.array([[1., 0.], [0., 1.], [1., 1.]], "f")
    target = np.array([[1.], [-2.], [-1.]], "f")
    w = np.zeros((2, 1), "f")
    v = np.zeros_like(w)
    nodes = [
        h.make_node("MatMul", ["x", "w"], ["pred"]),
        h.make_node("Sub", ["pred", "target"], ["err"]),
        h.make_node("Mul", ["err", "err"], ["sq"]),
        h.make_node("ReduceMean", ["sq"], ["loss"], keepdims=0),
        h.make_node("Gradient", ["w", "x", "target"], ["dw"], domain=TRAIN, xs=["w"],
                    zs=["x", "target"], y="loss"),
        h.make_node("Momentum", ["rate", "step", "w", "dw", "v"], ["next", "velocity"],
                    domain=TRAIN, norm_coefficient=0., mode="standard", alpha=0.25, beta=1.),
    ]
    outputs = [info("loss", []), info("dw", [2, 1]), info("next", [2, 1]), info("velocity", [2, 1])]
    inputs = [info("w", w.shape), info("v", v.shape), info("x", x.shape), info("target", target.shape),
              info("rate", []), info("step", [], T.INT64)]
    m = model(nodes, inputs, outputs, domains=[(TRAIN, 1)])
    onnx.checker.check_model(m)
    for step in range(12):
        feeds = [w, v, x, target, np.array(0.35, "f"), np.array(step, np.int64)]
        loss, dw, updated, velocity = runner.run(m, feeds)
        grad = 2 * x.T @ (x @ w - target) / len(x)
        compare(dw, grad)
        compare(velocity, 0.25 * v + grad)
        compare(updated, w - 0.35 * velocity)
        if step == 0:
            first = loss.item()
            compare(runner.run(m, feeds, options=["--fetch", "dw"])[0], grad)
        w, v = updated, velocity
    assert loss.item() < first * 0.001, loss
    print(f"Linear regression loss {first:.6g} -> {loss.item():.6g}")


def checkpoint(runner):
    def train(source, count, name, *options):
        dest = runner.work / name
        proc = subprocess.run(
            [runner.binary, "train", source, "--steps", str(count), "--save", dest, *options,
             "examples/features.json", "examples/targets.json"], check=True, capture_output=True, timeout=30)
        onnx.checker.check_model(str(dest))
        return json.loads(proc.stdout), dest

    source = "examples/regression.onnx"
    first, halfway = train(source, 6, "halfway.onnx")
    resumed, combined = train(halfway, 6, "resumed.onnx", "--resume")
    fresh, direct = train(source, 12, "trained.onnx")
    reset, _ = train(halfway, 6, "reset.onnx")
    assert reset == first
    assert resumed == fresh and resumed["next_step"]["data"] == [12]
    assert resumed["loss"]["data"][0] < 1e-5
    assert combined.read_bytes() == direct.read_bytes()
    # Read the saved inference graph in both runtimes independently.
    features = tensor(Path("examples/features.pb"))
    prediction, = reference(direct, [features])
    np.testing.assert_allclose(prediction, [[1.], [-2.]], atol=0.001)
    runner.check(onnx.load(direct), [features])
    print("Checkpoint reload, reset and resumption passed")


def streaming(runner):
    """Continue both a finite convolution history and a recurrent state."""
    from onnx.reference import ReferenceEvaluator

    rng = np.random.default_rng(42)
    x = rng.normal(0, 0.3, (2, 4, 9)).astype("f")
    weights = nh.from_array(rng.normal(0, 0.4, (4, 1, 4)).astype("f"), "w")
    history = np.zeros((2, 4, 3), "f")
    state = np.zeros((2, 2, 2, 2), "f")
    nodes = [
        h.make_node("CausalConvWithState", ["x", "w", "", "history"], ["conv", "next_history"],
                    activation="silu"),
        h.make_node("Transpose", ["conv"], ["qkv"], perm=[0, 2, 1]),
        h.make_node("LinearAttention", ["qkv", "qkv", "qkv", "state"], ["y", "next_state"],
                    q_num_heads=2, kv_num_heads=2, update_rule="linear"),
    ]
    m = model(nodes, [info("x", [2, 4, "length"]), info("history", history.shape),
                      info("state", state.shape)],
              [info("y", [2, "length", 4]), info("next_history", history.shape),
               info("next_state", state.shape)], initializer=[weights])
    m.opset_import[0].version = 27
    onnx.checker.check_model(m)
    expected = ReferenceEvaluator(m).run(None, {"x": x, "history": history, "state": state})
    full = runner.run(m, [x, history, state])
    for result, ref in zip(full, expected, strict=True):
        compare(result, ref)
    pieces = []
    for chunk in np.split(x, [1, 6, 8], axis=2):
        y, history, state = runner.run(m, [chunk, history, state])
        pieces.append(y)
    for result, ref in zip((np.concatenate(pieces, axis=1), history, state), full, strict=True):
        np.testing.assert_array_equal(result, ref)
    print("Chunked convolution and linear attention match one-shot inference")


def modifiers(runner):
    """Each modifier captures a different outer tensor."""
    dims = [1, 1, 2, 2]
    score = h.make_graph([h.make_node("Add", ["s", "bias"], ["logits"])],
                         "scores", [info("s", dims)], [info("logits", dims)])
    prob = h.make_graph([h.make_node("Mul", ["p", "weight"], ["probs"])],
                        "probabilities", [info("p", dims)], [info("probs", dims)])
    node = h.make_node("FlexAttention", ["x", "x", "x"], ["y"], domain="ai.onnx.preview",
                       score_mod=score, prob_mod=prob, scale=1.)
    m = model([node], [info("x", dims), info("bias", [2]), info("weight", [2])],
              [info("y", dims)], domains=[("ai.onnx.preview", 1)])
    onnx.checker.check_model(m)
    x = np.eye(2, dtype="f").reshape(dims)
    bias = np.array([0., 1.], "f")
    weight = np.array([0.5, 1.5], "f")
    scores = np.exp(x + bias)
    expected = (scores / scores.sum(axis=-1, keepdims=True)) * weight
    for options in ([], ["--no-optimize"]):
        y, = runner.run(m, [x, bias, weight], options=options)
        compare(y, expected)
    print("FlexAttention subgraph captures passed")


def sampling(runner):
    # Exercise both repeated draws and explicit seeds on large batches.
    n = 16384
    p = np.full((n,), 0.25, "f")
    logits = np.array([[0., np.log(3.)]], "f")
    nodes = [h.make_node("Bernoulli", ["p"], ["b"]),
             h.make_node("RandomUniform", [], ["u"], shape=[n], low=-1., high=2.),
             h.make_node("RandomNormalLike", ["p"], ["g"], mean=1., scale=2., seed=42.),
             h.make_node("Multinomial", ["logits"], ["c"], sample_size=n)]
    m = model(nodes, [info("p", p.shape), info("logits", logits.shape)],
              [info("b", [n]), info("u", [n]), info("g", [n]), info("c", [1, n], T.INT32)])
    onnx.checker.check_model(m)
    first = runner.run(m, [p, logits], options=["--seed", "17"])
    repeat = runner.run(m, [p, logits], options=["--seed", "17"])
    other = runner.run(m, [p, logits], options=["--seed", "18"])
    for a, b in zip(first, repeat, strict=True):
        compare(a, b)
    b, u, g, c = first
    assert not np.array_equal(b, other[0])
    compare(g, other[2])
    assert np.isin(b, [0, 1]).all() and abs(b.mean() - 0.25) < 0.02
    assert u.min() >= -1 and u.max() < 2 and abs(u.mean() - 0.5) < 0.04
    assert abs(g.mean() - 1) < 0.05 and abs(g.std() - 2) < 0.05
    assert np.isin(c, [0, 1]).all() and abs(c.mean() - 0.75) < 0.02


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        runner = Runner(Path(sys.argv[1]).resolve(), Path(temp))
        classical(runner)
        formats(runner)
        threaded(runner)
        training(runner)
        checkpoint(runner)
        streaming(runner)
        modifiers(runner)
        sampling(runner)
        print(f"Passed {runner.count} additional CPU comparisons, training and sampling")
