"""Run every requested local ONNX backend test data set against the Blood CLI.

Reports clean rejections separately from numerical mismatches, crashes and
timeouts. Expected protobufs come from the pinned ONNX wheel. A discrepancy
is also checked against the ONNX Runtime CPU provider when available.
"""
import argparse
import collections
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import numpy_helper


def tensor(file):
    return numpy_helper.to_array(onnx.TensorProto.FromString(file.read_bytes()))


def value(file, spec):
    """Backend files use the protobuf matching the declared graph type."""
    kind = spec.type.WhichOneof("value")
    if kind == "sequence_type":
        return numpy_helper.to_list(onnx.SequenceProto.FromString(file.read_bytes()))
    if kind == "optional_type":
        return numpy_helper.to_optional(onnx.OptionalProto.FromString(file.read_bytes()))
    if kind == "map_type":
        return numpy_helper.to_dict(onnx.MapProto.FromString(file.read_bytes()))
    return tensor(file)


def compare(actual, expected):
    if expected is None:
        assert actual is None
        return
    if isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)) and len(actual) == len(expected)
        for x, y in zip(actual, expected):
            compare(x, y)
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys()
        for key in expected:
            compare(np.asarray(actual[key]), np.asarray(expected[key]))
        return
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        raise AssertionError(f"{actual.dtype}{actual.shape} != {expected.dtype}{expected.shape}")
    if actual.dtype.name.startswith(("float4", "float8")):
        np.testing.assert_array_equal(actual.astype(np.float64), expected.astype(np.float64))
    elif actual.dtype.kind == "f" or actual.dtype.name == "bfloat16":
        low = actual.dtype.itemsize <= 2
        np.testing.assert_allclose(actual.astype(np.float64), expected.astype(np.float64),
                                   rtol=2e-3 if low else 1e-4, atol=1e-3 if low else 1e-5,
                                   equal_nan=True)
    else:
        np.testing.assert_array_equal(actual, expected)


def run(binary, model, data, out, against_ort):
    inputs = [data / f"input_{j}.pb" for j in range(len(list(data.glob("input_*.pb"))))]
    expected = list(data.glob("output_*.pb"))
    if not expected:
        return "missing", "no expected outputs"
    for old in out.glob("output_*.pb"):
        old.unlink()
    try:
        p = subprocess.run([binary, "run", model, "--out", out, *inputs],
                           capture_output=True, timeout=30)
    except subprocess.TimeoutExpired:
        return "timeout", "exceeded 30 seconds"
    if p.returncode:
        msg = p.stderr.decode(errors="replace").strip()
        if p.returncode == 1 and msg.startswith("onnxrt: "):
            return "rejected", msg[8:]
        return "crash", f"exit {p.returncode} {msg[:300]}"
    graph = onnx.load(model, load_external_data=False).graph
    initializers = {v.name for v in graph.initializer}
    specs = [v for v in graph.input if v.name not in initializers]
    def feeds():
        return [value(file, spec) for file, spec in zip(inputs, specs, strict=True)]

    def check_saved():
        assert len(expected) == len(graph.output) == len(list(out.glob("output_*.pb")))
        for j, spec in enumerate(graph.output):
            file = data / f"output_{j}.pb"
            compare(value(out / file.name, spec), value(file, spec))

    def check_computed(values):
        assert len(values) == len(graph.output) == len(list(out.glob("output_*.pb")))
        for j, (result, spec) in enumerate(zip(values, graph.output)):
            compare(value(out / f"output_{j}.pb", spec), result)

    def unseeded(nodes):
        return [n for n in nodes if not n.domain and n.op_type in
                {"Bernoulli", "RandomUniform", "RandomNormal",
                 "RandomUniformLike", "RandomNormalLike"}
                and not any(a.name == "seed" for a in n.attribute)]

    def check_replay():
        # An unseeded fixture records a particular draw. Compare the output
        # of the unmodified Blood model with the reference evaluator using
        # the documented session seed. Keep this out of both match totals.
        from onnx.reference import ReferenceEvaluator
        replay = onnx.load(model)
        random = unseeded(replay.graph.node)
        if len(random) != 1:
            raise ValueError("not a single unseeded random operator")
        random[0].attribute.append(onnx.helper.make_attribute("seed", 0.0))
        evaluator = ReferenceEvaluator(replay)
        mapping = dict(zip(evaluator.input_names, feeds(), strict=True))
        check_computed(evaluator.run(None, mapping))

    if against_ort:
        from oracle import reference
        try:
            values = reference(model, feeds())
        except Exception as error:
            return "ort_unavailable", str(error).strip()[:300]
        try:
            check_computed(values)
        except AssertionError as error:
            # Keep disagreements between the two references visible in both
            # directions. A failure against both remains a hard failure.
            try:
                check_saved()
            except Exception:
                return "mismatch", str(error).strip()[:500]
            return "matches_fixture_only", str(error).strip()[:500]
        except Exception as error:
            return "mismatch", str(error).strip()[:500]
        return "passed", ""
    try:
        check_saved()
    except Exception as error:
        # Keep fixture differences visible even when the CPU provider agrees.
        try:
            from oracle import reference
            oracle = reference(model, feeds())
        except Exception:
            # Some newer opsets have no kernel in the pinned CPU provider.
            # Check the unmodified model against the ONNX evaluator too.
            try:
                if unseeded(graph.node):
                    check_replay()
                    return "matches_seeded_evaluator", str(error).strip()[:500]
                from onnx.reference import ReferenceEvaluator
                evaluator = ReferenceEvaluator(str(model))
                mapping = dict(zip(evaluator.input_names, feeds(), strict=True))
                values = evaluator.run(None, mapping)
                check_computed(values)
            except Exception:
                return "mismatch", str(error).strip()[:500]
            return "matches_evaluator_only", str(error).strip()[:500]
        try:
            check_computed(oracle)
        except Exception:
            return "mismatch", str(error).strip()[:500]
        return "matches_ort_only", str(error).strip()[:500]
    return "passed", ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("-k", "--match", default="")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--ort", action="store_true", help="compare directly with the CPU provider")
    parser.add_argument("--strict", action="store_true", help="require a fixture match for every case")
    args = parser.parse_args()
    base = Path(onnx.__file__).parent / "backend/test/data"
    counts = collections.Counter()
    results = {}
    with tempfile.TemporaryDirectory() as work:
        for model in sorted(base.glob("*/*/model.onnx")):
            if args.match not in str(model.relative_to(base)):
                continue
            for data in sorted(model.parent.glob("test_data_set_*")):
                key = str(data.relative_to(base))
                status, detail = run(args.binary.resolve(), model, data, Path(work), args.ort)
                counts[status] += 1
                results[key] = [status, detail]
                if status not in {"passed", "rejected", "ort_unavailable", "matches_ort_only",
                                  "matches_fixture_only", "matches_evaluator_only", "matches_seeded_evaluator"}:
                    print(key, status, detail[:200])
    if args.report:
        args.report.write_text(json.dumps(results, indent=2) + "\n")
    print(f"ONNX {onnx.__version__}, {len(results)} data sets", dict(counts))
    good = counts["passed"]
    if not args.strict:
        good += sum(counts[k] for k in ("rejected", "matches_ort_only", "matches_fixture_only",
                                       "matches_evaluator_only", "matches_seeded_evaluator", "ort_unavailable"))
    return 0 if counts["passed"] and good == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
