"""CLI smoke tests, including nonzero exits and machine-readable output."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    binary = Path(sys.argv[1]).resolve()
    root = Path(__file__).resolve().parents[1] / "examples"
    model = root / "classifier.onnx"

    def run(*args, ok=True):
        result = subprocess.run([binary, *args], capture_output=True, text=True, timeout=15)
        assert result.returncode == (0 if ok else 1), result
        if not ok:
            assert not result.stdout and result.stderr.startswith("onnxrt: "), result
        return result.stdout if ok else result.stderr

    assert "features  float32 [batch, 3]" in run("inspect", model)
    named = f"features={root / 'features.json'}"
    out = json.loads(run("run", model, named))
    assert out == json.loads(run("run", model, root / "features.pb"))
    assert out == json.loads(run("run", model, "--no-optimize", named))
    assert out["classes"] == {"type": "int64", "shape": [2], "data": [0, 1]}
    assert out["probabilities"]["shape"] == [2, 2]
    selected = json.loads(run("run", model, "--fetch", "classes", named))
    assert selected == {"classes": out["classes"]}
    assert "thread count" in run("run", model, "--threads", "0", named, ok=False)
    assert "invalid random seed" in run("run", model, "--seed", "-1", named, ok=False)
    assert "no training algorithm" in run("train", model, named, ok=False)
    assert "missing input" in run("run", model, ok=False)
    assert "duplicate input" in run("run", model, named, named, ok=False)
    assert "unknown input" in run("run", model, "invalid=x", ok=False)
    assert "unknown output" in run("run", model, named, "--fetch", "bogus", ok=False)
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        profile = path / "trace.json"
        report = json.loads(run("inspect", model, "--json"))
        assert report["steps"] == ["Gemm", "Softmax", "ArgMax"]
        assert report["inputs"][0]["kind"] == "tensor"
        assert out == json.loads(run("run", model, "--profile", profile, named))
        trace = json.loads(profile.read_text())
        assert [e["args"]["op_name"] for e in trace] == report["steps"]
        assert all(e["ts"] >= 0 and e["dur"] >= 0 and e["ph"] == "X" for e in trace)
        run("run", model, "--profile", profile, "--fetch", "probabilities", named)
        assert len(json.loads(profile.read_text())) == 2
        run("run", model, "--out", path, named)
        assert {file.name for file in path.glob("*.pb")} == {"output_0.pb", "output_1.pb"}
        stream = root / "stream.onnx"
        saved = path / "state"
        run("run", stream, "--fetch", "next_history", "--out", saved, named)
        result = json.loads(run("run", stream, "--fetch", "rolling_sum", named,
                                f"history={saved / 'output_0.pb'}"))
        assert result["rolling_sum"]["data"] == [2, 2, 1, 1, 4, -1]
        reset = json.loads(run("run", stream, "--fetch", "rolling_sum", named))
        assert reset["rolling_sum"]["data"] == [1, 0, 1, 1, 2, 0]
        for data in ('{"shape":[1,2],"data":[2,3]}', '{"shape":[-1],"data":[]}',
                     '{"shape":[1,3],"data":[1]}', '{"shape":[],"data":[0]}extra', '[]'):
            bad = path / "bad.json"
            bad.write_text(data)
            run("run", model, bad, ok=False)
    print("CLI checks passed")


if __name__ == "__main__":
    main()
