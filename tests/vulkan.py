"""Exercise device kernels and assert that they actually dispatched."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from onnx import helper as h, numpy_helper as nh, save

from backend import compare, tensor
from extended import info, model
from oracle import reference


def main():
    binary = Path(sys.argv[1]).resolve()
    rng = np.random.default_rng(42)

    def data(*shape):
        return rng.uniform(0.5, 1.5, shape).astype("f")

    def verify(nodes, inputs, shape, dispatches=1):
        m = model(nodes, [info(name, x.shape) for name, x in inputs.items()], [info("y", shape)])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            saved = path / "case.onnx"
            save(m, saved)
            files = []
            for name, array in inputs.items():
                target = path / (name + ".pb")
                target.write_bytes(nh.from_array(array).SerializeToString())
                files.append(target)
            expected, = reference(saved, list(inputs.values()))
            run = subprocess.run([binary, "run", saved, "--out", path, *files],
                                 capture_output=True, timeout=60, text=True)
            assert run.returncode == 0, run.stderr
            assert f"Vulkan dispatches {dispatches}" in run.stderr.splitlines(), run.stderr
            compare(tensor(path / "output_0.pb"), expected)

    verify([h.make_node("Gemm", ["x", "w", "b"], ["y"], transA=1, transB=1, alpha=0.25, beta=0.5)],
           dict(x=data(13, 17), w=data(27, 13), b=data(17, 1)), [17, 27])
    verify([h.make_node("MatMul", ["x", "w"], ["y"])],
           dict(x=data(2, 3, 5, 17), w=data(17, 7)), [2, 3, 5, 7])
    verify([h.make_node("Conv", ["x", "w", "b"], ["v"], group=2, strides=[2, 1],
                        pads=[1, 0, 1, 1], dilations=[2, 1]),
            h.make_node("Relu", ["v"], ["relu"]), h.make_node("GlobalAveragePool", ["relu"], ["y"])],
           dict(x=data(2, 4, 17, 9), w=data(6, 2, 3, 2), b=data(6)), [2, 6, 1, 1], 2)
    for op in ("Add", "Sub", "Mul", "Div"):
        verify([h.make_node(op, ["x", "z"], ["y"])], dict(x=data(13, 19), z=data(13, 19)), [13, 19])
    for op in ("Neg", "Abs", "Tanh", "Sigmoid"):
        verify([h.make_node(op, ["x"], ["y"])], dict(x=data(13, 19) - 1), [13, 19])
    print("All 12 Vulkan kernels matched the CPU reference")


if __name__ == "__main__":
    main()
