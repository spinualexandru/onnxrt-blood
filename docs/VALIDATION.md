# CPU validation

Tested on Linux x86-64 with Blood 0.0.22, Clang 21.1.8, Python 3.12, ONNX 1.20.1, NumPy 2.5.5 and Microsoft ONNX Runtime 1.24.4. The Python tools run in separate processes to generate test inputs and compare results. The release executable loads and evaluates each model independently in Blood.

## Reproduce the checks

From the source root, with Blood, Clang, Make and `uv` installed, run

```sh
blood pkg fetch
make test
blood test --guard
make verify
make models
```

- **Native tests** — All 32 tests passed in development, guarded and release modes. The same 32 passed separately with AddressSanitizer and UndefinedBehaviorSanitizer in a clean source extraction. To repeat these optional checks, run `blood test --asan` and `blood test --ubsan` with a matching Clang compiler-rt installation. The suite covers tensor encodings, shapes, session reuse, output pruning, error handling, kernel edge cases and numerical regressions. Type checking passed. Lint emitted one advisory about the size of the copyable `proto.Reader` struct in the pinned dependency.
- **CLI** — [cli.py](../tests/cli.py) checks inspection, JSON and TensorProto equivalence, selected and multiple outputs, rejected feeds and malformed input.
- **Generated models** — [reference.py](../tests/reference.py) compares a classifier with batch sizes 1, 2 and 17, a model with two external initializers sharing a file, grouped residual convolution, an attention block with two outputs and both branches of a graph with captured values. Separate tests exercise each of the 11 Microsoft-domain fused operators listed in [operator coverage](OPERATORS.md). All passed.
- **ONNX backend** — [backend.py](../tests/backend.py) runs each locally packaged `model.onnx` with each of its `test_data_set_*` directories. The two sweeps use saved outputs and the Microsoft CPU provider respectively. [coverage.py](../tests/coverage.py) checks the exceptions against [the pinned baseline](../tests/baseline.json). It writes `build/verified/cases.csv` with both outcomes per case, alongside the detailed `backend.json` and `ort.json` reports.
- **Model Zoo** — The optional `make models` command downloads five models, verifies their [file digests](../tests/model_zoo.py), and evaluates the originals and extra ONNX exports produced by Microsoft's `ORT_ENABLE_EXTENDED` optimizer. It uses a temporary directory for the optimized files.

The test targets use the [pinned packages](../tests/requirements.txt). For a focused run in an environment containing those packages, use `python tests/backend.py build/onnxrt -k test_matmul`. Add `--ort` for direct comparison with Microsoft or `--strict` to require every selected case to pass the chosen comparison.

## Backend results

**1,675 of 1,793 cases executed** and 118 returned a diagnostic. Every completed case agreed with at least one of the saved outputs, Microsoft CPU results or the ONNX reference evaluator. Neither sweep produced a crash or a timeout. The unit of coverage is an input data set, so operators with more fixtures contribute more cases. These counts do not measure the percentage of arbitrary models the library can run.

| Suite | Total | Matched saved outputs | Matched Microsoft only | Matched ONNX evaluator only | Rejected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Operator nodes | 1,653 | 1,538 | 11 | 2 | 102 |
| PyTorch converted | 82 | 82 | 0 | 0 | 0 |
| PyTorch operators | 35 | 35 | 0 | 0 | 0 |
| Simple graphs | 23 | 7 | 0 | 0 | 16 |
| **Total** | **1,793** | **1,662** | **11** | **2** | **118** |

The second sweep used the same cases and inputs. It asked [Microsoft's CPU provider](../tests/oracle.py) to execute the unmodified model whenever Blood returned outputs. **1,435 of the 1,443 direct comparisons matched**. The eight differences are described below. The two sweeps overlap.

| Suite | Matched Microsoft | Outside tolerance | CPU comparison unavailable | Rejected by Blood |
| --- | ---: | ---: | ---: | ---: |
| Operator nodes | 1,345 | 8 | 198 | 102 |
| PyTorch converted | 59 | 0 | 23 | 0 |
| PyTorch operators | 24 | 0 | 11 | 0 |
| Simple graphs | 7 | 0 | 0 | 16 |
| **Total** | **1,435** | **8** | **232** | **118** |

The 232 unavailable comparisons include missing provider kernels, model-loading errors and data types that the Python binding cannot transport. Of those, 230 matched the saved outputs and two matched the ONNX reference evaluator. The harness records a provider exception separately from an output difference. It uses one intra-op and one inter-op thread for the comparison provider and a 30-second timeout for each backend CLI invocation.

### Comparison rules

Output count, data type and shape must agree. Integers and booleans require exact equality. Float4 and float8 use exact decoded numeric equality. Other floats use `abs(actual - expected) <= atol + rtol * abs(expected)`, with matching NaNs allowed. Float16 and bfloat16 use `rtol=0.002` and `atol=0.001`. Float32 and float64 use `rtol=0.0001` and `atol=0.00001`.

### Where the references differ

- **Eight DFT and STFT cases** matched the saved ONNX outputs. They exceeded the direct CPU tolerance at near-zero values. At the failing positions, the largest absolute Blood value was below 1.2e-13 and the largest absolute difference from the CPU provider was about 2.37e-4. The Fourier implementation accumulates in float64. The ordinary comparison tolerances remain in force.
- **Eleven cases** agreed with Microsoft despite differing from saved outputs. They cover four signed QLinearMatMul cases with saturation, two Resize cases with fractional scales and aligned corners, two causal Attention cases with optional masked score outputs, and one each for AveragePool, bicubic GridSample and MaxUnpool with a specified output shape.
- **Two RoiAlign cases** differed from the saved four-decimal outputs. The pinned CPU provider could not execute those opset-22 graphs. On the original models the ONNX reference evaluator agreed with Blood to within 3e-7 absolute error.
- **118 rejections** include string tensors, sequences and optional types, image decoding, text vectorization, random and training-mode operators, an older Scan signature and unsupported domain imports. See [the full case list](../tests/baseline.json) for exact identifiers. New rejections, unexpected reference differences, crashes and timeouts fail verification.

## Whole-model results

The table gives the largest absolute difference across all final output elements, relative to the Microsoft CPU provider running the original model. Each network received a reproducible float32 input drawn from a uniform distribution using NumPy seed 42. A dynamic input dimension defaults to one. The optimized column uses the identical input and reference output.

| Model | Output shape | Original ONNX | Optimized ONNX |
| --- | --- | ---: | ---: |
| MNIST 12 | 1 × 10 | 5.96e-7 | 7.15e-7 |
| MNIST 12, INT8 | 1 × 10 | 0 | 0 |
| MobileNetV2 12 | 1 × 1000 | 4.08e-6 | 4.08e-6 |
| MobileNetV2 12, INT8 | 1 × 1000 | 0 | 0 |
| SqueezeNet 1.1, opset 7 | 1 × 1000 | 3.81e-6 | 3.81e-6 |

These are numerical checks on one input per network. They establish neither dataset accuracy nor throughput. The Model Zoo weights are fetched separately and are excluded from the distribution.
