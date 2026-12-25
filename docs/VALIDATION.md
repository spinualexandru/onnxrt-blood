# Validation results

The Blood executable ran **all 1,905 data sets** in the pinned ONNX backend suite. It matched 1,890 saved outputs within tolerance. In a separate comparison against Microsoft ONNX Runtime, it matched **1,636 of 1,652** available CPU results. The two comparisons overlap.

Tests ran on Linux x86-64 with Blood 0.0.22, Clang 21.1.8, Python 3.12, ONNX 1.22.0, NumPy 2.5.5 and Microsoft ONNX Runtime 1.32.0. Python generates inputs and compares results in separate processes. The release executable loads and evaluates each model independently in Blood.

## ONNX backend results

One case is one input data set for a packaged model. All original models ran without a rejection, crash or timeout. The last three columns explain the cases that differed from the saved outputs. Each row adds up to the number of cases in that suite.

| Suite | Cases | Matched saved outputs | Matched Microsoft only | Matched ONNX evaluator only | Matched seeded replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Operator nodes | 1,765 | 1,750 | 7 | 4 | 4 |
| PyTorch converted | 82 | 82 | 0 | 0 | 0 |
| PyTorch operators | 35 | 35 | 0 | 0 | 0 |
| Simple graphs | 23 | 23 | 0 | 0 | 0 |
| **Total** | **1,905** | **1,890** | **7** | **4** | **4** |

The second sweep asked [Microsoft's CPU provider](../tests/oracle.py) to run the same models and inputs. It used one intra-op thread and one inter-op thread. The provider or Python binding could not run 253 cases due to loading errors, unavailable kernels or unsupported data types. Of those, 245 matched saved outputs, four matched the ONNX evaluator and four matched seeded replay.

| Suite | Matched Microsoft | Outside tolerance | CPU comparison unavailable |
| --- | ---: | ---: | ---: |
| Operator nodes | 1,532 | 16 | 217 |
| PyTorch converted | 59 | 0 | 23 |
| PyTorch operators | 24 | 0 | 11 |
| Simple graphs | 21 | 0 | 2 |
| **Total** | **1,636** | **16** | **253** |

### How outputs are compared

The [harness](../tests/backend.py) checks output count, data type, shape, sequence order, map keys and optional presence. Integers, strings and booleans require exact equality. Float4 and float8 use exact decoded numeric equality. Other floats use `abs(actual - expected) <= atol + rtol * abs(expected)`, allowing matching NaNs. Float16 and bfloat16 use `rtol=0.002` and `atol=0.001`. Float32 and float64 use `rtol=0.0001` and `atol=0.00001`. Each backend CLI invocation has a 30-second timeout.

### Where the references differ

- Twelve DFT and STFT cases matched the saved outputs and exceeded the Microsoft CPU tolerance near zero. The largest observed absolute difference at these positions was about 2.37e-4. The Blood transforms accumulate in float64.
- Four training-mode Dropout cases matched the saved outputs. Microsoft's CPU provider drew different masks.
- Seven cases agreed with Microsoft despite differing from the saved outputs. They include two Resize cases with fractional scales and aligned corners, two causal Attention cases with optional masked score outputs, and one each for AveragePool, bicubic GridSample and MaxUnpool with a specified output shape.
- Two RoiAlign cases and two explicitly seeded Bernoulli cases agreed with the ONNX reference evaluator on the original models. These differed from the saved outputs and lacked a direct Microsoft CPU comparison.
- Four unseeded Bernoulli cases include a particular random draw as the saved output. Blood ran the original model with its default seed. The harness set seed zero on a copy for the Python reference evaluator. All four outputs matched this replay. They remain separate from both the saved-output and direct CPU match totals.

The [case list](../tests/baseline.json) identifies each exception. These totals describe the fixtures distributed in the ONNX wheel. They cannot predict compatibility with an arbitrary model or every combination of attributes, opsets and data types.

## Whole-model results

The table gives the largest absolute difference across all final output elements, relative to Microsoft's CPU provider running the original model. Each network received one reproducible float32 input drawn from a uniform distribution with NumPy seed 42. A dynamic input dimension defaults to one. All four exports use the same input and reference output.

| Model | Output shape | Original ONNX | Extended ONNX | Extended ORT | Fully optimized ORT |
| --- | --- | ---: | ---: | ---: | ---: |
| MNIST 12 | 1 × 10 | 5.96e-7 | 7.15e-7 | 7.15e-7 | 7.15e-7 |
| MNIST 12, INT8 | 1 × 10 | 0 | 0 | 0 | 0 |
| MobileNetV2 12 | 1 × 1000 | 4.08e-6 | 4.08e-6 | 4.08e-6 | 4.29e-6 |
| MobileNetV2 12, INT8 | 1 × 1000 | 0 | 0 | 0 | 0 |
| SqueezeNet 1.1, opset 7 | 1 × 1000 | 3.81e-6 | 3.81e-6 | 3.81e-6 | 3.81e-6 |

The extended and fully optimized files use Microsoft's `ORT_ENABLE_EXTENDED` and `ORT_ENABLE_ALL` settings respectively. The full exports use the exporting CPU's NCHWc block width where applicable. These results cover all 20 model files with a four-worker limit in Blood. They measure numerical agreement on one input per network. They provide no estimate of dataset accuracy or throughput.

## Reproduce the checks

From the repository root with Blood, Clang, Make and `uv` installed, run

```sh
blood pkg fetch
make test
blood test --guard
make verify
```

- All 57 Blood tests passed in development, guarded and release builds, and with AddressSanitizer and UndefinedBehaviorSanitizer. Repeat with `blood test --asan` and `blood test --ubsan` using a matching compiler-rt installation. Type checking and lint passed. Lint emitted advisories in the pinned Blood dependencies.
- [CLI checks](../tests/cli.py) exercise input validation, selected outputs, profiling and the inspection report. [Reference comparisons](../tests/reference.py) cover varying batch sizes, shared external weights, residual convolution, attention, nested branches and 11 Microsoft fusions.
- [Additional tests](../tests/extended.py) cover ML predictors, maps, local functions, sparse values, ORT files, metadata, sampling and training. Three-way CPU partitioning returned byte-identical results to serial execution on four models. Six training steps followed by a save, reload and six more steps produced the same model bytes as 12 consecutive steps. Microsoft's CPU runtime also loaded the checkpoint and evaluated its inference graph.
- A combined CausalConvWithState and LinearAttention model matched the ONNX reference evaluator. Splitting its input into four unequal chunks produced exactly the same predictions and final states as one continuous run. The FlexAttention check passes separate captured inputs into the score and probability subgraphs with graph optimization enabled and disabled.
- [Transformer tests](../tests/transformers.py) exercise 11 cases. Eight use the Microsoft CPU reference. Three use independent formulas for BiasSoftmax, BiasSplitGelu and GemmFastGelu.
- The backend checks use [pinned packages](../tests/requirements.txt). They write `build/verified/backend.json`, `ort.json` and `cases.csv`. The [coverage check](../tests/coverage.py) fails on unexpected differences, rejections, crashes, timeouts or a fall in the direct match count.

### Optional tests

- `make models` downloads five Model Zoo files, verifies their [digests](../tests/model_zoo.py) and checks each original plus the two extended exports. Use `make models THREADS=4 NCHWC_BLOCK=16` to include fully optimized exports on a machine that produces 16-channel blocks. Substitute 8 when appropriate. The weights remain separate from the distribution.
- `make test-client` installs the current Git commit into a separate Blood application and runs the classifier with no dependency capability grants. This check uses the committed package and needs a local Git checkout.
- `make test-native` tests the [Linux C adapter](NATIVE.md) against the v1.24.4 headers for API version 24, including four concurrent callers sharing a session, an 8,192-row parallel batch, reusable bindings, caller-provided buffers and recovery from invalid inputs.
- `make test-browser` uses headless Chromium to compare all ten handwriting examples and all 65,536 portrait mask values with Microsoft's CPU provider. It also checks touch input, print controls, exports, local files, simulated camera capture, retry and the video page's links and loading behavior. The [browser package](../browser/README.md) includes setup and live deployment checks.
- `make test-vulkan` checks all 12 supported float32 operations against Microsoft CPU results and verifies the dispatch count. Tests used Mesa lavapipe on llvmpipe. No physical GPU was available.

[Back to the quickstart](../README.md) · [Operator compatibility](OPERATORS.md)
