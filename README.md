# onnxrt-blood

Run ONNX models locally on your CPU from the command line or a [Blood](https://github.com/anomalyco/blood) application. The runtime is written in Blood and needs no Python installation or Microsoft ONNX Runtime library for inference.

## Run your first prediction

The repository includes a tiny classifier and two sample inputs. To build the CLI, install [Blood 0.0.22](https://github.com/anomalyco/blood/releases/tag/v0.0.22) and Clang. These commands were tested on Linux x86-64 with Clang 21.

```sh
git clone https://github.com/spinualexandru/onnxrt-blood.git
cd onnxrt-blood
blood pkg fetch
mkdir -p build
blood build -o build/onnxrt
./build/onnxrt run examples/classifier.onnx --fetch classes features=examples/features.json
```

The classifier predicts class `0` for the first row and class `1` for the second.

```json
{"classes":{"type":"int64","shape":[2],"data":[0,1]}}
```

Remove `--fetch classes` to see the probabilities alongside the predictions.

## Run your own model

**1. Find the input and output names.** Replace the example path with your `.onnx` file.

```sh
./build/onnxrt inspect examples/classifier.onnx
```

```text
classifier   IR 9   opset 18
input   features  float32 [batch, 3]
output  probabilities  float32 [batch, 2]
output  classes  int64 [batch]
```

**2. Prepare one file per input.** Here, `[batch, 3]` means each row has three numbers and you choose how many rows to send. The included [features.json](examples/features.json) contains two rows, stored as one flat array in row order.

```json
{"shape":[2,3],"data":[1,0,1,0,2,-1]}
```

Use the shape and preprocessing your model expects. The model determines the element type. Use `true` and `false` for booleans and `[]` for a scalar shape. You can also supply a binary ONNX TensorProto file such as [features.pb](examples/features.pb).

**3. Run inference.** Supply inputs as `name=file` pairs. The CLI writes JSON to standard output by default.

```sh
./build/onnxrt run examples/classifier.onnx features=examples/features.json
```

| To do this | Use |
| --- | --- |
| Supply multiple inputs | One pair per input, such as `tokens=ids.json mask=mask.json` |
| Read files in model input order | Positional file paths, such as `examples/features.pb` |
| Choose outputs | Repeat `--fetch NAME` for each output |
| Save large outputs or nonfinite values | `--out results` writes `output_0.pb`, `output_1.pb` and so on, replacing files with those names |
| Load separate weights | Put `--data weights.bin=/path/to/weights.bin` immediately after the model path, for both `inspect` and `run` |

For external weights, the name before `=` must match the model's `external_data.location`. Supply each file explicitly. The runtime never opens a path taken from the model.

## Use it in Blood

Load a model once, then reuse the session for new inputs. The [Blood guide](docs/BLOOD.md) covers installation, named inputs and reading results. To try the [complete example](examples/client.blood) in this repository, run

```sh
blood run onnxrt.example.main
```

## Will my model work?

This independent CPU runtime supports dense numeric and boolean tensors. It recognizes **173 standard ONNX operators and 17 Microsoft operators**, with support varying by data type, attribute and opset. Tested networks include MNIST, MobileNetV2 and SqueezeNet, including INT8 versions of MNIST and MobileNetV2.

GPU execution, training, string and sequence tensors, and `.ort` files are unsupported. Use trusted models and check the [memory and size limits](docs/OPERATORS.md#resource-limits) before loading large networks.

[Operator compatibility](docs/OPERATORS.md) · [Validation results](docs/VALIDATION.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
