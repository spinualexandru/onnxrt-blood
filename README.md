# onnxrt-blood

Run `.onnx` and `.ort` models locally from the command line or a [Blood](https://github.com/anomalyco/blood) application. CPU inference runs entirely in Blood. You can also [train a model](#train-a-model), [use the C API or try Vulkan](docs/NATIVE.md). The executable runs without Python or the Microsoft ONNX Runtime library.

## Try it in your browser

**[Watch both demos in 36 seconds](https://spinualexandru.github.io/onnxrt-blood/watch/)** · [Download the MP4](https://spinualexandru.github.io/onnxrt-blood/demo/showcase.mp4)

Both demos run Blood locally using WebAssembly. Photos, camera frames and drawings stay on your device.

**[Open Portrait Press](https://spinualexandru.github.io/onnxrt-blood/portrait/)**

Turn a selfie into a screen print. Start with the Blood character, open a photo or freeze a frame from your camera. A 434 KB model separates the subject from the background. Drag across the image to compare, mix inks and textures, then save a PNG. Choose **Cutout** for a transparent background or **Mask** to see the model’s predictions.

[![Compare the Blood character with a halftone print in Portrait Press](browser/portrait.webp)](https://spinualexandru.github.io/onnxrt-blood/portrait/)

**[Draw a digit](https://spinualexandru.github.io/onnxrt-blood/)** · [Watch the handwriting walkthrough](https://spinualexandru.github.io/onnxrt-blood/demo/onnxrt-blood.mp4)

Write a number from 0 to 9 with a mouse, pen or finger, or choose one of ten examples. Select **Pixels** to see the 28 × 28 image the MNIST model reads.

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

**1. Find the input and output names.** Replace the example path with your `.onnx` or `.ort` file.

```sh
./build/onnxrt inspect examples/classifier.onnx
```

```text
classifier   IR 9   opset 18
input   features  float32 [batch, 3]
output  probabilities  float32 [batch, 2]
output  classes  int64 [batch]
```

Add `--json` to `inspect` to read model metadata, the input and output signatures and the list of planned operations from a script.

**2. Prepare one file per input.** Here, `[batch, 3]` means each row has three numbers and you choose how many rows to send. The included [features.json](examples/features.json) contains two rows, stored as one flat array in row order.

```json
{"shape":[2,3],"data":[1,0,1,0,2,-1]}
```

Use the shape and preprocessing your model expects. The model determines the element type. Use `[]` for a scalar shape, `true` and `false` for booleans, quoted strings for text and `[real, imaginary]` pairs for complex elements. For binary inputs, supply a TensorProto such as [features.pb](examples/features.pb) or the matching ONNX protobuf for a sequence, map, optional or sparse tensor.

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
| Use more CPU cores | Put `--threads 4` immediately after the path to split large matrix products and convolutions across up to four workers. |
| See where time goes | `--profile trace.json` writes a Chrome Trace Event file. Open it in a compatible trace viewer such as Perfetto. |
| Disable extra constant folding and pruning | Put `--no-optimize` after the path. |
| Repeat a random draw | `--seed 42` sets the run seed. The default is zero. An explicit seed in the model takes precedence. |
| Load separate weights | Put `--data weights.bin=/path/to/weights.bin` immediately after the model path, for both `inspect` and `run` |
| Load a model with NCHWc convolution weights | Put `--nchwc-block 8` or `--nchwc-block 16` immediately after the path. Use the block width of the machine that exported the model. |

For external weights, the name before `=` must match the model's `external_data.location`. Supply each file explicitly. The runtime never opens a path taken from the model.

## Continue a stream

The [streaming example](examples/stream.onnx) sums the last three rows of each column. It starts with two rows of zeros. Save the first chunk's history, then pass it to the next call. Here the two chunks contain the same data.

```sh
./build/onnxrt run examples/stream.onnx --fetch next_history --out build/stream \
  features=examples/features.json
./build/onnxrt run examples/stream.onnx --fetch rolling_sum \
  features=examples/features.json history=build/stream/output_0.pb
```

The second chunk produces the rows `[2, 2, 1]` and `[1, 4, -1]`. Omit `history` to start a new stream. For your own model, use `inspect` to find which inputs and outputs carry state.

## Train a model

Use an ONNX file that includes a training algorithm (`TrainingInfoProto`). The included [regression model](examples/regression.onnx) learns to predict `1` and `-2` from the two example rows.

```sh
./build/onnxrt train examples/regression.onnx --steps 12 --save build/fit.onnx \
  --fetch loss examples/features.json examples/targets.json
./build/onnxrt run build/fit.onnx examples/features.json
```

The saved model predicts approximately `[1.00011, -2.00020]`. To continue from the saved weights, step counter and optimizer state, use `--resume`.

```sh
./build/onnxrt train build/fit.onnx --resume --steps 2 --save build/next.onnx \
  --fetch next_step examples/features.json examples/targets.json
```

Each step reuses the supplied batch. Use `--algorithm N` to choose a training graph, starting at zero. Put training options before `--fetch` and the input files. Omit `--save` to discard the updates. For a different batch each step, use the [Blood API](docs/BLOOD.md#training).

## Use it in Blood

Load a model once, then reuse the session for new inputs. The [Blood guide](docs/BLOOD.md) covers installation, named inputs and reading results. To try the [complete example](examples/client.blood) in this repository, run

```sh
blood run onnxrt.example.main
```

## Will my model work?

The runtime recognizes **260 operator names** across standard ONNX, ONNX-ML, preview attention, preview training and two Microsoft domains. It accepts default opsets 6 through 27. Tested networks include MNIST, MobileNetV2 and SqueezeNet, including INT8 versions of MNIST and MobileNetV2. The [compatibility guide](docs/OPERATORS.md) covers supported formats, data types, text and image processing, control flow and training limits.

This independent port implements part of Microsoft's ONNX Runtime. Operator versions, attributes and data types affect compatibility. The CPU uses one worker by default. The optional Vulkan build accelerates 12 float32 operations and calls the CPU for other supported operations. Use trusted models, check the [memory and size limits](docs/OPERATORS.md#resource-limits) and compare sample predictions before relying on a new model.

[Operator compatibility](docs/OPERATORS.md) · [Validation results](docs/VALIDATION.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
