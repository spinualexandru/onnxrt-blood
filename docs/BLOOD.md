# Use onnxrt in a Blood application

If you have cloned this repository, run the [complete classifier example](../examples/client.blood) from its root.

```sh
blood pkg fetch
blood run onnxrt.example.main
```

It reads the [example model](../examples/classifier.onnx) and prints `Predicted classes [0, 1]`.

## Add the package

From your application's directory, add the Git dependency with Blood 0.0.22.

```sh
blood pkg add https://github.com/spinualexandru/onnxrt-blood.git --branch main --name onnxrt
```

The package is named `onnxrt`. Keep your application's `package.lock` to use the same revision on subsequent builds. The in-memory serial API works without any capability grants. If your application uses `InferenceSession.open`, add `.Fs` to the `caps` list on the `onnxrt` dependency.

For a local workspace, place the port in an `onnxrt/` directory alongside your own `app/` package. Add `Dep { name: "onnxrt" }` to your application's dependencies and include both directories in `workspace.blood`.

```blood
Workspace { members: ["onnxrt", "app"] }
```

## Load once and predict many times

Load the `.onnx` or `.ort` bytes with `onnxrt.InferenceSession.from_bytes(model)?`. Keep the resulting session and pass it to the prediction function for each new batch. This example takes the same two rows of three features as the CLI example.

```blood
namespace demo

pub fn predict(session: onnxrt.InferenceSession) -> Vec<i64> fails { onnxrt.Error } {
    let feeds: Map<str, onnxrt.Tensor> = Map.new()
    let x = onnxrt.Tensor.from_f32([2, 3], [1.0, 0.0, 1.0, 0.0, 2.0, -1.0])?
    feeds.insert("features", move x)
    let results = session.run_selected(move feeds, ["classes"])?
    let .Some(classes) = results.get_view("classes") else {
        fail onnxrt.Error { message: "expected the classes output" }
    }
    classes.integers().to_vec()
}
```

Use `session.inputs()` and `session.outputs()` to find your model's names and shapes. Each `ValueInfo` includes the element type, whether the rank is known, dimensions, dimension symbols and whether an input has a default. A dimension of `-1` is dynamic. The same symbol binds to the same size within one run. `session.metadata()` gives you the producer, version, domain, descriptions and custom `properties` map.

## Load models and weights

| Input | Session constructor |
| --- | --- |
| Model bytes | `onnxrt.InferenceSession.from_bytes(model)?` |
| File path | `onnxrt.InferenceSession.open(path)?` |
| Model bytes and external weights | `onnxrt.InferenceSession.from_bytes_with_data(model, blobs)?` |
| Model, weight buffers and options | `onnxrt.InferenceSession.load(model, blobs, options)?` |

The byte-based constructors need no filesystem access. For external weights, use a `Map<str, Vec<u8>>` keyed by the model's exact `external_data.location` strings. The file-based constructor needs `std.sys.Fs` and can also return `std.sys.IoError`.

## Pass inputs and read outputs

- `run(move feeds)` consumes the named tensors and returns an owned map of all outputs. `run_selected(move feeds, names)` computes just the dependencies of the selected outputs. Both require all non-default inputs. A failed call leaves the session reusable.
- Use `Tensor.from_f32`, `Tensor.from_floats(dtype, shape, values)` or `Tensor.from_ints(dtype, shape, values)` to create dense tensors. The last two take owned vectors. `Tensor.decode(bytes)` and `tensor.encode(name)` handle standalone TensorProto messages.
- `Tensor.from_strings(shape, values)` accepts UTF-8 strings. For `Tensor.from_complex(dtype, shape, real, imaginary)`, use `.Complex64` or `.Complex128` and two equal-length vectors of `f64`.
- Check `shape()`, `dtype()` and `len()`. The `floats()` and `integers()` methods return borrowed slices of `f64` and `i64` respectively. The inactive slice is empty. Recover unsigned 64-bit values with `cast_unsigned()`. Use `to_f32()` to copy floating results into a new vector.
- Use `strings()` for text. For complex numbers use `floats()` for real parts and `imaginary()` for imaginary parts. For fixed-width data, `Tensor.from_raw_data(dtype, shape, bytes)` and `raw_data()` use little-endian ONNX storage.
- Use `Tensor.sequence(dtype, values)` for a list of like-typed tensors. `Tensor.from_map(keys, sequence)` pairs each element of a unique integer or string key vector with one sequence item. `Tensor.optional(value)` wraps a tensor or sequence. `Tensor.empty_optional(dtype, sequence)` takes a boolean indicating whether the absent value would be a sequence.
- Check `kind()` before calling `elements()`. A map stores its keys first and the value sequence second. An optional contains zero or one element. You can omit optional feeds.
- To decode the correct protobuf for a given input, call `info.decode(bytes)` on its `ValueInfo`. Use `value.encode(name)` to write the corresponding dense or container message. For an output marked `sparse`, use `value.encode_sparse(name)?`. Sparse tensors occupy dense memory during evaluation.
- `run_seeded(move feeds, names, seed)` uses the low 32 bits of the seed for unseeded random operations. Using the same seed reproduces a run. Node seeds override it. Pass `[]` for all outputs.

## CPU parallelism and profiling

The ordinary `run`, `run_selected` and `run_seeded` methods are serial and require no host services. To use multiple CPU cores, set the thread limit when you load the model and provide a task pool at your application's entry point.

For a Git dependency, add `caps: [.Scheduler]` to its `Dep` in `package.blood` for `run_with_provider`. Use `caps: [.Scheduler, .Clock]` for profiling. Run `blood pkg lock` after editing the manifest. The following code belongs inside the application's entry point or a function that already has the required capabilities.

```blood
let options = onnxrt.SessionOptions { threads: 4 }
let session = onnxrt.InferenceSession.load(model, Map.new(), options)?
let results = provide { onnxrt.Cpu, std.tasks.PoolTasks } {
    session.run_with_provider(move feeds, ["classes"], 0)?
}
```

Large matrix products split by row and convolutions by output plane. Small kernels run serially. The default limit is one. Use `optimize: false` to disable folding and pruning, or `nchwc_block: 16` for a model exported with that block size.

To collect timings, call `session.run_profiled(move feeds, names, seed)?` with the same providers and a `std.sys.Clock`, for example from `std.sys.Host`. It returns `(outputs, events)`. Serialize the events with `std.json.encode(events)` to write a Chrome trace. Each event covers a graph step, including any nested operators. A profile holds one event per executed step in memory.

## Custom operators and devices

Implement the [ExecutionProvider service](../src/provider.blood) to handle selected nodes. Register additional operators in `SessionOptions { extensions: ["example.Double"] }`. Use the full domain and operator name and include the domain's opset import in the model. Bind your layer in place of `onnxrt.Cpu` when calling `run_with_provider`.

In `compute`, check `n.operator()`, `n.opset()`, `n.input_count()` and `n.has_input(index)`. The borrowed input vector can include padding. Use the node's attribute accessors for configuration. Return `.Some(values)` with one result per output position. Return `.None` to let the built-in CPU kernel handle the operation. An unhandled custom operator raises an error. The [Vulkan provider](../vulkan/src/main.blood) is a working example.

## Training

Load a model containing ONNX training information with `onnxrt.TrainingSession.load(model, blobs, algorithm, resume)?`. Algorithm indices start at zero. Pass `false` for a fresh run or `true` to keep the state from a saved model. The session's `inputs()` and `outputs()` include the training graph.

Each `trainer.step(move feeds)?` evaluates one batch, checks every weight and optimizer update, then applies them together. Predictions and loss reflect the forward pass before that update. Save `trainer.checkpoint()?` as an ONNX file. The checkpoint preserves the training graphs and updated initializers. Supply any unchanged external weight files again on reload. Random generator positions are local to the session and restart on reload.

[Back to the quickstart](../README.md) · [Model compatibility](OPERATORS.md)
