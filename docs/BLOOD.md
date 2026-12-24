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

The package is named `onnxrt`. Keep your application's `package.lock` to use the same revision on subsequent builds.

For a local workspace, place the port in an `onnxrt/` directory alongside your own `app/` package. Add `Dep { name: "onnxrt" }` to your application's dependencies and include both directories in `workspace.blood`.

```blood
Workspace { members: ["onnxrt", "app"] }
```

## Load once and predict many times

Load the ONNX bytes with `onnxrt.InferenceSession.from_bytes(model)?`. Keep the resulting session and pass it to the prediction function for each new batch. This example takes the same two rows of three features as the CLI example.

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

Use `session.inputs()` and `session.outputs()` to find your model's names and shapes. Each `ValueInfo` includes the element type, whether the rank is known, dimensions, dimension symbols and whether an input has a default. A dimension of `-1` is dynamic. The same symbol binds to the same size within one run.

## Load models and weights

| Input | Session constructor |
| --- | --- |
| Model bytes | `onnxrt.InferenceSession.from_bytes(model)?` |
| File path | `onnxrt.InferenceSession.open(path)?` |
| Model bytes and external weights | `onnxrt.InferenceSession.from_bytes_with_data(model, blobs)?` |

The byte-based constructors need no filesystem access. For external weights, use a `Map<str, Vec<u8>>` keyed by the model's exact `external_data.location` strings. The file-based constructor needs `std.sys.Fs` and can also return `std.sys.IoError`.

## Pass inputs and read outputs

- `run(move feeds)` consumes the named tensors and returns an owned map of all outputs. `run_selected(move feeds, names)` computes just the dependencies of the selected outputs. Both require all non-default inputs. A failed call leaves the session reusable.
- Use `Tensor.from_f32`, `Tensor.from_floats(dtype, shape, values)` or `Tensor.from_ints(dtype, shape, values)` to create dense tensors. The last two take owned vectors. `Tensor.decode(bytes)` and `tensor.encode(name)` handle standalone TensorProto messages.
- Check `shape()`, `dtype()` and `len()`. The `floats()` and `integers()` methods return borrowed slices of `f64` and `i64` respectively. The inactive slice is empty. Recover unsigned 64-bit values with `cast_unsigned()`. Use `to_f32()` to copy floating results into a new vector.

[Back to the quickstart](../README.md) · [Model compatibility](OPERATORS.md)
