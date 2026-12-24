# Use the Linux C library or Vulkan CLI

The default [CPU quickstart](../README.md) needs only Blood and Clang. Both options on this page are separate builds, tested on Linux x86-64. Start from the root of the repository after `blood pkg fetch`.

## Call a model from C

Use `make shared` to build `build/libonnxrt_blood.so`. The build needs a C11 compiler, Make, pthreads, curl and sha256sum. It downloads two [public v1.24.4 headers](https://github.com/microsoft/onnxruntime/tree/v1.24.4/include/onnxruntime/core/session) into `build/ort_headers` and verifies their [checksums](../native/headers.sha256). The shared library performs CPU inference in Blood.

To compile and run the [complete C example](../tests/native.c), run `make test-native`. You can use the same linker settings in a small app.

```sh
cc -std=c11 -Ibuild/ort_headers tests/native.c -Lbuild -lonnxrt_blood \
  -Wl,-rpath,'$ORIGIN' -pthread -lm -o build/native-test
./build/native-test
```

Include `<onnxruntime_c_api.h>` and request API version 24 from `OrtGetApiBase()->GetApi(ORT_API_VERSION)`. The adapter exposes **56 entries** in the [function table](../native/ort_api.c). **Check every function you rely on.** Other versions return a null API pointer. Unimplemented entries are null pointers, so calling them can crash an application. Existing bindings that assume the complete Microsoft API need to be adapted.

| Task | Supported calls and behavior |
| --- | --- |
| Open a model | Create an environment and session options, then call `CreateSession` with a path or `CreateSessionFromArray` with bytes. Use embedded weights and dense, fixed-width input and output types. |
| Configure CPU work | `SetIntraOpNumThreads` sets the limit for parallel matrix and convolution work. Zero uses the default of one. `SetSessionGraphOptimizationLevel` accepts `ORT_DISABLE_ALL` and `ORT_ENABLE_BASIC`. `AddSessionConfigEntry` accepts `onnxrt.nchwc_block` with value `8` or `16`. |
| Inspect the signature | Read input and output counts, names, tensor types and dimensions. Dynamic dimensions appear as `-1`. Free returned names with the same allocator. |
| Supply data | `CreateTensorAsOrtValue` allocates a tensor. `CreateTensorWithDataAsOrtValue` wraps your CPU buffer. Keep that buffer alive through every call that uses it. The bridge copies tensor data across the language boundary. |
| Predict | `Run` takes named feeds and fetches. Initialize an output pointer to `NULL` to request allocation or supply a tensor of the exact resulting type and shape. |
| Reuse bindings | Use `CreateIoBinding`, `BindInput`, `BindOutput` and `RunWithBinding`. For dynamic output shapes, use `BindOutputToDevice` with CPU memory info. Read the resulting handles with `GetBoundOutputValues`. Release each value and free the returned array with the allocator. |
| Handle errors | A null status signals success. Read errors with `GetErrorMessage` and release them with `ReleaseStatus`. Release bindings before sessions, and release owned values, options and environment handles when done. |

One worker owns each session. Concurrent calls to `Run` on a shared session execute in sequence. Use a separate binding for each caller. Wait for all calls to finish before releasing the session. Strings, containers, sparse graph inputs and outputs, external weights, training and Vulkan are outside this C subset.

## Run with Vulkan

Install a Vulkan loader, driver, development headers and `glslangValidator`. On Debian-family systems the build packages are `libvulkan-dev` and `glslang-tools`. Use a Vulkan implementation with a compute queue and host-visible, coherent buffer memory.

```sh
make vulkan
./build/onnxrt-vulkan run examples/classifier.onnx --profile build/trace.json examples/features.pb
```

The command accepts the CPU CLI's arguments. Predictions go to standard output. The selected device name and dispatch count appear on standard error when a device is used. A trace labels Vulkan calls as `ExecutionProvider` and CPU calls as `CPU`.

The [provider](../vulkan/src/main.blood) can dispatch 12 float32 operations to a [compute shader](../vulkan/kernel.comp).

- `Gemm`, `MatMul` and two-dimensional NCHW `Conv`, including groups, strides, explicit padding and dilation
- `Relu`, `Sigmoid`, `Tanh`, `Neg` and `Abs`
- `Add`, `Sub`, `Mul` and `Div` for equal input shapes

Unsupported shapes and types use the regular CPU implementation. Node inputs and results move between host and device for each dispatch. Small workloads can be faster on the CPU. A device initialization or dispatch error stops the run. Use the CPU executable if no Vulkan device is available.

`make test-vulkan` checks both the dispatch counts and output values. The recorded validation used Mesa's software Vulkan driver. Physical GPU performance and compatibility remain unverified.

[Back to the quickstart](../README.md) · [Validation results](VALIDATION.md)
