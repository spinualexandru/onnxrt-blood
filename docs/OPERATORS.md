# Operator coverage

The runtime recognizes **190 operator names**. The tables count a name once per domain. Some operators implement only a subset of data types, input forms, attributes or versions. See [validation](VALIDATION.md) for observed results. The [dispatcher](../src/kernels.blood) defines arity and selects kernels. The [session compiler](../src/session.blood) resolves Constant nodes when loading the model.

## Standard ONNX domain (173)

| Family | Names | Operators |
| --- | ---: | --- |
| Values and casting | 5 | `Cast`, `CastLike`, `Constant`, `ConstantOfShape`, `Identity` |
| Unary math and activations | 43 | `Abs`, `Acos`, `Acosh`, `Asin`, `Asinh`, `Atan`, `Atanh`, `BitwiseNot`, `Ceil`, `Celu`, `Clip`, `Cos`, `Cosh`, `Elu`, `Erf`, `Exp`, `Floor`, `Gelu`, `HardSigmoid`, `HardSwish`, `IsInf`, `IsNaN`, `LeakyRelu`, `Log`, `Mish`, `Neg`, `Not`, `Reciprocal`, `Relu`, `Round`, `Selu`, `Shrink`, `Sigmoid`, `Sign`, `Sin`, `Sinh`, `Softplus`, `Softsign`, `Sqrt`, `Swish`, `Tan`, `Tanh`, `ThresholdedRelu` |
| Elementwise arithmetic, comparison and logic | 24 | `Add`, `And`, `BitShift`, `BitwiseAnd`, `BitwiseOr`, `BitwiseXor`, `Div`, `Equal`, `Greater`, `GreaterOrEqual`, `Less`, `LessOrEqual`, `Max`, `Mean`, `Min`, `Mod`, `Mul`, `Or`, `Pow`, `PRelu`, `Sub`, `Sum`, `Where`, `Xor` |
| Matrix operations | 4 | `Det`, `Einsum`, `Gemm`, `MatMul` |
| Reductions and probability | 16 | `ArgMax`, `ArgMin`, `CumSum`, `Hardmax`, `LogSoftmax`, `ReduceL1`, `ReduceL2`, `ReduceLogSum`, `ReduceLogSumExp`, `ReduceMax`, `ReduceMean`, `ReduceMin`, `ReduceProd`, `ReduceSum`, `ReduceSumSquare`, `Softmax` |
| Shape and layout | 16 | `CenterCropPad`, `Concat`, `DepthToSpace`, `Expand`, `Flatten`, `Pad`, `Reshape`, `Shape`, `Size`, `Slice`, `SpaceToDepth`, `Split`, `Squeeze`, `Tile`, `Transpose`, `Unsqueeze` |
| Generation and indexing | 15 | `Compress`, `EyeLike`, `Gather`, `GatherElements`, `GatherND`, `NonZero`, `OneHot`, `Range`, `ReverseSequence`, `Scatter`, `ScatterElements`, `ScatterND`, `TopK`, `Trilu`, `Unique` |
| Convolution and pooling | 11 | `AveragePool`, `Col2Im`, `Conv`, `ConvTranspose`, `DeformConv`, `GlobalAveragePool`, `GlobalLpPool`, `GlobalMaxPool`, `LpPool`, `MaxPool`, `MaxUnpool` |
| Image transforms and detections | 6 | `AffineGrid`, `GridSample`, `NonMaxSuppression`, `Resize`, `RoiAlign`, `Upsample` |
| Normalization and losses | 11 | `BatchNormalization`, `Dropout`, `GroupNormalization`, `InstanceNormalization`, `LayerNormalization`, `LpNormalization`, `LRN`, `MeanVarianceNormalization`, `NegativeLogLikelihoodLoss`, `RMSNormalization`, `SoftmaxCrossEntropyLoss` |
| Sequence models and attention | 6 | `Attention`, `GRU`, `LSTM`, `RNN`, `RotaryEmbedding`, `TensorScatter` |
| Control flow | 3 | `If`, `Loop`, `Scan` |
| Quantization | 7 | `ConvInteger`, `DequantizeLinear`, `DynamicQuantizeLinear`, `MatMulInteger`, `QLinearConv`, `QLinearMatMul`, `QuantizeLinear` |
| Spectral transforms | 6 | `BlackmanWindow`, `DFT`, `HammingWindow`, `HannWindow`, `MelWeightMatrix`, `STFT` |

## Microsoft domain (17)

The model must use the `com.microsoft` domain for the following nodes. The domain prefix is omitted in the table.

| Family | Names | Operators |
| --- | ---: | --- |
| Microsoft fused operators | 11 | `BiasGelu`, `DynamicQuantizeMatMul`, `FastGelu`, `FusedConv`, `FusedGemm`, `FusedMatMul`, `Gelu`, `MatMulIntegerToFloat`, `QuickGelu`, `SkipLayerNormalization`, `SkipSimplifiedLayerNormalization` |
| Microsoft quantized operators | 6 | `QLinearAdd`, `QLinearAveragePool`, `QLinearGlobalAveragePool`, `QLinearMul`, `QLinearSigmoid`, `QLinearSoftmax` |

## Model contract

- Supply an ONNX ModelProto with IR version 3–13, a default domain opset import, and a topologically sorted main graph. The loader accepts default opsets 6–25, plus opset 1 for graphs using only `Not`. It also accepts `ai.onnx` as a default-domain spelling. It handles selected historical forms of operators such as Softmax, Slice, DFT and Resize.
- The loader checks producers, names, node arity and declared tensor signatures. Some kernel-specific checks run only during execution. The loader is not a full ONNX schema checker. It can ignore unrecognized attributes or use current semantics for a legacy operator. Validate exported models with their source framework and compare representative inputs.
- Initializers may use typed data, little-endian raw data, or explicitly provided external byte buffers. For IR 4 and later, an initializer also listed as an input supplies the default feed. Each graph output must be a named tensor.
- A session can load binary ONNX graphs emitted by the Microsoft optimizer when they use the operators above. It cannot load the separate ORT flatbuffer format, expand model-local functions, or execute arbitrary custom domains such as `ai.onnx.ml`. It does not reproduce the optimizer, execution-provider API, multithreading, device placement, training or C ABI.

## Tensor representation

The [tensor codec](../src/tensor_proto.blood) supports dense, row-major numeric and boolean tensors. Scalar shape is `[]`. An empty dimension yields zero elements. The available element encodings are

- float64, float32, float16 and bfloat16
- float8 E4M3FN, E4M3FNUZ, E5M2, E5M2FNUZ and E8M0, plus float4 E2M1
- signed and unsigned 2-, 4-, 8-, 16-, 32- and 64-bit integers
- boolean

The codecs unpack reduced-precision values into the runtime's wider storage. Kernel type support varies. Integer copies and serialization preserve full-width bits. Kernels that convert to floating point can lose integer precision above 53 significant bits. Do not rely on exact unsigned arithmetic in all reductions or order-sensitive operations. Complex numbers for DFT and STFT use a trailing real/imaginary dimension. Native complex, string, sparse, map, sequence and optional-typed values are unsupported. An omitted optional **node input** can still use the standard empty-string placeholder.

## Kernel-specific limits

| Area | Behavior |
| --- | --- |
| Linear algebra | Floating-point Gemm uses rank-two matrices. MatMul handles vectors, broadcast batches and integer matrix products. FusedMatMul accepts last-two-axis transpose flags and scaling. It rejects batch transposition. |
| Spatial | Floating-point convolution, transposed convolution and pooling use channels-first layouts. DeformConv and RoiAlign are two-dimensional. AffineGrid and GridSample accept two or three spatial axes. |
| Quantization | QuantizeLinear and DequantizeLinear handle scalar, per-axis and blocked parameters. Matrix and convolution products use byte inputs. Scaled products accept scalar activation and output parameters and scalar or per-column or per-filter weight parameters. Microsoft quantized pooling requires channels first. |
| Fusions | FusedConv handles an optional same-shape residual and selected activations, including Clip with two bounds. FusedGemm supports selected activations such as Relu. The skip normalization kernels handle residual inputs, optional bias and the fourth residual output. |
| Attention | Attention accepts rank-three packed heads with head-count attributes or rank-four head-major inputs. It handles causal and explicit masks, grouped query heads and past/present key and value tensors. TensorScatter supports linear and circular cache writes. |
| Recurrence | RNN, GRU and LSTM accept either input layout and forward, reverse or bidirectional execution. Explicit activations are limited to Sigmoid, Tanh, Relu, Softplus and Softsign. |
| Control flow | Tensor-valued If, Loop and Scan bodies can capture outer values. Scan requires opset 9 or later. A zero-iteration scan needs a concrete output shape in the body. See [resource limits](#resource-limits). |
| Spectral | DFT supports real and complex signals, resizing, inverse transforms and selectable axes. STFT expects a batch of signals with one or two components. One-sided output requires real forward input. Prime lengths use a direct quadratic transform. |
| Training | Dropout and BatchNormalization implement inference. The two loss operators compute values only. Training-mode outputs, stochastic operators and gradient calculation are unsupported. |

## Resource limits

The loader accepts messages up to 2,147,483,647 bytes. Dense tensor rank is capped at 64 and the product of nonzero dimensions at 134,217,728. Spatial index tables have the same element cap. Nested graph depth is limited to 12 and a Loop may execute up to one million iterations. There is no global memory or CPU budget. Widened storage, copied transforms, and scratch buffers can use substantially more memory than the model file. Run trusted models and validate resource use for your workload.

## Execution details

The [loader](../src/model.blood) parses ONNX protobufs and the [session](../src/session.blood) maps names to slots in topological order, folds Constant nodes, validates producers, and finds the last use of intermediate values. The session retains weights and the compiled plan. Each call creates an independent execution frame and borrows inputs for each CPU kernel. Control-flow bodies use nested plans with explicit captures.

The implementation favors readable, portable kernels. Floating-point tensors use widened storage and round to their declared format between graph nodes. Matrix products use the reference BLAS implementation. Convolutions reuse a spatial index table across batches and channels. Attention computes one score row at a time unless score output is requested. Quantized convolution uses exact centered byte products followed by float32 rescaling.
