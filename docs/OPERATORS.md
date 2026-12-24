# Operator coverage

The runtime recognizes **260 operator names**, counted once per domain. The list includes all 226 names in ONNX 1.22.0's standard, ML and preview schemas, plus 34 Microsoft operators. Some operators implement only a subset of data types, input forms, attributes or versions. See [validation](VALIDATION.md) for observed results. The [dispatcher](../src/kernels.blood) defines arity and selects kernels. The [session compiler](../src/session.blood) resolves Constant nodes when loading the model.

## Standard ONNX domain (202)

| Family | Names | Operators |
| --- | ---: | --- |
| Values and casting | 6 | `BitCast`, `Cast`, `CastLike`, `Constant`, `ConstantOfShape`, `Identity` |
| Unary math and activations | 43 | `Abs`, `Acos`, `Acosh`, `Asin`, `Asinh`, `Atan`, `Atanh`, `BitwiseNot`, `Ceil`, `Celu`, `Clip`, `Cos`, `Cosh`, `Elu`, `Erf`, `Exp`, `Floor`, `Gelu`, `HardSigmoid`, `HardSwish`, `IsInf`, `IsNaN`, `LeakyRelu`, `Log`, `Mish`, `Neg`, `Not`, `Reciprocal`, `Relu`, `Round`, `Selu`, `Shrink`, `Sigmoid`, `Sign`, `Sin`, `Sinh`, `Softplus`, `Softsign`, `Sqrt`, `Swish`, `Tan`, `Tanh`, `ThresholdedRelu` |
| Elementwise arithmetic, comparison and logic | 24 | `Add`, `And`, `BitShift`, `BitwiseAnd`, `BitwiseOr`, `BitwiseXor`, `Div`, `Equal`, `Greater`, `GreaterOrEqual`, `Less`, `LessOrEqual`, `Max`, `Mean`, `Min`, `Mod`, `Mul`, `Or`, `Pow`, `PRelu`, `Sub`, `Sum`, `Where`, `Xor` |
| Matrix operations | 4 | `Det`, `Einsum`, `Gemm`, `MatMul` |
| Reductions and probability | 17 | `ArgMax`, `ArgMin`, `CumProd`, `CumSum`, `Hardmax`, `LogSoftmax`, `ReduceL1`, `ReduceL2`, `ReduceLogSum`, `ReduceLogSumExp`, `ReduceMax`, `ReduceMean`, `ReduceMin`, `ReduceProd`, `ReduceSum`, `ReduceSumSquare`, `Softmax` |
| Shape and layout | 16 | `CenterCropPad`, `Concat`, `DepthToSpace`, `Expand`, `Flatten`, `Pad`, `Reshape`, `Shape`, `Size`, `Slice`, `SpaceToDepth`, `Split`, `Squeeze`, `Tile`, `Transpose`, `Unsqueeze` |
| Generation and indexing | 15 | `Compress`, `EyeLike`, `Gather`, `GatherElements`, `GatherND`, `NonZero`, `OneHot`, `Range`, `ReverseSequence`, `Scatter`, `ScatterElements`, `ScatterND`, `TopK`, `Trilu`, `Unique` |
| Convolution and pooling | 11 | `AveragePool`, `Col2Im`, `Conv`, `ConvTranspose`, `DeformConv`, `GlobalAveragePool`, `GlobalLpPool`, `GlobalMaxPool`, `LpPool`, `MaxPool`, `MaxUnpool` |
| Image transforms and detections | 8 | `AffineGrid`, `GridSample`, `ImageDecoder`, `MaxRoiPool`, `NonMaxSuppression`, `Resize`, `RoiAlign`, `Upsample` |
| Normalization and losses | 11 | `BatchNormalization`, `Dropout`, `GroupNormalization`, `InstanceNormalization`, `LayerNormalization`, `LpNormalization`, `LRN`, `MeanVarianceNormalization`, `NegativeLogLikelihoodLoss`, `RMSNormalization`, `SoftmaxCrossEntropyLoss` |
| Sequence models and attention | 8 | `Attention`, `CausalConvWithState`, `GRU`, `LSTM`, `LinearAttention`, `RNN`, `RotaryEmbedding`, `TensorScatter` |
| Control flow | 3 | `If`, `Loop`, `Scan` |
| Quantization | 7 | `ConvInteger`, `DequantizeLinear`, `DynamicQuantizeLinear`, `MatMulInteger`, `QLinearConv`, `QLinearMatMul`, `QuantizeLinear` |
| Spectral transforms | 6 | `BlackmanWindow`, `DFT`, `HammingWindow`, `HannWindow`, `MelWeightMatrix`, `STFT` |
| Text | 5 | `RegexFullMatch`, `StringConcat`, `StringNormalizer`, `StringSplit`, `TfIdfVectorizer` |
| Sequences | 9 | `ConcatFromSequence`, `SequenceAt`, `SequenceConstruct`, `SequenceEmpty`, `SequenceErase`, `SequenceInsert`, `SequenceLength`, `SequenceMap`, `SplitToSequence` |
| Optional values | 3 | `Optional`, `OptionalGetElement`, `OptionalHasElement` |
| Sampling | 6 | `Bernoulli`, `Multinomial`, `RandomNormal`, `RandomNormalLike`, `RandomUniform`, `RandomUniformLike` |

## ONNX-ML (19)

These operators use the `ai.onnx.ml` domain.

| Family | Names | Operators |
| --- | ---: | --- |
| Feature processing | 12 | `ArrayFeatureExtractor`, `Binarizer`, `CastMap`, `CategoryMapper`, `DictVectorizer`, `FeatureVectorizer`, `Imputer`, `LabelEncoder`, `Normalizer`, `OneHotEncoder`, `Scaler`, `ZipMap` |
| Linear and support vector models | 4 | `LinearClassifier`, `LinearRegressor`, `SVMClassifier`, `SVMRegressor` |
| Decision trees | 3 | `TreeEnsemble`, `TreeEnsembleClassifier`, `TreeEnsembleRegressor` |

## Preview attention (1)

The `ai.onnx.preview` domain includes `FlexAttention`. Its query, key and value inputs use rank-four tensors. Optional `score_mod` and `prob_mod` subgraphs can capture outer values and operate on the full score or probability tensor. Allow enough memory for the batch size times the number of query heads times both sequence lengths.

## Preview training (4)

The `ai.onnx.preview.training` domain includes `Adagrad`, `Adam`, `Gradient` and `Momentum`. See [training](#training) for supported gradients and state management.

## Microsoft domain (27)

The model must use the `com.microsoft` domain for the following nodes. The domain prefix is omitted in the table.

| Family | Names | Operators |
| --- | ---: | --- |
| Microsoft fused operators | 11 | `BiasGelu`, `DynamicQuantizeMatMul`, `FastGelu`, `FusedConv`, `FusedGemm`, `FusedMatMul`, `Gelu`, `MatMulIntegerToFloat`, `QuickGelu`, `SkipLayerNormalization`, `SkipSimplifiedLayerNormalization` |
| Quantized operators | 8 | `MatMulNBits`, `QLinearAdd`, `QLinearAveragePool`, `QLinearConv`, `QLinearGlobalAveragePool`, `QLinearMul`, `QLinearSigmoid`, `QLinearSoftmax` |
| Transformer blocks | 7 | `Attention`, `BiasSoftmax`, `BiasSplitGelu`, `EmbedLayerNormalization`, `GemmFastGelu`, `MultiHeadAttention`, `QAttention` |
| Pooling | 1 | `NhwcMaxPool` |

## Microsoft NCHWc domain (7)

The `com.microsoft.nchwc` domain includes `AveragePool`, `Conv`, `GlobalAveragePool`, `GlobalMaxPool`, `MaxPool`, `ReorderInput` and `ReorderOutput`. Constant convolution filters are unpacked at load time. The file omits the exporter's channel block width. Specify it with `--nchwc-block 8` or `--nchwc-block 16` when loading a graph that uses NCHWc convolution. A wrong width can give incorrect predictions even if the dimensions look valid.

## Model contract

- Supply an ONNX ModelProto with IR version 3–13, opset imports for the domains used, and a topologically sorted main graph. The loader accepts default opsets 6–27, plus opset 1 for graphs using only `Not`. It also accepts `ai.onnx` as a default-domain spelling. It handles selected historical forms of operators such as Softmax, Slice, DFT and Resize.
- The loader checks producers, names, node arity and declared tensor signatures. Some kernel-specific checks run only during execution. The loader is not a full ONNX schema checker. It can ignore unrecognized attributes or use current semantics for a legacy operator. Validate exported models with their source framework and compare representative inputs.
- Initializers may use typed data, little-endian raw data, or explicitly provided external byte buffers. For IR 4 and later, an initializer also listed as an input supplies the default feed. Each graph output must be named. Optional inputs may be omitted. Sparse inputs and initializers are expanded to dense storage. Binary outputs declared sparse use a SparseTensorProto with sorted flat offsets.
- Model-local functions can use attributes, defaults, overloads and other functions. Applications can register custom-domain operations with a [Blood execution provider](BLOOD.md#custom-operators-and-devices).
- The separate [ORT FlatBuffers reader](../src/ort_format.blood) accepts the `ORTM` identifier and format versions 4–6. Tests use version 6. It loads embedded weights, sparse initializers and nested graphs and sorts optimized nodes by dependency. External ORT tensor files and provider-specific runtime optimization records are unsupported. For a portable export, prefer standard ONNX with embedded weights.
- The [Linux C adapter and Vulkan CLI](NATIVE.md) have additional limits. CUDA, TensorRT, DirectML and other Microsoft providers are unavailable.

## Tensor representation

The [tensor codec](../src/tensor_proto.blood) supports dense row-major numeric, boolean and UTF-8 string tensors. Scalar shape is `[]`. An empty dimension yields zero elements. The available element encodings are

- float64, float32, float16 and bfloat16
- float8 E4M3FN, E4M3FNUZ, E5M2, E5M2FNUZ and E8M0, plus float4 E2M1
- signed and unsigned 2-, 4-, 8-, 16-, 32- and 64-bit integers
- boolean, string, complex64 and complex128

The codecs unpack reduced-precision values into the runtime's wider storage. Kernel type support varies. Integer copies and serialization preserve full-width bits. Kernels that convert to floating point can lose integer precision above 53 significant bits. Do not rely on exact unsigned arithmetic in all reductions or order-sensitive operations. Native complex values support serialization, copying and selected layout and indexing operations. DFT and STFT use real-valued tensors with a trailing real/imaginary dimension.

Use `BitCast` to reinterpret elements of equal bit width, including packed 2-bit and 4-bit values. The codec normalizes boolean values and can canonicalize floating-point NaN payloads. `Range` accepts float32 or float64 intermediate precision for float16 and bfloat16 inputs in opset 27.

The [container codec](../src/values.blood) handles tensor sequences, maps with integer or string keys, sequences of maps, optional tensors and optional tensor sequences. The graph signature selects the protobuf type. An omitted optional node input uses the standard empty-string placeholder. Arbitrary nested or sparse containers are unsupported.

## Kernel-specific limits

| Area | Behavior |
| --- | --- |
| Linear algebra | Floating-point Gemm uses rank-two matrices. MatMul handles vectors, broadcast batches and integer matrix products. FusedMatMul accepts last-two-axis transpose flags and scaling. It rejects batch transposition. |
| Spatial | Floating-point convolution, transposed convolution and pooling use channels-first layouts. DeformConv and RoiAlign are two-dimensional. AffineGrid and GridSample accept two or three spatial axes. |
| Quantization | QuantizeLinear and DequantizeLinear handle scalar, per-axis and blocked parameters. Matrix and convolution products use byte inputs. Scaled products accept scalar activation and output parameters and scalar or per-column or per-filter weight parameters. The Microsoft domain adds selected channels-last paths. MatMulNBits unpacks 2–8 bit weights in power-of-two blocks of at least 16 values. Tests exercise 4-bit weights. |
| Fusions | FusedConv handles an optional same-shape residual and selected activations, including Clip with two bounds. FusedGemm supports selected activations such as Relu. The skip normalization kernels handle residual inputs, optional bias and the fourth residual output. |
| Attention | Attention accepts rank-three packed heads with head-count attributes or rank-four head-major inputs. It handles causal and explicit masks, grouped query heads and past/present key and value tensors. TensorScatter supports linear and circular cache writes. |
| Streaming | CausalConvWithState uses one filter per channel, an optional bias and optional SiLU activation. LinearAttention accepts packed heads and the linear, gated, delta and gated delta update rules. Both return state explicitly. Pass it as `past_state` for the next chunk in the same stream. |
| Recurrence | RNN, GRU and LSTM accept either input layout and forward, reverse or bidirectional execution. Explicit activations are limited to Sigmoid, Tanh, Relu, Softplus and Softsign. |
| Control flow | If, Loop, Scan and SequenceMap bodies can capture outer values. Scan also handles the opset 8 batch and sequence-length inputs. A zero-iteration scan needs a concrete output shape in the body. See [resource limits](#resource-limits). |
| Spectral | DFT supports real and complex signals, resizing, inverse transforms and selectable axes. STFT expects a batch of signals with one or two components. A one-sided forward DFT requires a real signal. For the inverse, pass the original signal length if it was odd. Prime lengths use a direct quadratic transform. |
| Text | StringNormalizer uses Blood's Unicode case operations. Locale-specific behavior can differ. RegexFullMatch uses the Blood regex engine. TfIdfVectorizer accepts integer or string tokens. |
| Image decoding | ImageDecoder accepts BMP, JPEG, JPEG 2000, PNG, PNM, TIFF and WebP inputs in supported variants. Output choices are RGB, BGR and Grayscale. TIFF expects uncompressed chunky 8-bit data. JPEG 2000 uses one tile, one layer, reversible 5/3 coding, LRCP order and one or three unsigned 8-bit components. |
| Random draws | Each run starts with a 32-bit seed, zero by default. Explicit model seeds take precedence. Repeated execution inside a loop advances the stream. Different runtimes can produce different draws from the same seed. |

## Training

The `train` command reads an ONNX `TrainingInfoProto` with initialization, an algorithm graph and update bindings. One step evaluates the combined graph, verifies all replacements, then updates the stored initializers. A saved checkpoint is an ONNX model usable for inference or further training. It preserves the other model fields and unchanged external weight references. The `--resume` flag skips initialization. Random generator positions restart on reload.

Training-mode Dropout and BatchNormalization expose their additional outputs. The [reverse-mode implementation](../src/gradient.blood) differentiates a scalar objective through supported floating-point paths, including broadcast arithmetic, common activations, reshaping, transposition, matrix multiplication, convolution, pooling, selected reductions, Softmax, LogSoftmax and classification losses. Training-mode Dropout needs its mask output for differentiation. Unsupported paths, including differentiation through control flow or secondary outputs, can fail. The runtime does not generate training algorithms for inference-only models or load Microsoft's separate training checkpoint format.

## Resource limits

The loader accepts messages up to 2,147,483,647 bytes. Dense tensor rank is capped at 64 and the product of nonzero dimensions at 134,217,728. Spatial index tables have the same element cap. Nested graph and function calls have a depth limit of 12. A Loop may execute up to one million iterations. Tensor sequences are limited to one million items. There is no global memory or CPU budget. Widened storage, copied transforms, and scratch buffers can use substantially more memory than the model file. Run trusted models and validate resource use for your workload.

## Execution details

The [loader](../src/model.blood) parses ONNX protobufs and the [session](../src/session.blood) maps names to slots in topological order, folds Constant nodes, validates producers, and finds the last use of intermediate values. By default the [optimizer](../src/optimize.blood) also folds small expressions over immutable constants and prunes unused steps. Use `--no-optimize` to disable these extra passes. The session retains weights and the compiled plan. Each call creates an independent execution frame and borrows inputs for each CPU kernel. Control-flow bodies use nested plans with explicit captures.

The implementation favors readable, portable kernels. Floating-point tensors use widened storage and round to their declared format between graph nodes. Floating matrix products use the Blood reference BLAS implementation. Convolutions reuse a spatial index table across batches and channels. `--threads N` lets large matrix products and convolutions distribute independent rows or output planes across Blood's task pool. The default is one worker. The graph runs in dependency order. Attention computes one score row at a time unless score output is requested. Quantized convolution uses exact centered byte products followed by float32 rescaling.
