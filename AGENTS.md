# Working on onnxrt

Use Blood 0.0.22 and the checked-in dependency lock. Run `blood test` while iterating, then `blood check`, `blood lint`, and `blood build -o build/onnxrt`. Run `make verify` for cross-runtime comparisons. The optional `make models` also downloads five public models.

Kernel registration and arity live in `src/kernels.blood`. Keep CPU inference entirely in Blood. Python is used for test tooling and fixture generation. When changing coverage, inspect per-case reports in `build/verified` before updating `tests/baseline.json`.
