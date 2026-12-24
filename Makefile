BLOOD ?= blood
PYTHON ?= uv run --no-project --python 3.12 --with-requirements tests/requirements.txt python
BIN := build/onnxrt
NCHWC_BLOCK ?=
THREADS ?= 1

.PHONY: all test verify models test-client
all: $(BIN)

$(BIN): workspace.blood package.blood package.lock $(wildcard src/*.blood examples/*.blood)
	mkdir -p build
	$(BLOOD) build -o $(BIN)

test:
	$(BLOOD) test
	$(BLOOD) check
	$(BLOOD) lint

test-client:
	python3 tests/blood_client.py $(BLOOD)

verify: $(BIN)
	mkdir -p build/verified
	$(BLOOD) test --release
	$(PYTHON) tests/cli.py $(BIN)
	$(PYTHON) tests/reference.py $(BIN)
	$(PYTHON) tests/extended.py $(BIN)
	$(PYTHON) tests/transformers.py $(BIN)
	$(PYTHON) tests/backend.py $(BIN) --report build/verified/backend.json
	$(PYTHON) tests/backend.py $(BIN) --ort --report build/verified/ort.json
	$(PYTHON) tests/coverage.py build/verified

models: $(BIN)
	$(PYTHON) tests/model_zoo.py
	$(PYTHON) tests/reference.py --optimized --threads $(THREADS) $(if $(NCHWC_BLOCK),--nchwc-block $(NCHWC_BLOCK)) $(BIN) .blood/models/mnist-12*.onnx .blood/models/mobilenetv2-12*.onnx .blood/models/squeezenet1.1-7.onnx

# Static GitHub Pages demo. Blood needs Clang with a WebAssembly backend
# and wasm-ld (or the absolute path to the linker in BLOOD_WASM_LD).
BROWSER_PYTHON := uv run --no-project --python 3.12 --with-requirements tests/requirements.txt --with playwright==1.66.1 python
.PHONY: web test-browser test-pages
web:
	$(BLOOD) build digit --target wasm32-unknown-unknown --emit cdylib --opt s -o docs/demo/onnxrt.wasm
	chmod 644 docs/demo/onnxrt.wasm

test-browser:
	$(BROWSER_PYTHON) tests/browser.py

test-pages:
	$(BROWSER_PYTHON) tests/browser.py --live

# Optional Linux C ABI. Fetch only the two pinned public API headers.
ORT_HEADERS := build/ort_headers
ORT_INCLUDE_URL := https://raw.githubusercontent.com/microsoft/onnxruntime/v1.24.4/include/onnxruntime/core/session
ORT_CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -I$(ORT_HEADERS) -Ibuild
.PHONY: shared test-native
shared: build/libonnxrt_blood.so

$(ORT_HEADERS)/.verified: native/headers.sha256
	mkdir -p $(ORT_HEADERS)
	curl -fsSL $(ORT_INCLUDE_URL)/onnxruntime_c_api.h -o $(ORT_HEADERS)/onnxruntime_c_api.h
	curl -fsSL $(ORT_INCLUDE_URL)/onnxruntime_ep_c_api.h -o $(ORT_HEADERS)/onnxruntime_ep_c_api.h
	sha256sum -c native/headers.sha256
	touch $@

build/bridge.a: package.blood package.lock workspace.blood native/package.blood $(wildcard native/src/*.blood src/*.blood)
	mkdir -p build
	$(BLOOD) build bridge --emit staticlib --emit-header build/bridge.h -o $@

build/libonnxrt_blood.so: native/ort_api.c native/exports.map build/bridge.a $(ORT_HEADERS)/.verified
	$(CC) $(ORT_CFLAGS) -fPIC -shared $< build/bridge.a -pthread -lm -ldl -Wl,-z,defs -Wl,--version-script=native/exports.map -o $@

test-native: shared
	$(CC) $(ORT_CFLAGS) tests/native.c -Lbuild -lonnxrt_blood -Wl,-rpath,'$$ORIGIN' -pthread -lm -o build/native-test
	build/native-test

# Optional Vulkan CLI. Requires glslangValidator and the Vulkan SDK.
.PHONY: vulkan test-vulkan
vulkan: build/onnxrt-vulkan

vulkan/kernel.generated.h: vulkan/kernel.comp
	glslangValidator -V $< --vn obb_shader -o $@

build/onnxrt-vulkan: vulkan/kernel.generated.h vulkan/device.c vulkan/package.blood workspace.blood package.blood package.lock $(wildcard src/*.blood vulkan/src/*.blood)
	mkdir -p build
	$(BLOOD) build vkclient.main -o $@

test-vulkan: vulkan
	$(PYTHON) tests/vulkan.py build/onnxrt-vulkan
