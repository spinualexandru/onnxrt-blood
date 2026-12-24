BLOOD ?= blood
PYTHON ?= uv run --no-project --python 3.12 --with-requirements tests/requirements.txt python
BIN := build/onnxrt

.PHONY: all test verify models
all: $(BIN)

$(BIN): package.blood package.lock $(wildcard src/*.blood examples/*.blood)
	mkdir -p build
	$(BLOOD) build -o $(BIN)

test:
	$(BLOOD) test
	$(BLOOD) check
	$(BLOOD) lint

verify: $(BIN)
	mkdir -p build/verified
	$(BLOOD) test --release
	$(PYTHON) tests/cli.py $(BIN)
	$(PYTHON) tests/reference.py $(BIN)
	$(PYTHON) tests/backend.py $(BIN) --report build/verified/backend.json
	$(PYTHON) tests/backend.py $(BIN) --ort --report build/verified/ort.json
	$(PYTHON) tests/coverage.py build/verified

models: $(BIN)
	$(PYTHON) tests/model_zoo.py
	$(PYTHON) tests/reference.py --optimized $(BIN) .blood/models/mnist-12*.onnx .blood/models/mobilenetv2-12*.onnx .blood/models/squeezenet1.1-7.onnx
