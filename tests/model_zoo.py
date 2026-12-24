"""Fetch the five optional ONNX Model Zoo test models, checking file digests."""
import hashlib
from pathlib import Path
import urllib.request

BASE = "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/"
MODELS = {
    "mnist/model/mnist-12.onnx": "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd",
    "mnist/model/mnist-12-int8.onnx": "5eac0752eecf4991a5e4157cf31a186f2c61090494019e87979ac17df1dae253",
    "mobilenet/model/mobilenetv2-12.onnx": "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5",
    "mobilenet/model/mobilenetv2-12-int8.onnx": "cc028fe6cae7bc11a4ff53cfc9b79c920e8be65ce33a904ec3e2a8f66d77f95f",
    "squeezenet/model/squeezenet1.1-7.onnx": "1eeff551a67ae8d565ca33b572fc4b66e3ef357b0eb2863bb9ff47a918cc4088",
}


def main():
    directory = Path(".blood/models")
    directory.mkdir(parents=True, exist_ok=True)
    for path, digest in MODELS.items():
        dest = directory / Path(path).name
        if not dest.exists():
            with urllib.request.urlopen(BASE + path, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected digest for {path}")
            dest.write_bytes(data)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected digest for {dest}")
        print(f"Verified {dest}")


if __name__ == "__main__":
    main()
