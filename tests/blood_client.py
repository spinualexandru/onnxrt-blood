"""Install the current Git commit into a separate application with no grants."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    blood = sys.argv[1]
    repo = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        subprocess.run([blood, "new", "predict"], cwd=root, check=True)
        app = root / "predict"
        src = (repo / "examples/client.blood").read_text().replace("namespace onnxrt.example", "namespace predict")
        (app / "main.blood").write_text(src)
        (app / "examples").mkdir()
        shutil.copyfile(repo / "examples/classifier.onnx", app / "examples/classifier.onnx")
        env = dict(os.environ, BLOOD_PKG_ALLOW_LOCAL="1")
        subprocess.run([blood, "pkg", "add", repo.as_uri(), "--rev", revision, "--name", "onnxrt"],
                       cwd=app, env=env, check=True)
        subprocess.run([blood, "pkg", "fetch"], cwd=app, env=env, check=True)
        result = subprocess.check_output([blood, "run", "predict.main"], cwd=app, env=env, text=True)
        assert result.strip() == "Predicted classes [0, 1]", result
        print(result.strip())


if __name__ == "__main__":
    main()
