"""Explicit setup for the Apache-2.0 Depth Anything V2 Small ONNX conversion.

Base weights https://huggingface.co/depth-anything/Depth-Anything-V2-Small
Conversion https://huggingface.co/onnx-community/depth-anything-v2-small
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from companion.room import MODEL, MODEL_BYTES, MODEL_SHA256, verify_model


REVISION = "4472b7362082ad9968fee890ca0f1e5aca36b93d"
URL = f"https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/{REVISION}/onnx/model.onnx"


def fetch(target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        partial = Path(folder) / target.name
        with urlopen(URL, timeout=60) as response, partial.open("xb") as out:
            while data := response.read(1 << 20):
                if out.tell() + len(data) > MODEL_BYTES:
                    raise ValueError("Depth model exceeds its published size.")
                out.write(data)
        verify_model(partial)
        partial.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Validate the cache offline.")
    args = parser.parse_args()
    if not MODEL.exists() and not args.verify_only:
        fetch(MODEL)
    verify_model(MODEL)
    print(f"Verified {MODEL.name} ({MODEL_BYTES} bytes) SHA-256 {MODEL_SHA256}")


if __name__ == "__main__":
    main()
