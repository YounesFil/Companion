"""Obtain the fixed SmolVLM graph set. Runtime inference never downloads files."""

import argparse
from urllib.request import urlopen

from companion.interpreter import HASHES, MODEL_DIR, verify

REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
ROOT = f"https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/{REVISION}/onnx"

def prepare(offline: bool):
    MODEL_DIR.mkdir(exist_ok=True)
    for name, digest in HASHES.items():
        path = MODEL_DIR / f"{name}_quantized.onnx"
        if not path.exists() and not offline:
            temp = path.with_suffix(".part")
            try:
                with urlopen(f"{ROOT}/{path.name}", timeout=90) as response, temp.open("wb") as out:
                    while block := response.read(1024 * 1024):
                        out.write(block)
                        if out.tell() > 140_000_000:
                            raise ValueError("Model exceeds expected size")
                verify(temp, digest)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        verify(path, digest)
        print("Verified", path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    prepare(parser.parse_args().verify_only)
