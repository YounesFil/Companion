"""Explicitly provision or verify the Windows CUDA reviewer cache."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from companion.reviewer import ROOT, WEIGHTS

RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b13502"
REVISION = "1cd86afb9a95c410a6038ab3b40d8b578c892266"
MODEL = f"https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/{REVISION}"
RUNTIME = {
    "cudart-llama-bin-win-cuda-12.4-x64.zip": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    "llama-b13502-bin-win-cuda-12.4-x64.zip": "68eab5dfe625cd56dfc129b40dd66b2dd4c50f4c0310491cefa6a1b54ce88eab",
}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Invalid file digest for {path.name}")


def prepare(offline):
    ROOT.mkdir(exist_ok=True)
    for files, source in [(RUNTIME, RELEASE), (WEIGHTS, MODEL)]:
        for name, digest in files.items():
            target = ROOT / name
            if not target.exists() and not offline:
                with TemporaryDirectory(dir=ROOT) as directory:
                    part = Path(directory) / name
                    with urlopen(f"{source}/{name}", timeout=300) as stream, part.open("xb") as out:
                        while block := stream.read(2**20):
                            out.write(block)
                            if out.tell() > 2_500_000_000:
                                raise ValueError("Unexpected size")
                    verify(part, digest)
                    part.replace(target)
            verify(target, digest)
            if files is RUNTIME and not offline:
                with ZipFile(target) as archive:
                    archive.extractall(ROOT / "bin")
            print("Verified", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    prepare(parser.parse_args().verify_only)
