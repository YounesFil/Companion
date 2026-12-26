"""Stage hash-verified, local-only dependencies for the browser scene."""

import argparse
import hashlib
from pathlib import Path
import sys
from tarfile import open as open_tar
from urllib.request import urlopen

RUNTIME = Path(sys.prefix) / "companion-assets"
SOURCES = {
    "blaze_face_short_range.tflite": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
    ),
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    ),
    "three.tgz": (
        "https://registry.npmjs.org/three/-/three-0.180.0.tgz",
        "ad66d724565ee29a2467277fa84daa5ed0211d6b8d446e9ef29f6bae0cd14144",
    ),
    "tasks-vision.tgz": (
        "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-1.5.0.tgz",
        "a7c5ae711487d0d68b30d8d725d8fd468f89b3573a80d37d22879cab57db1350",
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    ),
}
PACKAGES = {
    "three.tgz": {
        "three.module.min.js": "build/three.module.min.js",
        "three.core.min.js": "build/three.core.min.js",
        "three-LICENSE.txt": "LICENSE",
    },
    "tasks-vision.tgz": {
        "vision_bundle.mjs": "vision_bundle.mjs",
        "vision_wasm_module_internal.js": "wasm/vision_wasm_module_internal.js",
        "vision_wasm_module_internal.wasm": "wasm/vision_wasm_module_internal.wasm",
        "vision-LICENSE.txt": "LICENSE",
    },
}
ASSET_NAMES = frozenset(name for package in PACKAGES.values() for name in package) | {
    "pose_landmarker_lite.task", "hand_landmarker.task", "blaze_face_short_range.tflite"
}


def acquire(folder: Path, name: str, offline: bool) -> Path:
    url, sha = SOURCES[name]
    path = folder / name
    if not path.exists() and not offline:
        with urlopen(url, timeout=45) as response:
            data = response.read(32 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Unexpected download digest for {name}")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Unexpected cache digest for {name}")
    return path


def prepare(cache: Path, target: Path, offline: bool):
    cache.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        source = acquire(cache, name, offline)
        if name not in PACKAGES:
            (target / name).write_bytes(source.read_bytes())
            continue
        with open_tar(source) as package:
            for dest, relative in PACKAGES[name].items():
                member = package.getmember("package/" + relative)
                if not member.isfile():
                    raise ValueError(relative)
                (target / dest).write_bytes(package.extractfile(member).read())
    for name in sorted(ASSET_NAMES):
        print(name, (target / name).stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Only use existing archives")
    args = parser.parse_args()
    prepare(Path(sys.prefix) / "glider-build", RUNTIME, args.offline)
