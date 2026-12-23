"""Pipe controlled hand observations to the actual JS compositor, without files."""
import base64
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from companion.temporal import Stream
from diagnostics.temporal_bench import sequences


def encode(array):
    return base64.b64encode(array.tobytes()).decode("ascii")


def main():
    cv2.setNumThreads(1)
    model = Stream()
    rows = []
    try:
        for kind, i, rgb, box, truth in sequences(41):
            if kind != "hand":
                continue
            # The prompt has a fixed margin and lags by one observation.
            if not rows:
                previous = box
            l, t, r, b = previous
            previous = box
            prompt = f"hand,{max(0,l-.02)},{max(0,t-.02)},{min(1,r+.02)},{b}"
            depth, _, layer = model.surfaces(rgb, "crossing", prompt)
            bits = np.packbits(layer[1], bitorder="little") if layer else np.empty(0, np.uint8)
            thumb = cv2.resize(rgb, (160,90), interpolation=cv2.INTER_AREA)
            rows.append(dict(rgb=encode(cv2.cvtColor(thumb, cv2.COLOR_RGB2RGBA)),
                             truth=encode(truth), depth=encode(depth), bits=encode(bits)))
    finally:
        model.close()
    subprocess.run(["node", str(Path(__file__).with_suffix(".mjs"))],
                   input=json.dumps(rows).encode("ascii"), check=True)


if __name__ == "__main__":
    main()
