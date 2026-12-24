"""Build fixed-rate inputs from cached public test footage only."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import cv2

from companion.detection import Detector
from companion.room import Room

CACHE = Path(__file__).resolve().parents[2] / ".venv/replay"
GALLERY = CACHE.parent / "temporal/segment/demo/data/gallery"
CLIPS = {"cat1": CACHE / "cat1.webm", "cups": GALLERY / "02_cups.mp4",
         "coffee": GALLERY / "04_coffee.mp4"}


def extract(name, detector, room):
    video = cv2.VideoCapture(str(CLIPS[name]))
    if not video.isOpened():
        raise FileNotFoundError(CLIPS[name])
    fps = video.get(cv2.CAP_PROP_FPS)
    samples = []
    frame = 0
    try:
        while video.grab():
            if frame >= round(len(samples)*fps/6):
                ok, image = video.retrieve()
                if not ok:
                    raise ValueError(f"Decode failed at frame {frame}")
                rgb = cv2.cvtColor(cv2.resize(image, (352, 198)), cv2.COLOR_BGR2RGB)
                objects = detector.infer(rgb)
                depth, patches = room.surfaces(rgb)
                samples.append(dict(frame=frame, objects=objects, patches=patches[:24],
                                    depth=base64.b64encode(depth).decode("ascii")))
            frame += 1
    finally:
        video.release()
    if frame < (1664 if name == "cat1" else 1):
        raise ValueError(f"Truncated clip {name}")
    return dict(version=1, clip=name, fps=fps, frames=frame, samples=samples)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", nargs="+", choices=CLIPS)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    detector = Detector()
    room = Room()
    for name in args.clip:
        trace = extract(name, detector, room)
        data = json.dumps(trace, allow_nan=False, separators=(",", ":")).encode()
        digest = hashlib.sha256(data).hexdigest()
        target = CACHE / f"{name}-{digest[:12]}.json"
        target.write_bytes(data)
        print(target.name, trace["frames"], len(trace["samples"]), digest, flush=True)
