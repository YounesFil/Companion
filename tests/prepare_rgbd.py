"""Prepare RGB-only playback and separate timestamp-matched TUM depth labels."""
import argparse
from bisect import bisect_right
from pathlib import Path
import tarfile

import cv2
import numpy as np


def prepare(archive, output, seconds, surfaces=False):
    # Read regular PNG members only. Do not unpack archive paths onto disk.
    streams = {"rgb": {}, "depth": {}}
    poses = None
    with tarfile.open(archive, "r|gz") as source:
        for item in source:
            path = Path(item.name)
            if surfaces and item.isfile() and path.name == "groundtruth.txt":
                poses = np.loadtxt(source.extractfile(item))
            name = path.parent.name
            if item.isfile() and name in streams and path.suffix == ".png":
                streams[name][float(path.stem)] = source.extractfile(item).read()
    rgb, depth = sorted(streams["rgb"]), sorted(streams["depth"])
    if surfaces and poses is None:
        raise ValueError("Camera poses required for surface scoring")
    output.mkdir(parents=True, exist_ok=False)
    video = cv2.VideoWriter(str(output / "input.webm"), cv2.VideoWriter_fourcc(*"VP80"), 30, (640, 480))
    if not video.isOpened():
        raise RuntimeError("VP8 encoder unavailable")
    labels = []
    if surfaces:
        raw = np.lib.format.open_memmap(output / "depth.npy", mode="w+", dtype=np.uint16,
                                        shape=(round(seconds * 30), 240, 320))
        cameras = np.full((len(raw), 7), np.nan)
    try:
        for frame in range(round(seconds * 30)):
            now = rgb[0] + frame / 30
            if now > rgb[-1]:
                break
            stamp = rgb[bisect_right(rgb, now) - 1]
            nearest = min(depth, key=lambda t: abs(t - stamp))
            pixels = cv2.imdecode(np.frombuffer(streams["rgb"][stamp], np.uint8), cv2.IMREAD_COLOR)
            if pixels.shape != (480, 640, 3):
                raise ValueError("Expected registered 640 by 480 frames")
            video.write(pixels)
            grid = np.zeros((9, 12), dtype=np.uint16)
            if abs(nearest - stamp) <= .020:
                z = cv2.imdecode(np.frombuffer(streams["depth"][nearest], np.uint8), cv2.IMREAD_UNCHANGED)
                if z.shape != (480, 640) or z.dtype != np.uint16:
                    raise ValueError("Expected 16-bit registered depth")
                y = ((np.arange(9) + .5) * 480 / 9).astype(int)
                x = ((np.arange(12) + .5) * 640 / 12).astype(int)
                grid = z[np.ix_(y, x)]
                if surfaces:
                    pose = poses[np.argmin(abs(poses[:, 0] - stamp))]
                    if abs(pose[0] - stamp) <= .020:
                        raw[frame] = z[::2, ::2]
                        cameras[frame] = pose[1:]
            labels.append(grid)
    finally:
        video.release()
    if surfaces:
        raw.flush()
        np.save(output / "poses.npy", cameras)
    np.save(output / "reference.npy", labels)
    print(output, len(labels), "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=18)
    parser.add_argument("--surfaces", action="store_true", help="Save separate depth and camera pose labels")
    args = parser.parse_args()
    prepare(args.archive, args.output, args.seconds, args.surfaces)
