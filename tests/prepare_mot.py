"""Encode the initial 16 seconds of a MOT17 training sequence for Chrome."""
import argparse
from configparser import ConfigParser
from pathlib import Path

import cv2


def encode(folder, output):
    config = ConfigParser()
    with (folder / "seqinfo.ini").open() as source:
        config.read_file(source)
    info = config["Sequence"]
    fps = info.getint("frameRate")
    width, height = info.getint("imWidth"), info.getint("imHeight")
    size = (round(540 * width / height), 540)
    if output.exists():
        raise FileExistsError(output)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("Cannot start VP8 encoder")
    try:
        for index in range(1, 16 * fps + 1):
            path = folder / info["imDir"] / f"{index:06d}{info['imExt']}"
            frame = cv2.imread(str(path))
            if frame is None or frame.shape[:2] != (height, width):
                raise ValueError(f"Missing or invalid frame {path}")
            writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    finally:
        writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    encode(args.sequence, args.output)
