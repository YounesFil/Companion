"""Run the complete hybrid browser pipeline on continuous video."""
import argparse
import json
from pathlib import Path

import cv2

from tests.video_replay import CLIPS, WEB, run, server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--reference", type=Path, help="Compatible baseline diagnostics/web folder")
    parser.add_argument("--current-first", action="store_true", help="Reverse the alternating run order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=15.5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scene-depth", action="store_true")
    parser.add_argument("--grid", action="store_true", help="Collect registered depth samples for offline scoring")
    mode.add_argument("--revisit", action="store_true", help="Enable short-lived surface re-identification")
    mode.add_argument("--surfaces", action="store_true", help="Evaluate the geometric surface detector")
    parser.add_argument("--contacts", action="store_true", help="Log support proposals and landing state")
    args = parser.parse_args()
    grid = "&grid=1" if args.grid else ""
    if not 1 <= args.seconds <= 30:
        parser.error("Use 1 to 30 seconds")
    if args.contacts:
        if args.grid:
            parser.error("Select one data layout per run")
        grid = "&contacts=1"
    args.videos = [path.resolve(strict=True) for path in args.videos]
    args.output.mkdir(parents=True, exist_ok=False)
    versions = [("current", WEB)]
    if args.reference:
        versions.insert(0, ("reference", args.reference))
    if args.current_first:
        versions.reverse()
    for index, path in enumerate(args.videos):
        cap = cv2.VideoCapture(str(path))
        if cap.get(5) <= 0 or cap.get(7) / cap.get(5) < args.seconds + .2:
            parser.error(f"Missing or short source: {path}")
        cap.release()
        CLIPS[f"source-{index}"] = path
    cv2.setNumThreads(1)
    with server(0, False, False, hybrid=True, scene_depth=args.scene_depth, revisit=args.revisit,
                surfaces=args.surfaces) as host:
        host.profile = True
        ready = host.prepare()
        print(ready, flush=True)
        if not all(ready.values()):
            raise RuntimeError("Incomplete hybrid setup")
        for i, path in enumerate(args.videos):
            CLIPS["evaluation"] = path
            for mode, host.source in versions[::1 if i % 2 == 0 else -1]:
                host.frames = []
                run(host, f"evaluation&lane=full&end={args.seconds}{grid}", timeout=100)
                if host.metrics["errors"] or not host.frames:
                    raise RuntimeError("Invalid replay")
                output = args.output / f"{i}-{path.stem}-{mode}.json"
                output.write_text(json.dumps({"metrics": host.metrics, "frames": host.frames}))
                print(output, len(host.frames), flush=True)


if __name__ == "__main__":
    main()
