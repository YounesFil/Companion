"""Compare delayed camera registration with measured static surface motion."""
import argparse
import base64
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from tests.revisit_bench import transform
from tests.score_contacts import support

MATCH = """
import {CameraPath, footprintShift} from './diagnostics/web/spatial.js';
import readline from 'node:readline';
const path=new CameraPath(), history=[];
for await (const line of readline.createInterface({input:process.stdin})) {
  const [i,frame,points]=JSON.parse(line);
  const b=Buffer.from(frame,'base64');
  path.push(b,i/30);
  history.push(b);
  if(history.length<=6) continue;
  const a=history.shift(), shift=path.between(a,b);
  console.log(JSON.stringify(points.map(p=>[shift,footprintShift(a,b,p,shift)])));
}
"""


def benchmark(folder):
    depth = np.load(folder / "depth.npy", mmap_mode="r")
    poses = np.load(folder / "poses.npy")
    video = cv2.VideoCapture(str(folder / "input.webm"))
    inputs, labels = [], []
    try:
        for i in range(min(len(poses), 525)):
            ok, frame = video.read()
            if not ok:
                break
            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            data = base64.b64encode(cv2.cvtColor(small, cv2.COLOR_BGR2RGBA)).decode()
            points = []
            if i >= 6 and i % 6 == 0 and np.isfinite(poses[i]).all():
                rot, t = transform(poses[i])
                for y in np.arange(.45, .91, .075):
                    for x in np.arange(.15, .9, .1):
                        p = support(depth[i-6], poses[i-6], x, y)
                        if not isinstance(p, np.ndarray):
                            continue
                        a, b, z = rot.T @ (p-t)
                        if z <= 0:
                            continue
                        u, v = 525*a/z+319.5, 525*b/z+239.5
                        if not (2 <= u < 637 and 2 <= v < 477):
                            continue
                        if abs(depth[i, round(v/2), round(u/2)]/5000-z) > .03:
                            continue
                        start = np.rint([320*x, 240*y])*2
                        points.append(dict(x=start[0]/640, y=start[1]/480))
                        labels.append(np.array([u,v])-start)
            inputs.append(json.dumps([i, data, points]))
    finally:
        video.release()
    output = subprocess.run(["node", "--input-type=module", "-e", MATCH],
                            input="\n".join(inputs), capture_output=True, check=True,
                            text=True, cwd=Path(__file__).resolve().parents[1])
    errors = []
    for line in output.stdout.splitlines():
        for global_flow, local in json.loads(line):
            target = labels[len(errors)]

            def error(flow):
                delta = [flow["x"]*640, flow["y"]*480] if flow else [0, 0]
                return np.linalg.norm(target-delta)
            errors.append([error(global_flow), error(local or global_flow), local is not None])
    if not errors or len(errors) != len(labels):
        raise ValueError("Missing registration data")
    data = np.array(errors)
    print(folder.name, len(errors), int(data[:, 2].sum()), "median and p90 px, global / local",
          np.percentile(data[:, :2], [50, 90], axis=0).round(2).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    for folder in parser.parse_args().directories:
        benchmark(folder)
