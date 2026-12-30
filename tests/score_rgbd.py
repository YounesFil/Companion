"""Compare browser depth at common video timestamps against registered RGB-D."""
import argparse
import json
from pathlib import Path

import numpy as np


def read_run(rows, shape):
    codes = np.zeros(shape, dtype=float)
    scene = None
    for row in rows:
        if len(row) < 15:
            continue
        index = round(row[1] * .03)
        if not 0 <= index < len(codes):
            raise ValueError("Presentation time outside reference")
        if scene is not None and row[12] != scene:
            raise ValueError("Range convention changed during playback")
        scene = row[12]
        codes[index] = np.asarray(row[13]).reshape(9, 12)
    if scene is None:
        raise ValueError("No depth samples. Run visit_bench with --grid.")
    shift = (codes - 143) / 185
    if not scene:
        shift = np.clip(shift, -.28, .42)
    return codes, 1 / (1 + shift), scene


def pairs(reference, estimate, codes, valid, a, b):
    keep = valid[a] & valid[b]
    if not keep.any():
        return {"pairs": 0}
    truth = np.log(reference[a][keep] / reference[b][keep])
    prediction = np.log(estimate[a][keep] / estimate[b][keep])
    separated = np.abs(truth) > np.log(1.25)
    stable = np.abs(truth) < np.log(1.03)
    error = np.abs(truth - prediction)
    correct = prediction * truth > 0
    margin = np.abs(codes[a][keep] - codes[b][keep])
    return dict(pairs=len(truth), error=float(error.mean()),
                stable=int(stable.sum()), stable_error=float(error[stable].mean()) if stable.any() else None,
                change_error=float(error[separated].mean()) if separated.any() else None,
                separated=int(separated.sum()), ordered=int((correct & separated).sum()),
                resolved=int((correct & separated & (margin >= 24)).sum()))


def compare(reference, runs):
    valid = reference > 0
    for codes, _, _ in runs:
        valid &= codes > 0
    for codes, estimate, scene in runs:
        boundary = (codes == 1) | (codes == 255)
        yield dict(scene=scene, boundary=float(boundary[valid].mean()) if valid.any() else None,
                   frames=int((codes > 0).any(axis=(1, 2)).sum()),
                   spatial=pairs(reference, estimate, codes, valid, np.s_[:, :, :6], np.s_[:, :, 6:]),
                   temporal=pairs(reference, estimate, codes, valid, np.s_[:-30], np.s_[30:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    reference = np.load(args.labels).astype(float)
    runs = [read_run(json.loads(path.read_text())["frames"], reference.shape) for path in args.runs]
    for path, result in zip(args.runs, compare(reference, runs)):
        print(path, json.dumps(result))


if __name__ == "__main__":
    main()
