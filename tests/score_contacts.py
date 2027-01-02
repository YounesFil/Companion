"""Check logged rigid contact against depth and pose excluded from playback."""
import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np

from tests.revisit_bench import transform


def support(depth, pose, x, y):
    """Return a world point, False for a conflicting fit, or None for no evidence."""
    if not np.isfinite(pose).all():
        return None
    h, w = depth.shape
    u, v = round(x*w), round(y*h)
    if not 7 <= u < w-7 or not 3 <= v < h-3:
        return None
    yy, xx = np.mgrid[v-3:v+4, u-7:u+8]
    z = depth[yy, xx] / 5000
    valid = z > 0
    if not valid[3, 7] or valid.mean() < .75:
        return None
    rotation, translation = transform(pose)
    xyz = np.stack(((2*xx-319.5)*z/525, (2*yy-239.5)*z/525, z), axis=-1)
    points = xyz[valid] @ rotation.T + translation
    center = xyz[3, 7] @ rotation.T + translation
    offset = points - points.mean(axis=0)
    normal = np.linalg.eigh(offset.T @ offset)[1][:, 0]
    if abs(normal[2]) < np.cos(np.deg2rad(25)) or np.percentile(abs(offset @ normal), 90) > .015:
        return False
    if abs((center - points.mean(axis=0)) @ normal) > .015:
        return False
    return center


def opportunities(depths, poses, count):
    """Sample horizontal patches independently of the controller's choices."""
    evaluated = available = 0
    for i in range(0, count, 6):
        if not np.isfinite(poses[i]).all():
            continue
        evaluated += 1
        for y in np.arange(.4, .91, .05):
            found = False
            for x in np.arange(.125, .9, .075):
                if isinstance(support(depths[i], poses[i], x, y), np.ndarray):
                    found = True
                    break
            if found:
                available += 1
                break
    return dict(sampled=evaluated, horizontal=available)


def score(rows, depths, poses):
    # A slow camera can cause several draws per decoded frame.
    frames = {}
    releases = {}
    previous = None
    for row in rows:
        if len(row) not in (19, 20, 21):
            raise ValueError("Use visit_bench --contacts")
        if len(row) >= 20 and previous and previous[12] == "desk" and row[12] != "desk":
            releases[previous[18]] = row[19]
        previous = row
        frames[round(row[1] * .03)] = row
    # Measure choice churn at draw rate, including switches within a video frame.
    def identity(row):
        return row[14] if row[13] == "desk" else None

    spans = []
    for site, group in groupby(rows, identity):
        if site is not None:
            segment = list(group)
            spans.append(segment[-1][1] - segment[0][1])
    events = []
    targets = []
    concurrent = near = 0
    prior = None
    for i, row in sorted(frames.items()):
        if len(row) == 21 and row[20] is not None:
            x, y = row[20]
            targets.append(support(depths[i], poses[i], x/10000, y/10000))
            if row[11] is not None:
                concurrent += 1
            elif abs(row[8]-x) < 180 and abs(row[9]-y) < 190:
                # Screen proximity alone omits range, speed and clearance.
                near += 1
        if row[12] != "desk":
            prior = None
            continue
        if prior is None or i-prior > 3 or row[18] != events[-1][-1][1][18]:
            events.append([])
        events[-1].append((i, row, support(depths[i], poses[i], row[8]/10000, row[9]/10000)))
        prior = i

    holds, sites, details = 0, [], []
    for event in events:
        samples = [p for _, _, p in event if isinstance(p, np.ndarray)]
        start, end = event[0][0], event[-1][0]
        item = dict(start=round(start/30, 2), span=round((end-start)/30, 2), frames=len(event),
                    supported=len(samples), unknown=sum(p is None for _, _, p in event))
        item["onset_supported"] = isinstance(event[0][2], np.ndarray)
        item["end_supported"] = isinstance(event[-1][2], np.ndarray)
        if event[0][1][18] in releases:
            item["release"] = releases[event[0][1][18]]
        if samples:
            center = np.median(samples, axis=0)
            drift = np.percentile(np.linalg.norm(np.array(samples)-center, axis=1), 90)
            item.update(radius_cm=round(float(drift)*100, 1), height_m=round(float(center[2]), 2))
            if end-start >= 15 and len(samples) >= .7*len(event) and drift <= .06:
                holds += 1
                if all(np.linalg.norm(center-old) >= .15 for old in sites):
                    sites.append(center)
        details.append(item)
    return dict(frames=len(frames), candidates=sum(row[15] > 0 for row in frames.values()),
                site_runs=len(spans), sustained_runs=sum(span >= 500 for span in spans),
                selected=sum(row[13] == "desk" for row in frames.values()),
                targets=len(targets), supported_targets=sum(isinstance(p, np.ndarray) for p in targets),
                concurrent_targets=concurrent, near_without_pursuit=near,
                unknown_targets=sum(p is None for p in targets),
                contacts=sum(len(event) for event in events), holds=holds, locations=len(sites), events=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    depths = np.load(args.data / "depth.npy", mmap_mode="r")
    poses = np.load(args.data / "poses.npy")
    last_frame = len(poses) - 1
    for path in args.runs:
        run = json.loads(path.read_text())
        print(path, json.dumps(score(run["frames"], depths, poses)))
        last_frame = min(last_frame, round(run["frames"][-1][1] * .03))
    print("reference", json.dumps(opportunities(depths, poses, last_frame + 1)))


if __name__ == "__main__":
    main()
