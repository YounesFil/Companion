"""Causal RGB-only site retrieval with independent TUM pose and depth labels."""
import argparse
from pathlib import Path
import tarfile
from time import perf_counter

import cv2
import numpy as np

from companion.stream_geometry import Geometry
from companion.world import square_pixels


def samples(archive):
    streams = {"rgb": {}, "depth": {}}
    poses = None
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            if not item.isfile():
                continue
            path = Path(item.name)
            if path.name == "groundtruth.txt":
                poses = np.loadtxt(tar.extractfile(item))
            if path.suffix == ".png" and path.parent.name in streams:
                streams[path.parent.name][float(path.stem)] = tar.extractfile(item).read()
    if poses is None:
        raise ValueError("Missing motion capture poses")
    depths = np.array(sorted(streams["depth"]))
    for stamp in sorted(streams["rgb"])[::6]:
        depth_time = depths[np.argmin(abs(depths - stamp))]
        pose = poses[np.argmin(abs(poses[:, 0] - stamp))]
        if max(abs(depth_time - stamp), abs(pose[0] - stamp)) > .02:
            continue
        def decode(kind, time):
            data = np.frombuffer(streams[kind][time], np.uint8)
            return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        yield stamp, decode("rgb", stamp)[:, :, ::-1].copy(), decode("depth", depth_time), pose[1:]


def prepare(archive, output, model):
    model.reset()
    rows = []
    for stamp, rgb, label, pose in samples(archive):
        z, _, _, k = model.infer(rgb)
        image = cv2.cvtColor(cv2.resize(rgb, z.shape[::-1]), cv2.COLOR_RGB2GRAY)
        rows.append((stamp, image, z, square_pixels(k, z.shape, 4/3), label, pose))
    if not rows:
        raise ValueError("No registered samples")
    np.savez(output, **dict(zip(("time", "gray", "z", "k", "label", "pose"), map(np.stack, zip(*rows)))))
    print(output, len(rows), "frames", rows[-1][0] - rows[0][0], "seconds", flush=True)


def transform(pose):
    x, y, z, w = pose[3:]
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * skew + skew @ skew), pose[:3]


def reference(pixel, source, target, scale):
    # TUM registered depth in 1/5000 m, default RGB-D intrinsics.
    position = pixel * scale
    u, v = np.rint(position).astype(int)
    depth, pose = source
    z = depth[v, u] / 5000
    if z <= 0:
        return None, "unknown"
    principal = np.array([319.5, 239.5])
    rotation, translation = transform(pose)
    point = rotation @ (np.r_[(position - principal) / 525, 1] * z) + translation
    depth, pose = target
    rotation, translation = transform(pose)
    x, y, z = rotation.T @ (point - translation)
    if z <= 0:
        return None, "outside"
    projected = principal + 525 * np.array([x, y]) / z
    u, v = np.rint(projected).astype(int)
    if not (0 <= u < 640 and 0 <= v < 480):
        return None, "outside"
    observed = depth[v, u] / 5000
    if observed <= 0:
        return None, "unknown"
    if abs(observed - z) > .10 * z:
        return None, "changed"
    if abs(observed - z) > .04 * z:
        return None, "unknown"
    return projected / scale, "consistent"


def evaluate(cache):
    from collections import Counter
    from companion.revisit import SiteFrame, View
    from companion.surfaces import SurfaceMap
    from companion.world import follow

    cv2.setRNGSeed(19)
    with np.load(cache) as data:
        time, images, depths, intrinsics, labels, poses = (
            data[key] for key in ("time", "gray", "z", "k", "label", "pose"))
    scale = np.array([640, 480]) / images.shape[:0:-1]
    counts = Counter()
    times, errors = [], []
    planes = []
    for z, k in zip(depths, intrinsics):
        surface = SurfaceMap()
        surface.add(z, np.ones_like(z), k, np.eye(3, 4))
        planes.append(surface)

    views, extraction = [], []
    for gray, k, surface in zip(images, intrinsics, planes):
        start = perf_counter()
        views.append(View.observe(gray, k, surface.frames[-1]))
        extraction.append(1000 * (perf_counter() - start))

    def pin(index, uv):
        return planes[index].intersect(uv, images[index].shape, intrinsics[index], np.eye(3, 4))

    for i in range(0, len(time), 5):
        gray = images[i]
        for u, v in ((.25, .4), (.5, .4), (.75, .4), (.25, .7), (.5, .7), (.75, .7)):
            center = np.array([u, v]) * gray.shape[::-1]
            point = pin(i, (u, v))
            saved = SiteFrame(views[i], center, point[0]) if views[i] and point is not None else None
            for delay in (1, 2, 4):
                j = np.argmin(abs(time - time[i] - delay))
                if abs(time[j] - time[i] - delay) > .15:
                    continue
                tracked, valid = follow(gray, images[j], center[None].astype(np.float32))
                start = perf_counter()
                result = None
                if saved and views[j]:
                    match = saved.retrieve(views[j])
                    if match is not None:
                        pixel, expected_z = match
                        anchor = pin(j, pixel / gray.shape[::-1])
                        if anchor is not None and abs(anchor[0, 2] / expected_z - 1) < .06:
                            result = pixel
                times.append(1000 * (perf_counter() - start))
                expected, kind = reference(center, (labels[i], poses[i]), (labels[j], poses[j]), scale)
                counts[kind] += 1
                if valid[0]:
                    counts["flow_" + kind] += 1
                    if expected is not None and np.linalg.norm(tracked[0] - expected) <= 3:
                        counts["flow_hit"] += 1
                if saved:
                    counts["source_" + kind] += 1
                    if valid[0] and pin(j, tracked[0] / gray.shape[::-1]) is not None:
                        counts["planar_flow_" + kind] += 1
                        if expected is not None and np.linalg.norm(tracked[0] - expected) <= 3:
                            counts["planar_flow_hit"] += 1
                if result is not None:
                    counts["returned_" + kind] += 1
                if expected is None:
                    continue
                counts["frozen_hit"] += int(np.linalg.norm(center - expected) <= 3)
                if result is not None:
                    error = np.linalg.norm(result - expected)
                    errors.append(error)
                    counts["hit"] += int(error <= 3)
                    counts["moved_hit"] += int(error <= 3 and np.linalg.norm(center - expected) > 3)
    print(cache.name, dict(counts), "extract95_ms", round(np.percentile(extraction, 95), 2),
          "query95_ms", round(np.percentile(times, 95), 2),
          "median_px", round(np.median(errors), 2) if errors else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--prepare", type=Path, help="Create local caches containing public images and labels")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.prepare:
        args.prepare.mkdir(exist_ok=True)
        model = Geometry(width=224)
        for archive in args.files:
            output = args.prepare / (archive.stem + ".npz")
            if output.exists():
                raise FileExistsError(output)
            prepare(archive, output, model)
    else:
        for cache in args.files:
            evaluate(cache)


if __name__ == "__main__":
    main()
