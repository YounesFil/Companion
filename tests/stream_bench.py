"""Synchronous, causal geometry measurements using only local public clips."""
import argparse
from time import perf_counter

import cv2
import numpy as np

from companion.world import World, project, square_pixels, unproject
from companion.stream_geometry import Geometry
from tests.video_replay import CLIPS


def frames(name, rate):
    video = cv2.VideoCapture(str(CLIPS[name]))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not fps:
            raise ValueError(name)
        i, due = 0, 0
        while video.grab():
            if i >= due:
                ok, frame = video.retrieve()
                if not ok:
                    break
                yield i/fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                due += fps/rate
            i += 1
    finally:
        video.release()


def profile(model, name, width, rate, limit):
    model.reset()
    model.width = width
    cuda = model.torch.cuda
    cuda.reset_peak_memory_stats()
    times, errors, still, corrected, tracks = [], [], [], [], []
    scene = World()
    accepted = []
    last = None
    for i, (stamp, rgb) in enumerate(frames(name, rate)):
        start = perf_counter()
        z, conf, pose, k = model.infer(rgb)
        times.append(1000*(perf_counter()-start))
        if not all(np.isfinite(a).all() for a in (z, conf, pose, k)) or z.min() <= 0:
            raise ValueError("Invalid geometry")
        image = cv2.cvtColor(cv2.resize(rgb, z.shape[::-1]), cv2.COLOR_RGB2GRAY)
        camera_k = square_pixels(k, image.shape, rgb.shape[1]/rgb.shape[0])
        scene.update(image, z, conf, pose, camera_k)
        tracks.append(int((scene.age>=5).sum()))
        if last is not None:
            prev, points, world, refined = last
            current, ok, _ = cv2.calcOpticalFlowPyrLK(prev, image, points, None)
            back, valid, _ = cv2.calcOpticalFlowPyrLK(image, prev, current, None)
            use = (ok & valid).ravel().astype(bool) & (np.linalg.norm(back-points, axis=1)<1)
            projected = (world @ pose[:, :3].T + pose[:, 3]) @ k.T
            use &= projected[:, 2] > 0
            uv = projected[:, :2]/projected[:, 2:]
            scale = 720/z.shape[0]
            hybrid, _ = project(refined,camera_k,scene.pose)
            residual = np.linalg.norm(hybrid[use]-current[use], axis=1)*scale
            corrected.extend(residual)
            if scene.trusted:
                accepted.extend(residual)
            errors.extend(np.linalg.norm(uv[use]-current[use], axis=1)*scale)
            still.extend(np.linalg.norm(points[use]-current[use], axis=1)*scale)
        # Keep evaluation features away from landmarks used by the pose solver.
        mask = np.ones_like(image)
        for u, v in np.rint(scene.uv).astype(int):
            cv2.circle(mask, (u, v), 4, 0, -1)
        points = cv2.goodFeaturesToTrack(image, 120, .02, 7, mask=mask)
        last = None
        if points is not None:
            points = points[:, 0]
            u, v = points.astype(int).T
            camera = (np.c_[points, np.ones(len(points))] @ np.linalg.inv(k).T)*z[v,u,None]
            last = image, points, (camera-pose[:, 3]) @ pose[:, :3], unproject(points,z,camera_k,scene.pose)
        if i+1 == limit:
            break
    def summary(values):
        return np.percentile(values,[50,95]).round(2).tolist() if values else []
    print(name, z.shape, len(times), "first", round(times[0]), "ms", summary(times[3:]),
          "peak MiB", round(cuda.max_memory_allocated()/2**20),
          "cache", model.keys[0][0].shape[2], model.camera[0][0].shape[2],
          "tracks", len(errors), "model px", summary(errors), "fixed px", summary(still), "aligned", summary(corrected),
          "accepted tracks", len(accepted), "accepted px", summary(accepted), "mature", np.median(tracks), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, nargs="+", default=[294])
    parser.add_argument("--rate", type=float, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("clips", nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    start = perf_counter()
    engine = Geometry()
    print("setup", round(perf_counter()-start, 2), flush=True)
    for size in args.width:
        for clip in args.clips:
            profile(engine, clip, size, args.rate, args.limit)
