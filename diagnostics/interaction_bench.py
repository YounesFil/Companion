"""Offline regression and reasoning checks using the public temporal fixtures."""
import time

import cv2
import numpy as np

from companion.articulation import HandRegressor
from companion.reviewer import Reviewer
from diagnostics.temporal_bench import sample, sequences


def hands():
    dorsal = sample("hands.jpg", "4b5134daa4cb60465535239535f9f74c2842aba3aa5fd30bf04ef5678f93d87f")
    victory = sample("articulation/victory.jpg",
                     "84cb8853e3df614e0cb5c93a25e3e2f38ea5e4f92fd428ee7d867ed3479d5764")
    model = HandRegressor()
    try:
        print(model.session.get_providers())
        for name, image in (("dorsal", dorsal[:, 360:]), ("victory", victory)):
            for margin in (0, 30, 75, 110):
                padded = cv2.copyMakeBorder(image, margin, margin, margin+11, margin+11,
                                            cv2.BORDER_CONSTANT, value=(255,255,255))
                crop = cv2.resize(padded, (224,224))
                times = []
                for _ in range(31):
                    start = time.perf_counter()
                    result = model.infer(crop)
                    times.append(1000*(time.perf_counter()-start))
                p = np.asarray(result["joints"])
                n = np.cross(p[5]-p[17], p[9]-p[0])
                normal = n / np.linalg.norm(n) * (1 if result["right"] > .5 else -1)
                print(name, margin, "warm median/p95 ms", np.percentile(times[1:], [50,95]).round(2),
                      "confidence", round(result["confidence"],3), "normal", normal.round(2))
    finally:
        model.close()


def reasoning():
    frames = [rgb for kind, _, rgb, _, _ in sequences(9) if kind == "hand"]
    model = Reviewer()
    try:
        deadline = time.monotonic()+90
        while not model.ready():
            if time.monotonic() > deadline:
                raise TimeoutError("Reviewer unavailable")
            time.sleep(.4)
        for measured in (False, True):
            for ids in [(2,), (0,1,2), (4,3,2), (2,2,2), (0,2,4), (4,2,0)]:
                if measured and len(ids) == 1:
                    continue
                positions = ()
                if measured:
                    # Known fixture centers isolate the language model from detection errors.
                    xs = [round(100*(15+185*(1-abs(2*i/8-1))+68)/352) for i in ids]
                    positions = tuple(v for x in xs for v in (x,65))
                start = time.perf_counter()
                out = model.review(frames[ids[-1]], "flying", tuple(frames[i] for i in ids[:-1]), positions)
                print(ids, measured, out["motion"], out["activity"], round(time.perf_counter()-start, 3))
    finally:
        model.close()


if __name__ == "__main__":
    hands()
    reasoning()
