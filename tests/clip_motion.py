"""Describe public benchmarks without retaining decoded frames or features."""
import cv2
import numpy as np

from tests.video_replay import CLIPS


def motion(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    prev = None
    shifts, levels = [], []
    try:
        index = 0
        while cap.grab():
            index += 1
            if index % max(1, round(fps / 10)):
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            image = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
            levels.append(image.mean())
            if prev is not None:
                points = cv2.goodFeaturesToTrack(prev, 150, .01, 8)
                if points is not None:
                    moved, valid, _ = cv2.calcOpticalFlowPyrLK(prev, image, points, None)
                    delta = (moved - points)[valid.ravel() == 1, 0]
                    if len(delta) > 10:
                        shifts.append(np.linalg.norm(np.median(delta, axis=0)))
            prev = image
    finally:
        cap.release()
    return round(index / fps, 2), round(float(np.ptp(levels)), 1), round(float(np.percentile(shifts, 95)), 2)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for name, path in CLIPS.items():
        print(name, *motion(path))
