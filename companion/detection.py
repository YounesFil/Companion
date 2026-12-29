"""Optional local OpenCV Zoo YOLOX-S detections in normalized image coordinates."""
import hashlib
import os
import sys

import cv2
import numpy as np

from .articulation import ROOT, cuda_runtime

MODEL = ROOT / "detector/yolox.onnx"
DIGEST = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
SIDE = 640
LABELS = ("person bicycle car motorcycle airplane bus train truck boat traffic_light hydrant "
          "stop_sign meter bench bird cat dog horse sheep cow elephant bear zebra giraffe "
          "backpack umbrella handbag tie suitcase frisbee skis snowboard ball kite bat glove "
          "skateboard surfboard racket bottle glass cup fork knife spoon bowl banana apple "
          "sandwich orange broccoli carrot hot_dog pizza donut cake chair couch plant bed "
          "table toilet television laptop mouse remote keyboard phone microwave oven toaster "
          "sink refrigerator book clock vase scissors teddy hair_dryer toothbrush").split()


def anchors():
    rows = []
    for stride in (8, 16, 32):
        n = SIDE // stride
        y, x = np.indices((n, n))
        rows.append(np.stack((x.ravel(), y.ravel(), np.full(n*n, stride)), axis=1))
    return np.concatenate(rows).astype(np.float32)


GRID = anchors()


def decode(prediction, width, height, *, people=False):
    scores = prediction[:, 4] * prediction[:, 5:].max(axis=1)
    threshold = np.where(prediction[:, 5] == prediction[:, 5:].max(axis=1), .16, .4) if people else .4
    selected = (scores >= threshold) & np.isfinite(scores)
    if not selected.any():
        return []
    rows, grid, confidence = prediction[selected], GRID[selected], scores[selected]
    stride = grid[:, 2:3]
    centers = (rows[:, :2] + grid[:, :2]) * stride
    sizes = np.exp(np.clip(rows[:, 2:4], -8, 8)) * stride
    bounds = np.array([width, height])
    start = np.clip((centers - sizes/2)/bounds, 0, 1)
    end = np.clip((centers + sizes/2)/bounds, 0, 1)
    classes = rows[:, 5:].argmax(axis=1)
    objects = []
    for cls in np.unique(classes):
        if cls == 0 and not people:
            continue
        indices = np.flatnonzero(classes == cls)
        boxes = np.column_stack((start, end-start))[indices]
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), confidence[indices].tolist(),
                                .16 if cls == 0 else .4, .5)
        for i in indices[np.asarray(keep, dtype=int).ravel()]:
            if not np.all(end[i]-start[i] > .02):
                continue
            objects.append(dict(label=LABELS[cls], confidence=round(float(confidence[i]), 3),
                                left=float(start[i, 0]), top=float(start[i, 1]),
                                right=float(end[i, 0]), bottom=float(end[i, 1])))
    objects.sort(key=lambda p: -p["confidence"])
    return ([p for p in objects if p["label"] != "person"][:10]
            + [p for p in objects if p["label"] == "person"][:20])


def appearance(rgb, box):
    """Square-root colour histogram from the inner 60% of a detection."""
    h, w = rgb.shape[:2]
    x, y = box["left"], box["top"]
    dx, dy = box["right"] - x, box["bottom"] - y
    crop = rgb[int((y + .2*dy)*h):int((y + .8*dy)*h),
               int((x + .2*dx)*w):int((x + .8*dx)*w)]
    if crop.size < 48:
        return None
    hist = cv2.calcHist([crop], [0, 1, 2], None, [4, 4, 4], [0, 256]*3)
    return np.sqrt(hist.ravel() / hist.sum()).round(4).tolist()


class Detector:
    def __init__(self):
        if hashlib.sha256(MODEL.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Unexpected object detector weights")
        sys.path.insert(0, str(ROOT / "articulation"))
        lib = ROOT / "Lib/site-packages/torch/lib"
        self.dll_dir = os.add_dll_directory(str(lib))
        ort = cuda_runtime()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(MODEL), options, providers=[
            ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})])
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDA object detection unavailable")
        self.session.disable_fallback()
        self.input = self.session.get_inputs()[0].name

    def infer(self, rgb, *, people=False):
        h, w = rgb.shape[:2]
        scale = SIDE / max(h, w)
        w, h = round(w*scale), round(h*scale)
        padded = np.full((SIDE, SIDE, 3), 114, np.uint8)
        padded[:h, :w] = cv2.resize(rgb, (w, h))
        tensor = cv2.dnn.blobFromImage(padded)
        output = self.session.run(None, {self.input: tensor})[0]
        objects = decode(output[0], w, h, people=people)
        for box in objects:
            box["appearance"] = appearance(rgb, box)
        return objects
