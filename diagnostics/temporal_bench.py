"""Replay public stills and generated objects. No webcam or network access."""
import argparse
import hashlib
import json
import re
from urllib.request import ProxyHandler, Request, build_opener
from time import perf_counter

import cv2
import numpy as np

from companion.room import Room
from companion.temporal import ROOT, Temporal, fuse


def sample(name, digest):
    data = (ROOT / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(name)
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]


def sequences(count):
    portrait = sample("face.jpg", "a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e")
    hands = sample("hands.jpg", "4b5134daa4cb60465535239535f9f74c2842aba3aa5fd30bf04ef5678f93d87f")
    base = cv2.resize(portrait[:462], (352, 198))
    head = np.zeros(portrait.shape[:2], np.uint8)
    contour = [[277,163],[293,166],[299,104],[327,54],[372,28],[422,25],
               [465,42],[499,81],[513,159],[526,165],[521,209],[509,243],
               [497,244],[469,308],[428,345],[395,356],[350,338],[324,287],
               [310,241],[293,244],[278,202]]
    cv2.fillPoly(head, [np.int32(contour)], 1)
    head = cv2.resize(head[:462], (352, 198), interpolation=cv2.INTER_NEAREST)
    palm = cv2.resize(hands[:, 364:], (137, 147))
    visible = palm.min(axis=2) < 226
    for kind in ("head", "hand", "book"):
        for i in range(count):
            rgb = base.copy()
            mask = np.zeros_like(head)
            x = round(15 + 185 * (1-abs(2*i/(count-1)-1)))
            if kind == "head":
                mask = head
            elif kind == "hand":
                rgb[-147:, x:x+137][visible] = palm[visible]
                mask[-147:, x:x+137] = visible
            else:
                cv2.rectangle(rgb, (x,42), (x+92,177), (28,95,86), -1)
                cv2.rectangle(rgb, (x+5,46), (x+88,173), (208,181,110), 2)
                cv2.putText(rgb, "Field", (x+14,90), 0, .67, (242,226,174), 2)
                mask[42:178,x:x+93] = 1
            x0,y0,w,h = cv2.boundingRect(mask)
            box = (x0/352, y0/198, (x0+w)/352, (y0+h)/198)
            truth = cv2.resize(mask, (160,90), interpolation=cv2.INTER_NEAREST).astype(bool)
            yield kind, i, rgb, box, truth


def score(prediction, truth):
    # Compare in a band around the target so distant clutter is irrelevant.
    roi = cv2.dilate(truth.astype(np.uint8), np.ones((19,19), np.uint8)).astype(bool)
    pred = prediction & roi
    return (pred & truth).sum() / (pred | truth).sum()


def run(side, size, count, refresh, padding):
    cv2.setNumThreads(1)
    cpu = Room()
    model = Temporal(side, size)
    torch = model.torch
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    rows = {}
    for kind, i, rgb, box, truth in sequences(count):
        if i == 0:
            rows[kind] = []
            model.reset()
        if padding:
            l,t,r,b = box
            box = max(0,l-padding), max(0,t-padding), min(1,r+padding), min(1,b+padding)
        start = perf_counter()
        baseline = cpu.surfaces(rgb)[0]
        a = perf_counter()
        depth = model.depth(rgb)
        b = perf_counter()
        mask = model.segment(rgb, box if i % refresh == 0 else None, kind)
        combined = fuse(depth, mask)
        torch.cuda.synchronize()
        end = perf_counter()
        if i == 0:
            print(kind, "first pair ms", round((end-a)*1000, 1), flush=True)
        else:
            rows[kind].append([1000*(a-start), 1000*(b-a), 1000*(end-b), 1000*(end-a),
                               score(baseline>167, truth), score(depth>167, truth),
                               score(mask, truth), score(combined>167, truth),
                               ((combined<=167) & truth).sum()/truth.sum(),
                               ((combined>167) & ~truth & (cv2.dilate(truth.astype(np.uint8),
                                np.ones((19,19),np.uint8))>0)).sum()/truth.sum()])
    report = {"side":side, "size":size, "frames":count, "refresh":refresh, "padding":padding,
              "peak_MiB":round(torch.cuda.max_memory_allocated()/2**20),
              "reserved_MiB":round(torch.cuda.max_memory_reserved()/2**20)}
    for key, values in rows.items():
        data = np.array(values)
        report[key] = {"median_ms":np.median(data[:,:4], axis=0).round(2).tolist(),
                       "p95_pair_ms":round(np.percentile(data[:,3],95),2),
                       "mean_iou":data[:,4:8].mean(axis=0).round(4).tolist(),
                       "miss_spill":data[:,8:].mean(axis=0).round(4).tolist()}
    print(json.dumps(report, indent=2))


def service_trial(count):
    """Exercise the opt-in preview endpoint with the same public replay."""
    url = "http://127.0.0.1:8766"
    client = build_opener(ProxyHandler({}))
    with client.open(url, timeout=5) as res:
        page = res.read().decode()
    if 'name="temporal"' not in page:
        raise RuntimeError("Start the temporal preview first")
    token = re.search('name="capability" content="([^"]+)"', page)[1]
    for kind, i, rgb, box, truth in sequences(count):
        if i == 0:
            times, scores = [], []
        target = "object" if kind == "book" else kind
        headers = {
            "Origin": url, "Content-Type": "application/octet-stream",
            "X-Companion": token, "X-View": "trial-"+kind,
            "X-Prompt": target + "," + ",".join(map(str, box)),
            "X-Width": "352", "X-Height": "198",
        }
        req = Request(url+"/temporal", cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA).tobytes(), headers)
        start = perf_counter()
        with client.open(req, timeout=120) as res:
            data = res.read()
        if i:
            times.append(1000*(perf_counter()-start))
            scores.append(score(np.frombuffer(data, np.uint8, count=14400).reshape(90, 160)>167, truth))
        if i == count-1:
            print(kind, "warm median / p95 ms", np.percentile(times, [50, 95]).round(2),
                  "mean IoU", round(np.mean(scores), 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", type=int, choices=[512,1024], default=512)
    parser.add_argument("--size", type=int, default=196)
    parser.add_argument("--frames", type=int, default=41)
    parser.add_argument("--padding", type=float, default=0.)
    parser.add_argument("--refresh", type=int, default=10)
    parser.add_argument("--service", action="store_true")
    args = parser.parse_args()
    if args.frames < 2 or args.refresh < 1:
        parser.error("Use at least two frames and a positive prompt interval")
    if args.service:
        service_trial(args.frames)
    else:
        run(args.side, args.size, args.frames, args.refresh, args.padding)
