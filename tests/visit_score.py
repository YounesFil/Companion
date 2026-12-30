"""Score person pursuits against MOTChallenge labels after inference."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


def evidence_ms(rows):
    """Integrate the observation flags from profile_replay.js in source time."""
    names = ("pose", "pose_wrist", "hand_landmarks", "detector", "person_box",
             "person_interest", "wrist_alert", "person_pursuit")
    totals = dict.fromkeys(names, 0)
    for a, b in zip(rows, rows[1:]):
        if len(a) < 11:
            return None
        elapsed = b[1] - a[1]
        if not 0 < elapsed <= 150 or not 0 <= b[0] - a[0] <= 150:
            continue
        for index, name in enumerate(names):
            if a[10] & (1 << index):
                totals[name] += elapsed
    return totals


def annotations(path, width, height):
    boxes = defaultdict(list)
    with path.open(newline="") as source:
        for row in csv.reader(source):
            n, identity, x, y, w, h, valid, kind, visibility = map(float, row[:9])
            if valid and kind == 1:
                eligible = visibility >= .5 and h / height >= 1 / 12
                boxes[int(n)].append((int(identity) if eligible else None, x / width, y / height, w / width, h / height))
    return boxes


def assess(rows, boxes, fps):
    """Use the first draw of a moving task as its identity reference.

    Overlapping possible owners are ambiguous. No credit is interpolated
    through a missing measurement, paused presentation or long draw gap.
    """
    owners, held, rewarded = {}, set(), set()
    reasons = Counter()
    last = last_draw = start = previous = None
    longest = 0
    for draw, media, task, u, v, age, near, credit, *_ in rows:
        if task is None:
            previous = None
            continue
        if credit:
            rewarded.add(task)
        frame = round(media * fps / 1000) + 1
        matches = []
        if u is not None and age is not None and 0 <= age < 200:
            matches = [key for key, x, y, w, h in boxes.get(frame, ())
                       if x <= u / 10000 <= x + w and y - .05*h <= v / 10000 <= y + .35*h]
        eligible = [key for key in matches if key is not None]
        owner = eligible[0] if len(eligible) == 1 else None
        owners.setdefault(task, owner)
        if u is None or age is None:
            reason = "absent"
        elif not 0 <= age < 200:
            reason = "stale"
        elif len(eligible) > 1:
            reason = "ambiguous"
        elif not matches:
            reason = "outside"
        elif not eligible:
            reason = "excluded"
        elif owners[task] is None:
            reason = "unknown_start"
        elif owners[task] != owner:
            reason = "changed"
        else:
            reason = "aligned" if near else "travelling"
        reasons[reason] += 1
        if reason != "aligned":
            previous = None
            continue
        if (previous != task or not 0 <= media - last <= 150
                or not 0 <= draw - last_draw <= 150):
            start = media
        last, last_draw, previous = media, draw, task
        longest = max(longest, media - start)
        if media - start >= 500:
            held.add(task)
    return dict(attempts=len(owners), holds=len(held), longest_ms=longest, evidence_ms=evidence_ms(rows),
                credited=len(rewarded), unverified=len(rewarded - held), draws=dict(reasons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    args = parser.parse_args()
    if min(args.width, args.height, args.fps) <= 0:
        parser.error("Dimensions and frame rate must be positive")
    reference = annotations(args.labels, args.width, args.height)
    for path in args.runs:
        results = json.loads(path.read_text())
        print(path.name, json.dumps(assess(results["frames"], reference, args.fps)))
