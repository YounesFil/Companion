"""Validate a short-lived menu of physical tracks for the offline reviewer."""

import json

from .detection import LABELS

KINDS = set(LABELS) | {"computer", "window", "pillow", "lamp", "animal", "unknown", "hand", "company", "movement", "object", "detail"}
OUTCOMES = {"new", "observed", "satisfied", "lost", "blocked", "timeout", "interrupted", "yielded", "rest",
            "manual", "caution", "energy", "occupied"}


def parse_options(raw):
    """No user text, persistent IDs or model-generated instructions cross this boundary."""
    if not raw:
        return []
    if len(raw) > 768:
        raise ValueError("Oversized observation")
    data = json.loads(raw)
    if not isinstance(data, list) or len(data) > 6:
        raise ValueError("Invalid tracks")
    for row in data:
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError("Invalid observation")
        kind, x, y, age, motion, outcome = row
        if (not isinstance(kind, str) or kind not in KINDS or
                not isinstance(outcome, str) or outcome not in OUTCOMES or
                not all(type(n) is int and 0 <= n <= 100 for n in (x, y, age, motion))):
            raise ValueError("Invalid evidence")
    return data


def parse_drives(raw):
    if not raw:
        return ()
    values = json.loads(raw)
    if not isinstance(values, list) or len(values) != 3 or not all(
            type(n) is int and 0 <= n <= 100 for n in values):
        raise ValueError("Invalid drives")
    return tuple(values)


def objective_prompt(rows, drives):
    choices = ["abstain"]
    tracks = {}
    for index, row in enumerate(rows):
        key = str(index + 1)
        tracks[key] = row
        choices.extend(["watch " + key, "inspect " + key])
    prompt = (
        "You are the small winged glider. Compare all three images. Select your own "
        "objective based on what changed and how subjects interact. Tracks are fallible. "
        "Each row gives class, x and y percent from top left, age in tenths of seconds, "
        "recent motion 0-100 and previous outcome. Company means the human face. "
        f"Your energy, curiosity, trust on a scale of 0-100 are {drives}. "
        "Choose a subject whose behavior or relationship you want to learn about. "
        "Watch from here if approaching would disturb someone or a previous attempt failed. "
        "Inspect to fly to a safe viewpoint when another angle would reveal something. "
        "Abstain if nothing matches. "
        "Never choose the animated pet. Track numbers apply only to this request. "
        + json.dumps(tracks, separators=(',', ':')) + ". "
    )
    return prompt, choices
