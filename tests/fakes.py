"""Camera stand-ins used across process boundaries on Windows."""

from time import perf_counter_ns, sleep

import numpy as np

from diagnostics.motion import COUNT, FPS
from diagnostics.studio import chart


def stand_in(slot, device):
    image = np.full((32, 48, 3), [235, 82, 10], np.uint8)
    first = perf_counter_ns()
    for index in range(3):
        slot.publish(image, index, perf_counter_ns(), first, 30)
    slot.stop.wait(12)


def blocked_driver(slot, device):
    sleep(12)


def chart_driver(slot, device):
    """Exercise the native capture boundary with a moving clock and no device."""
    first = perf_counter_ns()
    for i in range(30 * FPS):
        rgb = chart(i % COUNT)
        stamp = perf_counter_ns()
        slot.publish(rgb, i, stamp, first, FPS)
        deadline = first + (i+1) * 1e9 / FPS
        if slot.stop.wait(max(0, (deadline - perf_counter_ns()) / 1e9)):
            break
