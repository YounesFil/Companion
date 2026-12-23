"""An explicit camera lease and a single overwriteable RGB slot.

Run the driver in its own process. A hung open or read must never keep a
camera running indefinitely after its owner closes the page.
"""

import multiprocessing as mp
import os
import threading
from collections import deque
from time import monotonic, perf_counter_ns

import cv2
import numpy as np

from .frames import Frame

MAX_PIXELS = 1920 * 1080
LEASE_SECONDS = 5.0
OPEN_SECONDS = 10.0
DIRECTSHOW_SECONDS = 3.5  # Reserve the rest of the same opening budget for MSMF.
STALL_SECONDS = 3.0
BACKEND_NAMES = {cv2.CAP_DSHOW: "DirectShow", cv2.CAP_MSMF: "MSMF"}
ERRORS = {
    1: "Could not open this camera. Check the device number and Windows camera access.",
    2: "Camera stopped sending frames. Close other camera apps and try again.",
    3: "Unsupported camera format. Select a camera that supports 720p RGB.",
    4: "The camera driver failed. Try another device.",
}


class CaptureError(RuntimeError):
    pass


class Slot:
    """Copy metadata and pixels under one lock. Never hold it across driver I/O."""

    def __init__(self, ctx, api=cv2.CAP_DSHOW):
        self.api = api
        self.pixels = ctx.RawArray("B", MAX_PIXELS * 3)
        self.info = ctx.RawArray("q", 6)
        self.lock = ctx.Lock()
        self.stop = ctx.Event()
        self.error = ctx.RawValue("i", 0)

    def publish(self, image, index: int, stamp: int, first: int, rate: float) -> None:
        h, w = image.shape[:2]
        with self.lock:
            np.frombuffer(self.pixels, np.uint8, image.size)[:] = image.reshape(-1)
            self.info[:] = (index + 1, stamp, first, w, h, round(rate * 1000))

    def latest(self, generation: int, after: int):
        if not self.lock.acquire(timeout=.1):
            raise CaptureError("Camera transfer timed out.")
        try:
            count, stamp, first, w, h, rate = self.info[:]
            if count == 0 or count - 1 <= after:
                return None
            pixels = np.frombuffer(self.pixels, np.uint8, w*h*3).reshape(h, w, 3).copy()
        finally:
            self.lock.release()
        return Frame(generation, count-1, stamp, "arrival", pixels), first, rate / 1000


def read_camera(slot: Slot, device: int, factory=cv2.VideoCapture) -> None:
    camera = None
    try:
        camera = factory(device, slot.api)
        if not camera.isOpened():
            slot.error.value = 1
            return
        for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, 1280),
                            (cv2.CAP_PROP_FRAME_HEIGHT, 720),
                            (cv2.CAP_PROP_FPS, 30)):
            camera.set(prop, value)
        index = 0
        times = deque(maxlen=31)
        while not slot.stop.is_set():
            ok, bgr = camera.read()
            stamp = perf_counter_ns()
            if slot.stop.is_set():
                break
            if not ok or bgr is None:
                slot.error.value = 2
                break
            if (bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3
                    or not 0 < bgr.size <= MAX_PIXELS * 3):
                slot.error.value = 3
                break
            if index == 0:
                first = stamp
            times.append(stamp)
            span = times[-1] - times[0]
            rate = (len(times)-1) * 1e9 / span if span else 0
            slot.publish(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), index, stamp, first, rate)
            index += 1
    except Exception:
        slot.error.value = 4
    finally:
        if camera is not None:
            camera.release()


def _run_worker(reader, slot, device):
    # A console close or parent crash can bypass normal server shutdown.
    parent = mp.parent_process()

    def guard():
        parent.join()
        os._exit(1)

    threading.Thread(target=guard, daemon=True).start()
    reader(slot, device)


class Camera:
    """A single owner. Expiry runs independently of requests and capture."""

    def __init__(self, reader=read_camera):
        self._ctx = mp.get_context("spawn")
        self._reader = reader
        self._lock = threading.Lock()
        self._owner = None
        self._slot = None
        self._generation = 0
        self._shutdown = threading.Event()
        self._watch = threading.Thread(target=self._watchdog, daemon=True)
        self._watch.start()

    @property
    def backend(self) -> str:
        """The driver being opened or streamed from, empty while inactive."""
        with self._lock:
            return BACKEND_NAMES[self._slot.api] if self._slot is not None else ""

    def _open_worker(self, api):
        slot = Slot(self._ctx, api)
        worker = self._ctx.Process(
            target=_run_worker, args=(self._reader, slot, self._device), daemon=True
        )
        try:
            worker.start()
        except OSError as exc:
            worker.close()
            raise CaptureError("The camera worker could not start.") from exc
        self._worker = worker
        self._slot = slot

    def start(self, owner: str, device: int) -> int:
        with self._lock:
            if self._owner is not None or self._shutdown.is_set():
                raise CaptureError("A camera session is already active. Stop it first.")
            self._device = device
            self._open_worker(cv2.CAP_DSHOW)
            self._owner = owner
            self._generation += 1
            self._started = self._seen = monotonic()
            return self._generation

    def latest(self, owner: str, generation: int, after: int):
        with self._lock:
            if self._owner != owner or self._generation != generation:
                raise CaptureError("Session ended. Start the camera to reconnect.")
            self._seen = monotonic()
            try:
                self._check_driver()
                return self._slot.latest(generation, after)
            except CaptureError:
                self._release()
                raise

    def stop(self, owner: str, generation: int) -> None:
        with self._lock:
            if owner == self._owner and generation == self._generation:
                self._release()

    def _check_driver(self):
        if not self._slot.lock.acquire(timeout=.1):
            raise CaptureError("Camera transfer timed out.")
        try:
            stamp = self._slot.info[1]
        finally:
            self._slot.lock.release()
        code = self._slot.error.value
        if not code and not self._worker.is_alive():
            code = 4
        if stamp:
            # Never restart a published timeline with a different driver's frame 0.
            if (perf_counter_ns() - stamp) > STALL_SECONDS * 1e9:
                code = code or 2
        else:
            elapsed = monotonic() - self._started
            if elapsed >= OPEN_SECONDS:
                raise CaptureError("Camera open timed out. Check the camera and Windows privacy settings.")
            if self._slot.api == cv2.CAP_DSHOW and (code or elapsed >= DIRECTSHOW_SECONDS):
                # Open, format negotiation and the first read can all hang. Retire
                # the process and its slot before retrying under the same lease.
                self._close_worker(.1)
                self._open_worker(cv2.CAP_MSMF)
                return
        if code:
            raise CaptureError(ERRORS[code])

    def _close_worker(self, grace):
        self._slot.stop.set()
        self._worker.join(grace)
        if self._worker.is_alive():
            self._worker.terminate()
            self._worker.join(1)
        self._worker.close()
        self._slot = None

    def _release(self):
        if self._slot is not None:
            self._close_worker(.45)
        self._owner = None

    def _watchdog(self):
        while not self._shutdown.wait(.25):
            with self._lock:
                if self._owner is not None and monotonic() - self._seen > LEASE_SECONDS:
                    self._release()

    def close(self):
        self._shutdown.set()
        self._watch.join()
        with self._lock:
            if self._owner is not None:
                self._release()
