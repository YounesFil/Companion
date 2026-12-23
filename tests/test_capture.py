"""Use only stand-ins. The real VideoCapture constructor is never invoked."""

from multiprocessing import get_context
from time import monotonic, perf_counter_ns, sleep
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from companion.capture import DIRECTSHOW_SECONDS, Camera, CaptureError, Slot, read_camera
from tests.fakes import blocked_driver, stand_in


class Driver:
    def __init__(self, images=(), opened=True):
        self.frames = iter(images)
        self.opened = opened
        self.released = False
        self.requests = []

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.requests.append(value)

    def read(self):
        return next(self.frames, (False, None))

    def release(self):
        self.released = True


def retry_driver(slot, device):
    """Simulate three different startup failures across the spawn boundary."""
    if slot.api == cv2.CAP_MSMF:
        return stand_in(slot, device)
    if device == 2:
        return blocked_driver(slot, device)
    # Device 0 fails opening, device 1 opens but fails its first read.
    read_camera(slot, device, lambda *_: Driver(opened=device == 1))


def interrupted_stream(slot, device):
    stamp = perf_counter_ns()
    slot.publish(np.zeros((2, 3, 3), np.uint8), 0, stamp, stamp, 0)
    slot.error.value = 2


def wait_for_frame(camera, owner, generation):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        frame = camera.latest(owner, generation, -1)
        if frame and frame[0].index == 2:
            return frame
        sleep(.015)
    raise AssertionError("Worker did not publish")


class CaptureTests(unittest.TestCase):
    def test_driver_order_clock_color_release_and_overwrite(self):
        slot = Slot(get_context("spawn"))
        bgr = np.array([[[7, 11, 19]]], dtype=np.uint8)
        driver = Driver([(True, bgr), (True, bgr)])
        stamps = (1_000_000_000, 1_040_000_000)
        with patch("companion.capture.perf_counter_ns", side_effect=[*stamps, stamps[1]]):
            read_camera(slot, 0, lambda *_: driver)
        self.assertEqual(driver.requests, [1280, 720, 30])
        self.assertTrue(driver.released)
        self.assertEqual(slot.error.value, 2)
        frame, first, rate = slot.latest(3, -1)
        self.assertEqual((frame.index, frame.generation), (1, 3))
        self.assertEqual((first, frame.time_ns, rate), (*stamps, 25))
        self.assertEqual(frame.clock, "arrival")
        self.assertEqual(frame.rgb.tolist(), [[[19, 11, 7]]])
        self.assertIsNone(slot.latest(3, 1))

    def test_open_and_format_fail_closed(self):
        for driver, error in [(Driver(opened=False), 1),
                              (Driver([(True, np.zeros((2, 3), np.uint8))]), 3)]:
            slot = Slot(get_context("spawn"))
            read_camera(slot, 0, lambda *_: driver)
            self.assertTrue(driver.released)
            self.assertEqual(slot.error.value, error)
            self.assertIsNone(slot.latest(1, -1))

    def test_worker_requests_the_selected_api_and_device(self):
        for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
            calls = []

            def factory(device, backend):
                calls.append((device, backend))
                return Driver(opened=False)

            read_camera(Slot(get_context("spawn"), api), 3, factory)
            self.assertEqual(calls, [(3, api)])

    def test_open_and_first_read_failure_retry_immediately(self):
        camera = Camera(retry_driver)
        self.addCleanup(camera.close)
        for device in (0, 1):
            with self.subTest(device=device):
                generation = camera.start("test", device)
                self.assertEqual(camera.backend, "DirectShow")
                worker = camera._worker
                worker.join(4)
                self.assertEqual(camera._slot.error.value, device + 1)
                # The retry must be driven by the error, not elapsed time.
                with patch("companion.capture.DIRECTSHOW_SECONDS", 60):
                    frame, _, _ = wait_for_frame(camera, "test", generation)
                self.assertEqual(frame.generation, generation)
                self.assertEqual(camera.backend, "MSMF")
                self.assertIsNone(camera.latest("test", generation, frame.index))
                camera.stop("test", generation)
                self.assertEqual(camera.backend, "")

    def test_blocked_primary_is_reaped_before_retry_under_same_lease(self):
        camera = Camera(retry_driver)
        self.addCleanup(camera.close)
        generation = camera.start("test", 2)
        worker = camera._worker
        camera._started = monotonic() - DIRECTSHOW_SECONDS - .5
        with self.assertRaises(CaptureError):
            camera.latest("test", generation - 1, -1)
        self.assertEqual(camera.backend, "DirectShow")
        camera.latest("test", generation, -1)
        with self.assertRaises(ValueError):
            worker.is_alive()
        self.assertEqual(camera.backend, "MSMF")
        with self.assertRaises(CaptureError):
            camera.start("other", 2)
        frame, _, _ = wait_for_frame(camera, "test", generation)
        self.assertEqual(frame.generation, generation)

    def test_both_attempts_share_one_deadline(self):
        camera = Camera(blocked_driver)
        self.addCleanup(camera.close)
        generation = camera.start("test", 0)
        camera._started = monotonic() - DIRECTSHOW_SECONDS - .5
        started = camera._started
        self.assertIsNone(camera.latest("test", generation, -1))
        self.assertEqual(camera.backend, "MSMF")
        self.assertEqual(camera._started, started)
        camera._started = monotonic() - 11
        with self.assertRaisesRegex(CaptureError, "timed out"):
            camera.latest("test", generation, -1)
        self.assertEqual(camera.backend, "")

    def test_device_loss_after_first_frame_ends_session_without_retry(self):
        camera = Camera(interrupted_stream)
        self.addCleanup(camera.close)
        generation = camera.start("test", 0)
        camera._worker.join(4)
        with self.assertRaisesRegex(CaptureError, "stopped sending"):
            camera.latest("test", generation, -1)
        self.assertEqual(camera.backend, "")

    def test_one_owner_and_stale_generation(self):
        camera = Camera(stand_in)
        self.addCleanup(camera.close)
        generation = camera.start("first", 0)
        with self.assertRaises(CaptureError):
            camera.start("second", 0)
        with self.assertRaises(CaptureError):
            camera.latest("second", generation, -1)
        frame, _, _ = wait_for_frame(camera, "first", generation)
        self.assertEqual(frame.index, 2)
        camera.stop("first", generation)
        other = camera.start("first", 0)
        self.assertGreater(other, generation)
        camera.stop("first", generation)
        with self.assertRaises(CaptureError):
            camera.latest("first", generation, -1)
        wait_for_frame(camera, "first", other)

    def test_lost_lease_terminates_a_blocked_driver(self):
        camera = Camera(blocked_driver)
        self.addCleanup(camera.close)
        with patch("companion.capture.LEASE_SECONDS", .1):
            generation = camera.start("first", 0)
            worker = camera._worker
            deadline = monotonic() + 4
            while camera._owner and monotonic() < deadline:
                sleep(.03)
            self.assertIsNone(camera._owner)
            with self.assertRaises(ValueError):
                worker.is_alive()  # Closed process handle
            with self.assertRaises(CaptureError):
                camera.latest("first", generation, -1)

    def test_stalled_open_times_out_even_with_requests(self):
        camera = Camera(blocked_driver)
        self.addCleanup(camera.close)
        generation = camera.start("test", 0)
        with patch.object(camera, "_started", monotonic() - 11):
            with self.assertRaisesRegex(CaptureError, "timed out"):
                camera.latest("test", generation, -1)
