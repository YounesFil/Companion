from http.client import HTTPConnection
from importlib.util import find_spec
import json
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from companion.interpreter import ANSWERS, HASHES, MODEL_DIR, Interpreter, classify
from diagnostics.workbench import Workbench
from tests.test_room import synthetic_room


class InterpretationTests(unittest.TestCase):
    def test_abstain_on_low_mass_or_competing_labels(self):
        logits = np.zeros(49280, np.float32)
        self.assertIsNone(classify(logits))
        logits[ANSWERS["hand"][0]] = 20
        self.assertEqual(classify(logits), "hand")
        logits[ANSWERS["book"][0]] = 20
        self.assertIsNone(classify(logits))

    @unittest.skipUnless(find_spec("onnxruntime") and all(
        (MODEL_DIR / f"{name}_quantized.onnx").is_file() for name in HASHES
    ), "Optional interpreter absent")
    def test_real_graph_accepts_rgb_and_rejects_blank(self):
        model = Interpreter()
        logits = model.logits(synthetic_room())
        self.assertEqual(logits.shape, (49280,))
        self.assertTrue(np.isfinite(logits).all())
        self.assertIn(classify(logits), [None, *ANSWERS])
        self.assertIsNone(model.infer(np.zeros((198, 352, 3), np.uint8)))


class ProcessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = Workbench(0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def setUp(self):
        self.server.inference.clear()
        self.depth = Mock()
        self.depth.surfaces.return_value = (np.array([[7, 21]], np.uint8), [{"x": .6}])
        self.mind = Mock()
        self.mind.infer.return_value = "book"
        self.server.models = {"/depth": lambda: self.depth, "/interpret": lambda: self.mind}

    def request(self, path, **changes):
        connection = HTTPConnection(self.server.host, timeout=4)
        try:
            headers = {"Origin": self.server.url, "X-Companion": self.server.token,
                       "Content-Type": "application/octet-stream", "X-Width": "32", "X-Height": "32"}
            connection.request("POST", path, bytes([12, 23, 37, 255])*1024, headers | changes)
            response = connection.getresponse()
            return response.status, response.headers, response.read()
        finally:
            connection.close()

    def test_reject_unauthorized_requests_and_invalid_shape_before_inference(self):
        for path in ("/interpret", "/depth"):
            for headers in ({"Origin": "https://example.invalid"}, {"X-Companion": "invalid"},
                            {"Content-Type": "text/plain"}):
                self.assertEqual(self.request(path, **headers)[0], 403)
            for headers in ({"X-Width": "31"}, {"X-Height": "384"}, {"X-Height": "100000"}):
                self.assertEqual(self.request(path, **headers)[0], 413)
        self.assertFalse(self.server.inference)
        self.assertIsNone(self.server.camera._owner)

    @patch("diagnostics.workbench.available", return_value=True)
    def test_three_frame_bounds_and_capture_order(self, _available):
        model = Mock()
        model.review.return_value = None
        self.server.models["/review"] = lambda: model
        headers = {"Origin": self.server.url, "X-Companion": self.server.token,
                   "Content-Type": "application/octet-stream", "X-Width": "32",
                   "X-Height": "32", "X-Frames": "3", "X-Palms": "20,50,40,50,60,50"}
        connection = HTTPConnection(self.server.host, timeout=4)
        frames = b"".join(bytes([v, 23, 37, 255])*1024 for v in (10, 20, 30))
        try:
            connection.request("POST", "/review", frames, headers)
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            response.read()
            image, _, earlier, points = model.review.call_args.args
            self.assertEqual([int(a[0, 0, 0]) for a in (*earlier, image)], [10, 20, 30])
            self.assertEqual(points, (20, 50, 40, 50, 60, 50))
        finally:
            connection.close()

    def test_rgb_conversion_and_bounded_map(self):
        status, headers, data = self.request("/depth")
        self.assertEqual(status, 200)
        self.assertEqual(data, bytes([7, 21]))
        self.assertEqual(json.loads(headers["X-Depth"]),
                         {"width": 2, "height": 1, "patches": [{"x": .6}]})
        rgb = self.depth.surfaces.call_args.args[0]
        self.assertEqual(rgb.shape, (32, 32, 3))
        self.assertEqual(rgb[0, 0].tolist(), [12, 23, 37])
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertIsNone(self.server.camera._owner)

    def test_busy_depth_does_not_block_interpretation(self):
        with self.server.slots["/depth"]:
            self.assertEqual(self.request("/depth")[0], 429)
            self.assertEqual(json.loads(self.request("/interpret")[2]), {"subject": "book"})
        self.assertFalse(self.depth.surfaces.called)

    def test_model_failure_releases_slot_and_omits_private_details(self):
        self.depth.surfaces.side_effect = ValueError("private local path")
        status, _, data = self.request("/depth")
        self.assertEqual(status, 503)
        self.assertNotIn(b"private", data)
        self.depth.surfaces.side_effect = None
        self.assertEqual(self.request("/depth")[0], 200)
