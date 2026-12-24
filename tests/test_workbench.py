from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
import threading
from time import monotonic, sleep
import unittest

import cv2
import numpy as np

from companion.capture import Camera
from diagnostics.workbench import Workbench, support_candidates
from tests.fakes import stand_in


class CandidateTests(unittest.TestCase):
    def test_reserved_slot_requires_an_existing_nearby_candidate(self):
        ranked = [dict(x=i/100, y=.7, depth=.6) for i in range(25)]
        occupied = dict(x=.8, y=.7, depth=.6)
        candidates = ranked + [occupied]
        for header in (None, "bad", "0.8,0.7,nan", "0.8,0.7,0.2"):
            self.assertEqual(support_candidates(candidates, header), ranked[:24])
        result = support_candidates(candidates, "0.8,0.7,0.6")
        self.assertEqual(result, ranked[:23] + [occupied])
        self.assertEqual(candidates, ranked + [occupied])


class LocalServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cache = Path(cls.temp.name)
        (cache / "bounce.rrd").write_bytes(bytes(range(32)))
        cls.server = Workbench(0, Camera(stand_in), cache)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()
        cls.temp.cleanup()

    def request(self, path, body=None, **headers):
        connection = HTTPConnection(self.server.host, timeout=4)
        try:
            if body is None:
                connection.request("GET", path, headers=headers)
            else:
                auth = {"Origin": self.server.url, "X-Companion": self.server.token,
                        "Content-Type": "application/json"}
                connection.request("POST", path, json.dumps(body), auth | headers)
            response = connection.getresponse()
            return response.status, response.headers, response.read()
        finally:
            connection.close()

    def test_access_checks_precede_start(self):
        for headers in ({"Origin": "https://example.invalid"}, {"X-Companion": ""},
                        {"Host": "example.invalid"}, {"Content-Type": "text/plain"}):
            status, _, _ = self.request("/start", dict(owner="f"*32, device=0), **headers)
            self.assertEqual(status, 403)
        self.assertIsNone(self.server.camera._owner)

    def test_only_the_companion_view_can_ask_for_browser_video(self):
        for path, policy in [("/stage.html", "camera=(self)"), ("/lab", "camera=()"),
                             ("/orbit.html", "camera=()")]:
            status, headers, data = self.request(path)
            self.assertEqual(status, 200)
            self.assertIn(policy, headers["Permissions-Policy"])
            self.assertIn("microphone=()", headers["Permissions-Policy"])
            self.assertIn("connect-src 'self'", headers["Content-Security-Policy"])
            self.assertNotIn(b"__CAPABILITY__", data)
        self.assertIsNone(self.server.camera._owner)

    def test_expose_only_specified_browser_dependencies(self):
        for path in ["/assets/../glider-build/three.tgz", "/assets/../../../AGENTS.md",
                     "/assets/not-a-module", "/fixture.jpg"]:
            self.assertEqual(self.request(path)[0], 404)
        for module in ("stage", "glider", "flight", "mind", "portrait", "support",
                       "vision-worker", "habitat", "hand-worker", "hands", "senses", "optics", "room"):
            status, headers, _ = self.request("/" + module + ".js")
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "text/javascript")

    def test_shutdown_requires_local_authorization(self):
        with Workbench(0, Camera(stand_in)) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            connection = HTTPConnection(server.host, timeout=4)
            try:
                body = json.dumps(dict(owner="b"*32))
                headers = {"Origin": server.url, "Content-Type": "application/json"}
                for token, status in [("invalid", 403), (server.token, 200)]:
                    headers["X-Companion"] = token
                    connection.request("POST", "/shutdown", body, headers)
                    response = connection.getresponse()
                    self.assertEqual(response.status, status)
                    response.read()
                thread.join(2)
                self.assertFalse(thread.is_alive())
            finally:
                connection.close()
                server.shutdown()
                thread.join()

    def test_public_routes_have_no_camera_side_effect(self):
        status, headers, content = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn(self.server.token.encode(), content)
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(self.request("/start")[0], 404)
        self.assertEqual(self.request("/../README.md")[0], 404)
        self.assertIsNone(self.server.camera._owner)

    def test_byte_ranges_for_spatial_viewer(self):
        code, headers, content = self.request("/bounce.rrd", Range="bytes=8-15")
        self.assertEqual((code, content), (206, bytes(range(8, 16))))
        self.assertEqual(headers["Content-Range"], "bytes 8-15/32")
        self.assertEqual(self.request("/bounce.rrd", Range="bytes=-3")[2], bytes([29,30,31]))
        self.assertEqual(self.request("/bounce.rrd", Range="bytes=32-")[0], 416)

    def test_inputs_and_dimensions(self):
        body = dict(scene="edge", index=80, generation=4, layer="color")
        status, headers, data = self.request("/fixture", body)
        self.assertEqual(status, 200)
        details = json.loads(headers["X-Frame"])
        self.assertEqual(details["phase"], "Off edge")
        self.assertEqual(details["clock"], "simulation")
        pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(pixels.shape, (540, 960, 3))
        for invalid in (dict(index=120), dict(x=960, y=1), dict(index=True),
                        dict(scene="webcam"), dict(layer="file")):
            self.assertEqual(self.request("/fixture", body | invalid)[0], 400)

    def test_mock_capture_through_http(self):
        info = dict(owner="a"*32, device=0)
        status, _, data = self.request("/start", info)
        self.assertEqual(status, 200)
        info.update(generation=json.loads(data)["generation"], after=-1)
        try:
            deadline = monotonic() + 5
            while monotonic() < deadline:
                status, headers, data = self.request("/live", info)
                if status == 200 and json.loads(headers["X-Frame"])["index"] == 2:
                    break
                sleep(.03)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(headers["X-Frame"])["clock"], "arrival")
            self.assertEqual(self.request("/live", info | {"after": 2})[0], 204)
            self.assertEqual(self.request("/live", info | {"owner": "b"*32})[0], 409)
        finally:
            self.request("/stop", info)
        self.assertEqual(self.request("/live", info)[0], 409)
