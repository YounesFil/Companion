"""Loopback-only inspection server. No camera access on startup or GET."""

import argparse
import gc
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import threading
from time import monotonic, perf_counter_ns
from urllib.parse import urlsplit
from urllib.request import build_opener, ProxyHandler
import webbrowser

import cv2
import numpy as np

from companion.interpreter import Interpreter
from companion.objectives import parse_drives, parse_options, parse_views
from companion.reviewer import Reviewer, available
from companion.visual import VisualReviewer, installed
from companion.room import Room

from companion.capture import Camera, CaptureError
from companion.frames import Frame
from .assets import ASSET_NAMES, RUNTIME
from .inspection import CACHE
from .motion import COUNT, FPS, RADIUS, SCENES, state_at
from .studio import Studio, chart, depth_colors

def parse_footprint(value):
    if not value:
        return None
    try:
        x, y, depth = map(float, value.split(","))
    except ValueError:
        return None
    if all(0 <= v <= 1 for v in (x, y, depth)):
        return x, y, depth
    return None


def support_candidates(candidates, footprint):
    """Reserve one response slot for an observed plane near the occupied point."""
    ranked = candidates[:24]
    occupied = parse_footprint(footprint)
    if occupied is None or len(candidates) <= 24:
        return ranked
    x, y, depth = occupied

    def distance(p):
        return (p["x"] - x)**2 + (p["y"] - y)**2 + (p["depth"] - depth)**2

    nearest = min(candidates, key=distance)
    if distance(nearest) < .05**2 and nearest not in ranked:
        ranked[-1] = nearest
    return ranked


WEB = Path(__file__).with_name("web")
STATIC = {
    "index.html": "text/html; charset=utf-8",
    "workbench.css": "text/css",
    "workbench.js": "text/javascript",
    "orbit.html": "text/html; charset=utf-8",
    "orbit.js": "text/javascript",
    "mark.svg": "image/svg+xml",
    "stage.html": "text/html; charset=utf-8",
    "stage.css": "text/css",
    **{name + ".js": "text/javascript" for name in (
        "stage", "mind", "goals", "glider", "flight", "habitat", "support", "vision-worker", "face-worker", "portrait",
        "spatial", "affordance", "layers", "space", "tracks", "crowd", "trajectory", "room", "senses", "optics", "hands", "hand-worker",
    )},
}
VIEWER = {
    "re_viewer.js": "text/javascript",
    "re_viewer_bg.wasm": "application/wasm",
    **{name + ".rrd": "application/octet-stream" for name in SCENES[:3]},
}


def integer(body, name, low=0, high=2**53-1):
    value = body.get(name)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(name)
    return value


def fixture(studio, body):
    scene = body.get("scene")
    layer = body.get("layer")
    if scene not in SCENES or layer not in ("color", "depth"):
        raise ValueError("Unknown fixture")
    index = integer(body, "index", high=COUNT-1)
    generation = integer(body, "generation")
    details = {}
    if scene == "chart":
        if layer == "depth":
            raise ValueError("No depth")
        rgb = chart(index)
    else:
        ball = state_at(scene, index / FPS)
        rgb, depth = studio.render(ball)
        details.update(phase=ball.phase, hits=ball.hits, speed=round(ball.speed, 3),
                       heightM=round(ball.y-RADIUS, 4), plane=ball.supported_plane)
        if "x" in body:
            x = integer(body, "x", high=depth.shape[1]-1)
            y = integer(body, "y", high=depth.shape[0]-1)
            details.update(x=x, y=y, z=float(depth[y, x]) or None,
                           rgb=rgb[y, x].tolist())
        if layer == "depth":
            rgb = depth_colors(depth)
    return Frame(generation, index, round(index * 1e9 / FPS), "simulation", rgb), details


class Workbench(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def __init__(self, port, camera=None, cache=CACHE):
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = "http://" + self.host
        self.token = secrets.token_urlsafe(32)
        self.cache = cache
        self.studio = Studio()
        self.camera = camera or Camera()
        self.models = {"/depth": Room, "/interpret": Interpreter}
        self.models["/review"] = VisualReviewer if installed() else Reviewer
        from companion.detection import Detector, MODEL
        if MODEL.is_file():
            self.models["/objects"] = Detector
        self.inference = {}
        self.slots = {path: threading.Lock() for path in self.models}
        self.last_temporal = None
        self.render_slots = threading.BoundedSemaphore(2)

    def prepare(self):
        """Load the live model instances without creating a camera lease."""
        if "/temporal" not in self.models:
            return {}
        status = {}
        # Start the separate reviewer first. It can read weights while the
        # main process initializes depth. Never hold two route locks at once.
        for route in ("/review", "/temporal", "/objects", "/articulation"):
            if route not in self.models or (route == "/review" and not installed()):
                continue
            with self.slots[route]:
                try:
                    if route not in self.inference:
                        self.inference[route] = self.models[route]()
                        if route == "/temporal":
                            self.inference[route].prime()
                    if route == "/review":
                        self.inference[route].ready()
                    status[route] = True
                except Exception:
                    # Capture remains available if an optional model fails.
                    status[route] = False
                finally:
                    if route == "/temporal":
                        self.last_temporal = monotonic()
        return status

    def service_actions(self):
        # The short view timeout erases observations. A longer idle interval
        # also frees model allocations for other local GPU applications.
        last = self.last_temporal
        if last is None or monotonic() - last < 35:
            return
        slot = self.slots["/temporal"]
        if not slot.acquire(blocking=False):
            return
        try:
            if last != self.last_temporal:
                return
            self.last_temporal = None
            stream = self.inference.pop("/temporal", None)
            if stream is not None:
                torch = stream.model.torch
                stream.close()
                del stream
                gc.collect()
                torch.cuda.empty_cache()
        finally:
            slot.release()

    def server_close(self):
        if hasattr(self, "camera"):
            self.camera.close()
        reviewer = getattr(self, "inference", {}).get("/review")
        if reviewer:
            reviewer.close()
        temporal = getattr(self, "inference", {}).get("/temporal")
        if temporal:
            temporal.close()
        hand = getattr(self, "inference", {}).get("/articulation")
        if hand:
            hand.close()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.settimeout(8)

    def handle(self):
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            pass

    def log_message(self, *args):
        pass

    def reply(self, data=b"", kind="application/json", status=200, extra=None):
        self.send_response(status)
        headers = {
            "Content-Length": str(len(data)),
            "Content-Type": kind,
            "Cache-Control": "no-store",
            "Cross-Origin-Resource-Policy": "same-origin",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": (
                "default-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
                "connect-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                "script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:;"
            ),
        }
        if self.close_connection:
            headers["Connection"] = "close"
        for name, value in (headers | (extra or {})).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def result(self, status=200, **values):
        self.reply(json.dumps(values).encode(), status=status)

    def valid_host(self):
        return (self.headers.get_all("Host") == [self.server.host] and
                self.headers.get("Sec-Fetch-Site") not in ("cross-site", "same-site"))

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self.valid_host():
            self.close_connection = True
            return self.result(403)
        name = urlsplit(self.path).path[1:]
        if name == "lab":
            name = "index.html"
        if not name:
            name = "stage.html" if (RUNTIME / "three.module.min.js").is_file() else "index.html"
        if name.startswith("assets/") and name[7:] in ASSET_NAMES:
            path = RUNTIME / name[7:]
            if path.is_file():
                kind = {".js": "text/javascript", ".mjs": "text/javascript",
                        ".wasm": "application/wasm", ".txt": "text/plain"}.get(
                    path.suffix, "application/octet-stream")
                return self.reply(path.read_bytes(), kind)
        if name == "health":
            return self.result(application="companion-workbench")
        if name in STATIC and (WEB / name).is_file():
            data = (WEB / name).read_bytes()
            if name in ("index.html", "stage.html"):
                ready = all((self.server.cache / file).is_file() for file in VIEWER)
                data = data.replace(b"__CAPABILITY__", self.server.token.encode())
                data = data.replace(b"__VIEWER__", b"yes" if ready else b"no")
            if name == "stage.html":
                if "/objects" in self.server.models and "/temporal" in self.server.models:
                    data = data.replace(b"</head>", b'<meta name="objects" content="cuda"></head>')
                if "/temporal" in self.server.models:
                    data = data.replace(b"</head>", b'<meta name="temporal" content="cuda"></head>')
                return self.reply(data, STATIC[name], extra={
                    "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
                })
            return self.reply(data, STATIC[name])
        if name in VIEWER and (self.server.cache / name).is_file():
            return self.cached_asset(name)
        self.result(404)

    def cached_asset(self, name):
        path = self.server.cache / name
        size = path.stat().st_size
        headers = {"Accept-Ranges": "bytes"}
        start, end, status = 0, size - 1, 200
        span = self.headers.get("Range")
        if span:
            match = re.fullmatch(r"bytes=(\d{0,12})-(\d{0,12})", span)
            if not match or not any(match.groups()):
                return self.result(416)
            left, right = match.groups()
            start = int(left) if left else max(0, size-int(right))
            if left and right:
                end = min(int(right), end)
            if start > end:
                return self.reply(status=416, extra={"Content-Range": f"bytes */{size}"})
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            status = 206
        with path.open("rb") as file:
            file.seek(start)
            length = end-start+1
            headers["Content-Length"] = str(length)
            self.reply(b"", VIEWER[name], status, headers)
            if self.command != "HEAD":
                while length > 0:
                    data = file.read(min(length, 256 * 1024))
                    if not data:
                        self.close_connection = True
                        break
                    self.wfile.write(data)
                    length -= len(data)

    def do_POST(self):
        self.close_connection = True
        analysis = self.path in self.server.models
        expected = "application/octet-stream" if analysis else "application/json"
        token = self.headers.get("X-Companion", "")
        if (not self.valid_host() or self.headers.get("Origin") != self.server.url
                or not hmac.compare_digest(token.encode(), self.server.token.encode())
                or self.headers.get_content_type() != expected
                or len(self.headers.get_all("Content-Length", [])) != 1
                or self.headers.get("Transfer-Encoding")):
            # Windows can reset connections closed with unread input before
            # the client sees the denial. Drain only a bounded small request.
            length = self.headers.get("Content-Length", "")
            if (not self.headers.get("Transfer-Encoding") and len(length) <= 4
                    and length.isdecimal() and int(length) <= 8192):
                self.rfile.read(int(length))
            return self.result(403)
        try:
            size = int(self.headers.get("Content-Length", "-1"))
            if analysis:
                return self.analyze(size)
            if not 1 <= size <= 1024:
                return self.result(413)
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError
            self.close_connection = False
            self.action(body)
        except (ValueError, TypeError, RecursionError):
            self.result(400, error="Invalid request.")
        except CaptureError as exc:
            self.result(409, error=str(exc))
        except (BrokenPipeError, ConnectionError, TimeoutError):
            self.close_connection = True

    def analyze(self, size):
        width = int(self.headers.get("X-Width", "0"))
        height = int(self.headers.get("X-Height", "0"))
        frames = int(self.headers.get("X-Frames", "1"))
        if frames != 1 and not (frames == 3 and self.path == "/review" and max(width, height) <= 384):
            return self.result(413)
        if self.path == "/articulation" and (width, height) != (224, 224):
            return self.result(413)
        limit = 672 if self.path == "/review" else 384
        if not (32 <= width <= limit and 32 <= height <= limit and size == frames * width * height * 4):
            if 0 < size <= 8192:
                self.rfile.read(size)
            return self.result(413)
        pixels = self.rfile.read(size)
        if len(pixels) != size:
            return self.result(400)
        self.close_connection = False
        slot = self.server.slots[self.path]
        if not slot.acquire(blocking=False):
            return self.result(429)
        try:
            sequence = np.frombuffer(pixels, np.uint8).reshape(frames, height, width, 4)[..., :3]
            rgb = sequence[-1]
            cache = self.server.inference
            try:
                if self.path == "/review" and not (installed() or available()):
                    return self.result(503, error="GPU model unavailable")
                if self.path not in cache:
                    cache[self.path] = self.server.models[self.path]()
                model = cache[self.path]
                if self.path == "/review":
                    raw = self.headers.get("X-Palms", "")
                    if raw and (frames != 3 or not re.fullmatch(r"[0-9]{1,3}(,[0-9]{1,3}){5}", raw)):
                        return self.result(400)
                    positions = tuple(map(int, raw.split(","))) if raw else ()
                    if any(p > 100 for p in positions):
                        return self.result(400)
                    try:
                        drives = parse_drives(self.headers.get("X-Drives"))
                        options = parse_options(self.headers.get("X-Tracks"))
                        views = parse_views(self.headers.get("X-Views"), len(options))
                    except (ValueError, RecursionError):
                        return self.result(400)
                    context = {"options": options, "drives": drives} if options else {}
                    if views and isinstance(model, VisualReviewer):
                        context["views"] = views
                    review = model.review(rgb, self.headers.get("X-Contact", "flying"),
                                          tuple(sequence[:-1]), positions, **context)
                    return self.result(review=review, engine="2B" if isinstance(model, VisualReviewer) else "4B")
                if self.path == "/objects":
                    if self.headers.get("X-People") == "1":
                        boxes = model.infer(rgb, people=True)
                        return self.result(objects=[p for p in boxes if p["label"] != "person"],
                                           people=[p for p in boxes if p["label"] == "person"])
                    return self.result(objects=model.infer(rgb))
                if self.path == "/articulation":
                    return self.result(hand=model.infer(rgb))
                if self.path == "/temporal":
                    view = self.headers.get("X-View", "")
                    if not re.fullmatch(r"[a-zA-Z0-9-]{1,48}", view) or max(width,height) > 2*min(width,height):
                        return self.result(400)
                    prompt = self.headers.get("X-Prompt", "")
                    if hasattr(type(model), "diagnostics"):
                        occupied = parse_footprint(self.headers.get("X-Footprint"))
                        result = model.surfaces(rgb, view, prompt, occupied)
                    else:
                        result = model.surfaces(rgb, view, prompt)
                else:
                    result = model.surfaces(rgb) if self.path == "/depth" else model.infer(rgb)
            except ConnectionError:
                self.close_connection = True
                return
            except Exception as error:
                # A missing graph or runtime must leave capture usable. Do not
                # expose local paths, model inputs or third-party error text.
                return self.result(503, error=type(error).__name__)
            if self.path == "/interpret":
                return self.result(subject=result)
            depth, candidates, *layers = result
            ranked = support_candidates(candidates, self.headers.get("X-Footprint"))
            patches = [{k: round(v, 5) for k, v in p.items()} for p in ranked]
            header = dict(width=depth.shape[1], height=depth.shape[0], patches=patches)
            if self.path == "/temporal" and hasattr(type(model), "diagnostics"):
                header["world"] = model.diagnostics()
            payload = depth.tobytes()
            if layers and layers[0] is not None:
                kind, mask = layers[0]
                header["layer"] = kind
                payload += np.packbits(mask, bitorder="little").tobytes()
            self.reply(payload, "application/octet-stream",
                       extra={"X-Depth": json.dumps(header, allow_nan=False)})
        finally:
            if self.path == "/temporal":
                self.server.last_temporal = monotonic()
            slot.release()

    def action(self, body):
        if self.path == "/prepare":
            return self.result(models=self.server.prepare())
        if self.path == "/fixture":
            if not self.server.render_slots.acquire(timeout=.25):
                return self.result(503, error="Preview busy. Try again.")
            try:
                started = perf_counter_ns()
                frame, details = fixture(self.server.studio, body)
                self.preview(frame, started, details)
            finally:
                self.server.render_slots.release()
            return
        camera = self.server.camera
        owner = body.get("owner")
        if not isinstance(owner, str) or not re.fullmatch(r"[a-f0-9]{32}", owner):
            raise ValueError
        if self.path == "/shutdown":
            self.close_connection = True
            self.result(stopped=True)
            self.server.shutdown()
            return
        if self.path == "/start":
            generation = camera.start(owner, integer(body, "device", high=9))
            return self.result(generation=generation)
        generation = integer(body, "generation", low=1)
        if self.path == "/stop":
            camera.stop(owner, generation)
            return self.result(stopped=True)
        if self.path == "/live":
            started = perf_counter_ns()
            sample = camera.latest(owner, generation, integer(body, "after", low=-1))
            if sample is None:
                return self.reply(status=204)
            frame, first, rate = sample
            return self.preview(frame, started, {
                "backend": camera.backend, "captureRate": rate, "elapsed": (frame.time_ns - first) / 1e9,
                "arrivalAge": (perf_counter_ns() - frame.time_ns) / 1e6,
            })
        self.result(404)

    def preview(self, frame, started, details):
        bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            return self.result(500, error="Preview encoding failed.")
        details.update(index=frame.index, generation=frame.generation, clock=frame.clock,
                       timeNs=str(frame.time_ns), width=bgr.shape[1], height=bgr.shape[0],
                       prepareMs=(perf_counter_ns()-started)/1e6)
        self.reply(data.tobytes(), "image/jpeg", extra={"X-Frame": json.dumps(details)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--temporal", action="store_true")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--world", action="store_true")
    backend.add_argument("--hybrid", action="store_true")
    backend.add_argument("--surfaces", action="store_true", help="Use geometric landing sites in hybrid mode")
    backend.add_argument("--revisit", action="store_true", help="Hybrid with short-lived surface re-identification")
    backend.add_argument("--scene-depth", action="store_true", help="Hybrid with a fixed depth scale per view")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    url = f"http://127.0.0.1:{args.port}"
    try:
        server = Workbench(args.port)
    except OSError:
        if args.open:
            http = build_opener(ProxyHandler({}))
            with http.open(url + "/health", timeout=2) as response:
                if json.load(response) == {"application": "companion-workbench"}:
                    webbrowser.open(url)
                    return
        raise
    if args.temporal or args.world or args.hybrid or args.scene_depth or args.revisit or args.surfaces:
        from companion.temporal import Stream
        from companion.articulation import HandRegressor
        server.models["/articulation"] = HandRegressor
        server.slots["/articulation"] = threading.Lock()
        if args.world or args.hybrid or args.scene_depth or args.revisit or args.surfaces:
            from companion.spatial import WorldStream, HybridStream, SceneStream, RevisitStream, SurfaceStream
            stream = HybridStream if args.hybrid else WorldStream
            if args.surfaces:
                stream = SurfaceStream
            elif args.revisit:
                stream = RevisitStream
            elif args.scene_depth:
                stream = SceneStream
            server.models["/temporal"] = stream
        else:
            server.models["/temporal"] = Stream
        server.slots["/temporal"] = threading.Lock()
    with server:
        print(f"Companion at {server.url}   Ctrl+C to stop", flush=True)
        if args.open:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
