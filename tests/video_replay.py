"""Sensor-free browser replay of public continuous video on Windows."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import tempfile
import threading
from urllib.parse import urlsplit

import cv2
from companion.capture import Camera
from diagnostics.workbench import Handler, Workbench, WEB, STATIC, VIEWER
from tests.fakes import chart_driver

ROOT = WEB.parents[2] / ".venv"
CACHE = ROOT / "replay"
GALLERY = ROOT / "temporal/segment/demo/data/gallery"
CLIPS = {"dog": GALLERY/"01_dog.mp4", "blocks": GALLERY/"03_blocks.mp4",
         "foreman": CACHE/"foreman.webm", "johnny": CACHE/"Johnny_1280x720_60.webm", "vidyo": CACHE/"vidyo1_720p_60fps.webm",
         "meeting": CACHE/"KristenAndSara_1280x720_60.webm", "vidyo3": CACHE/"vidyo3_720p_60fps.webm",
         "cups": GALLERY/"02_cups.mp4", "coffee": GALLERY/"04_coffee.mp4",
         "juggle": GALLERY/"05_default_juggle.mp4"}
CHROME = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")


class Replay(Handler):
    def reply(self, data=b"", kind="application/json", status=200, extra=None):
        if kind.startswith("text/html"):
            extra = {"Permissions-Policy": "camera=(), microphone=()",
                     "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
                     "script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; "
                     "worker-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'"}
        super().reply(data, kind, status, extra)

    def do_GET(self):
        if not self.valid_host():
            return self.result(403)
        name = urlsplit(self.path).path[1:]
        if name in CLIPS:
            source = CLIPS[name]
            if not source.is_file():
                return self.result(404)
            return self.cached_asset(source)
        if name in STATIC and name.endswith(".js"):
            code = (self.server.source/name).read_text(encoding="utf8")
            if name == "vision-worker.js":
                code = code.replace("const head = headRegion", """
      if (pose) pose.joints = [points[11],points[12]];
      const head = headRegion""")
            if name == "stage.js":
                code = code.replace('new BrowserFeed($("video"), frame, failed)',
                                    'new BrowserFeed($("video"), frame, failed, replayStream)')
                assert "failed, replayStream)" in code
                code = code.replace("motion.observe(pose,", "observeFrame(pose,stamp); motion.observe(pose,")
                code = code.replace("if (live) senses.review", "if (live) measure(state,t); if (live) senses.review")
                code = (code.replace("Start camera", "Play public clip")
                        .replace("Stop camera", "Stop replay")
                        .replace("Opening camera", "Loading clip")
                        .replace("Camera on", "Public clip")
                        .replace("Allow video in your browser’s camera prompt.", "Loading public footage…"))
                code += Path(__file__).with_suffix(".js").read_text(encoding="utf8")
                if "local" in CLIPS:
                    code = code.replace("const localReplay=false;", "const localReplay=true;")
                if getattr(self.server, "profile", False):
                    code += Path(__file__).with_name("profile_replay.js").read_text(encoding="utf8")
            return self.reply(code.encode(), "text/javascript")
        super().do_GET()

    def action(self, body):
        if self.path == "/metrics":
            body.pop("owner", None)
            if hasattr(self.server, "frames") and "frames" in body:
                rows = body["frames"]
                if not isinstance(rows, list) or len(self.server.frames) + len(rows) > 4096:
                    return self.result(400)
                self.server.frames.extend(rows)
                return self.result(200)
            if getattr(self.server, "profile", False) and "decisions" in body:
                rows = body["decisions"]
                if not isinstance(rows, list) or len(rows) > 8 or len(self.server.decisions)+len(rows) > 256:
                    return self.result(400)
                self.server.decisions.extend(rows)
                return self.result(200)
            if all(isinstance(v,(float,int)) for v in body.values()):
                self.server.metrics = body
                if not self.server.interactive:
                    self.server.finished.set()
            return self.result(200)
        if self.path == "/shutdown":
            self.server.finished.set()
            return self.result(200)
        if self.path in ("/start", "/live"):
            return self.result(403)
        return super().action(body)


@contextmanager
def server(port, old, gpu, shared=None, world=False, hybrid=False, scene_depth=False, revisit=False, surfaces=False):
    hybrid = hybrid or scene_depth or revisit or surfaces
    if not port:
        CACHE.mkdir(exist_ok=True)
    for source in CLIPS.values():
        VIEWER[source] = "video/webm" if source.suffix.lower() == ".webm" else "video/mp4"
    with Workbench(port, Camera(chart_driver)) as host:
        host.source = CACHE/"d18" if old else WEB
        host.RequestHandlerClass = Replay
        host.interactive = bool(port)
        host.finished = threading.Event()
        if gpu or world or hybrid:
            from companion.articulation import HandRegressor
            from companion.temporal import Stream
            for key, factory in [("/articulation",HandRegressor),("/temporal",Stream)]:
                host.models[key] = factory
                host.slots[key] = threading.Lock()
        if world or hybrid:
            from companion.spatial import WorldStream, HybridStream, SceneStream, RevisitStream, SurfaceStream
            stream = HybridStream if hybrid else WorldStream
            if surfaces:
                stream = SurfaceStream
            elif revisit:
                stream = RevisitStream
            elif scene_depth:
                stream = SceneStream
            host.models["/temporal"] = stream
        if shared is not None:
            host.inference = shared.inference
            host.slots = shared.slots
            host.finished = shared.finished
        thread = threading.Thread(target=host.serve_forever, daemon=True)
        thread.start()
        try:
            yield host
        finally:
            host.shutdown()
            thread.join()
            if shared is not None:
                host.inference = {}


def run(host, clip, timeout=42):
    host.finished.clear()
    host.decisions = []
    with tempfile.TemporaryDirectory(dir=CACHE, ignore_cleanup_errors=True) as folder:
        browser = subprocess.Popen([str(CHROME), "--headless=new", "--no-first-run",
            "--no-default-browser-check", "--disable-background-networking",
            "--disable-component-update", "--disable-sync", "--mute-audio",
            "--window-size=1480,960", "--user-data-dir="+folder,
            host.url+"/?clip="+clip+"&bench=1"], creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if not host.finished.wait(timeout):
                raise TimeoutError(f"No metrics for {clip}, exit {browser.poll()}")
            if host.decisions:
                host.metrics["decisions"] = host.decisions
            print(clip, json.dumps(host.metrics), flush=True)
        finally:
            if browser.poll() is None:
                browser.terminate()
                browser.wait(timeout=8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--world", action="store_true")
    backend.add_argument("--hybrid", action="store_true")
    parser.add_argument("--serve", type=int)
    parser.add_argument("--video", type=Path, help="Use a local WebM or MP4 in interactive replay")
    parser.add_argument("--profile", choices=["pose", "render", "both", "depth", "objects", "full"],
                        nargs="+", help="One or more timing lanes, after clip names")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("clips", nargs="*")
    args = parser.parse_args()
    if args.video:
        if not args.serve or args.compare or args.clips:
            parser.error("--video requires --serve without other clip names or --compare")
        if args.video.suffix.lower() not in {".webm", ".mp4"} or not args.video.is_file():
            parser.error("Expected an existing WebM or MP4 file")
        CLIPS["local"] = args.video.resolve()
    if args.profile and (args.serve or args.compare or args.old):
        parser.error("Profiling requires command-line replay of the current build")
    cv2.setNumThreads(1)
    if (args.world or args.hybrid) and (args.compare or args.old):
        parser.error("World geometry requires the current replay")
    if args.compare:
        if not (CACHE/"d18"/"stage.js").is_file():
            parser.error("Comparison needs the frozen d18 web directory")
        with server(18769, False, args.gpu) as current, server(18770, True, args.gpu, current) as old:
            print(current.url, old.url, flush=True)
            current.finished.wait()
        raise SystemExit
    with server(args.serve or 0, args.old, args.gpu, world=args.world, hybrid=args.hybrid) as host:
        host.profile = bool(args.profile)
        if not host.profile and (args.world or args.hybrid or (not args.serve and args.gpu)):
            host.inference["/temporal"] = host.models["/temporal"]()
        if args.serve:
            print(host.url, flush=True)
            host.finished.wait()
        else:
            for name in args.clips or ["johnny","vidyo","meeting"]:
                if name not in CLIPS or not CLIPS[name].is_file():
                    raise ValueError(name)
                if args.profile:
                    for lane in args.profile:
                        run(host, name+"&lane="+lane, timeout=190)
                else:
                    run(host, name, timeout=190)
