"""Exercise the real browser video path without requesting camera access."""

import argparse
from hashlib import sha256
from urllib.request import urlopen

import cv2

from tests.test_room import synthetic_room
from companion.capture import Camera
from diagnostics.workbench import Handler, Workbench, WEB
from tests.fakes import chart_driver

POSE_TEST = "https://storage.googleapis.com/mediapipe-assets/pose.jpg"
DIGEST = "c8a830ed683c0276d713dd5aeda28f415f10cd6291972084a40d0d8b934ed62b"

SOURCE = """
async function generatedStream() {
  const canvas = document.createElement("canvas");
  canvas.width = 960;
  canvas.height = 540;
  const ctx = canvas.getContext("2d");
  const img = new Image();
  const mode = location.search === "?gap" ? "?desk" : location.search;
  img.src = mode === "?desk" ? "/desk.png" : mode === "?hands" ? "/hands.jpg" : "/fixture.jpg";
  await img.decode().catch(() => {});
  const stream = canvas.captureStream(30);
  const [track] = stream.getVideoTracks();
  const start = performance.now();
  function paint() {
    if (track.readyState === "ended") return;
    const t = (performance.now()-start)/1000;
    ctx.fillStyle = "#354360";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (img.naturalWidth && (mode === "?desk" || mode === "?hands")) {
      ctx.drawImage(img, 0, 0, 960, 540);
    } else if (img.naturalWidth && t%12 < 9) {
      ctx.drawImage(img, 338+4*Math.sin(t), 210, 320, 180, 0, 0, 960, 540);
    }
    ctx.fillStyle = "white";
    ctx.font = "18px sans-serif";
    if (mode !== "?desk") ctx.fillText("Test stream " + t.toFixed(1), 24, 510);
    requestAnimationFrame(paint);
  }
  paint();
  return stream;
}
"""


class FixtureHandler(Handler):
    def do_GET(self):
        if self.valid_host():
            if self.path == "/stage.js":
                module = (WEB / "stage.js").read_text(encoding="utf8")
                original = 'new BrowserFeed($("video"), frame, failed)'
                if module.count(original) != 1:
                    raise ValueError("Browser injection point changed")
                code = module.replace(original, original[:-1]+", generatedStream)")
                # Displace only the rendered pose. The reviewer must discover
                # the gap from pixels while the controller still reports contact.
                code = code.replace("habitat.draw(state, live,",
                                    'habitat.draw(location.search==="?gap" && live && state.landed '
                                    '? {...state,y:state.y-.30} : state, live,')
                return self.reply((SOURCE+code).encode(), "text/javascript")
            if self.path == "/desk.png":
                data = cv2.imencode(".png", synthetic_room()[:, :, ::-1])[1]
                return self.reply(data.tobytes(), "image/png")
            if self.path == "/hands.jpg":
                return self.reply(self.server.hands, "image/jpeg")
            if self.path == "/fixture.jpg":
                return self.reply(self.server.sample, "image/jpeg")
        super().do_GET()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-sample", action="store_true")
    args = parser.parse_args()
    sample = hands = b""
    if args.public_sample:
        with urlopen(POSE_TEST, timeout=12) as response:
            sample = response.read()
        if sha256(sample).hexdigest() != DIGEST:
            raise ValueError("Upstream sample changed")
        with urlopen("https://storage.googleapis.com/mediapipe-assets/right_hands.jpg", timeout=12) as f:
            hands = f.read()
        if sha256(hands).hexdigest() != "4b5134daa4cb60465535239535f9f74c2842aba3aa5fd30bf04ef5678f93d87f":
            raise ValueError("Upstream hand sample changed")
    with Workbench(18768, Camera(chart_driver)) as server:
        server.RequestHandlerClass = FixtureHandler
        server.sample = sample
        server.hands = hands
        print("Test-only browser and Windows inputs", server.url, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
