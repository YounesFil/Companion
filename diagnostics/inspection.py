"""Prepare the optional local Rerun viewer and generated-only trace set."""

import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import socket
import sys
from urllib.request import build_opener, ProxyHandler

import numpy as np

from .motion import COUNT, FAR, FPS, HALF_WIDTH, LANE, NEAR, SCENES, state_at
from .studio import Studio, camera_xyz

CACHE = Path(sys.prefix) / "companion-viewer"
ASSETS = {
    "re_viewer.js": "434e6218f31bdc18227f5fdde5652d062bf4b027eeb8b67fa0d5f4b5a0759843",
    "re_viewer_bg.wasm": "7fbe70b4bff5f45ff679301382d4eb1446cfbaf2982f17d412349844a226528c",
}


def stage_assets(rr, folder: Path) -> None:
    """Use the installed wheel's web assets. Never request a hosted viewer."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    rr.serve_web_viewer(bind_ip="127.0.0.1", web_port=port, open_browser=False)
    http = build_opener(ProxyHandler({}))
    for name, digest in ASSETS.items():
        with http.open(f"http://127.0.0.1:{port}/{name}", timeout=10) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected Rerun SDK asset: {name}")
        (folder / name).write_bytes(data)


def export(scene: str, destination: Path) -> None:
    import rerun as rr
    import rerun.blueprint as rrb

    studio = Studio(320, 180)
    camera = studio.camera
    view = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name="Visible samples", origin="/world",
                              contents=["/world/cloud", "/world/table", "/world/center"]),
            rrb.Vertical(
                rrb.Spatial2DView(name="Color", origin="/world/lens",
                                  contents=["/world/lens/color"]),
                rrb.Spatial2DView(name="Axial depth", origin="/world/lens",
                                  contents=["/world/lens/depth"]),
            ),
            column_shares=[2, 1],
        ),
        collapse_panels=True,
    )
    rec = rr.RecordingStream("companion_" + scene)
    rec.save(destination, default_blueprint=view)
    try:
        rec.log("world", rr.ViewCoordinates.RDF, static=True)
        rec.log("world/lens", rr.Pinhole(
            resolution=[camera.width, camera.height],
            focal_length=[camera.fx, camera.fy],
            principal_point=[camera.cx + .5, camera.cy + .5],
        ), static=True)
        corners = [camera_xyz(x * HALF_WIDTH, 0, z) for x, z in
                   [(-1, NEAR), (1, NEAR), (1, FAR), (-1, FAR), (-1, NEAR)]]
        for index in range(COUNT):
            rec.set_time("frame", sequence=index)
            rec.set_time("simulation", duration=index / FPS)
            ball = state_at(scene, index / FPS)
            image, depth = studio.render(ball)
            rec.log("world/lens/color", rr.Image(image))
            rec.log("world/lens/depth", rr.DepthImage(depth, meter=1.0, depth_range=[1.8, 4]))
            # The cloud contains only positive, visible axial depths. The
            # separate wire outline and centre are analytic ground truth.
            y, x = np.nonzero(depth[::2, ::2])
            y, x = 2*y, 2*x
            if len(x):
                xyz = camera.unproject(np.column_stack((x, y)), depth[y, x])
                rec.log("world/cloud", rr.Points3D(xyz, colors=image[y, x], radii=.014))
            else:
                rec.log("world/cloud", rr.Clear(recursive=False))
            if index == 0:
                rec.log("world/table", rr.LineStrips3D([corners], colors=[173, 193, 248]))
            if not ball.supported_plane and state_at(scene, (index-1)/FPS).supported_plane:
                rec.log("world/table", rr.Clear(recursive=False))
            if ball.y > -1:
                rec.log("world/center", rr.Points3D(
                    [camera_xyz(ball.x, ball.y, LANE)], radii=.037, colors=[255, 133, 36]
                ))
            else:
                rec.log("world/center", rr.Clear(recursive=False))
    finally:
        rec.flush()
        rec.disconnect()


def verify(path: Path) -> None:
    from rerun.chunk import RrdReader

    reader = RrdReader(str(path))
    indices = defaultdict(list)
    for chunk in reader.stream():
        batch = chunk.to_record_batch()
        if "frame" in batch.schema.names:
            indices[chunk.entity_path].extend(batch.column("frame").to_pylist())
    for entity in ("world/lens/color", "world/lens/depth", "world/cloud", "world/center"):
        if sorted(indices["/" + entity]) != list(range(COUNT)):
            raise ValueError(f"Incomplete trace: {entity}")
    print(path.name, path.stat().st_size, "bytes,", COUNT, "frames per dynamic entity")


def main():
    os.environ["RERUN_ANALYTICS_ENABLED"] = "false"
    os.environ["RERUN_STRICT"] = "true"
    import rerun as rr

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE)
    args = parser.parse_args()
    folder = args.output
    folder.mkdir(exist_ok=True, parents=True)
    stage_assets(rr, folder)
    for scene in SCENES[:3]:
        path = folder / (scene + ".pending.rrd")
        export(scene, path)
        verify(path)
        path.replace(folder / (scene + ".rrd"))


if __name__ == "__main__":
    main()
