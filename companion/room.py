"""Single-frame inverse depth and candidate supports. No camera or network I/O."""

import hashlib
from pathlib import Path

import cv2
import numpy as np


MODEL = Path(__file__).resolve().parents[2] / ".venv/companion-depth/depth-anything-v2-small.onnx"
MODEL_BYTES = 99_060_839
MODEL_SHA256 = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"
MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)


def verify_model(path: Path):
    if not path.is_file():
        raise FileNotFoundError("Missing depth model. Run python -m diagnostics.depth_setup.")
    with path.open("rb") as stream:
        if (path.stat().st_size != MODEL_BYTES
                or hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA256):
            raise ValueError("The local depth model failed integrity verification.")


def normalize_inverse(inverse: np.ndarray) -> np.ndarray:
    """Robust per-image ordering only. A uniform prediction stays neutral."""
    if not np.isfinite(inverse).all():
        raise ValueError("Nonfinite depth estimate.")
    low, median, high = np.percentile(inverse, (1, 50, 99))
    # Avoid stretching tiny fluctuations in a nearly flat prediction to 0..255.
    span = max(high - low, abs(median) * .15, 1e-6)
    scaled = (inverse - (high + low) * .5) * (255 / span) + 127.5
    return np.rint(np.clip(scaled, 0, 255)).astype(np.uint8)


def desk_candidate(depth: np.ndarray, rgb: np.ndarray) -> dict | None:
    options = desk_candidates(depth, rgb)
    return options[0] if options else None


def desk_candidates(depth: np.ndarray, rgb: np.ndarray) -> list[dict]:
    """Fit finite, receding patches in image space. No metric or semantic claim.

    In a pinhole image, inverse camera Z on a plane is affine in pixel x and y.
    A possible tabletop should approach the lens toward the bottom of the image.
    Require a visible back edge and a clear footprint on both sides of its center.
    """
    h, w = depth.shape
    if h < 40 or w < 48:
        return []
    z = depth.astype(np.float32)
    color = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.int16)
    # A change in RGB or in depth shared by many columns can mark the rear edge.
    edge = np.zeros_like(z, dtype=bool)
    edge[1:-1] = ((np.abs(color[2:] - color[:-2]).max(axis=2) >= 14)
                  | (np.abs(z[2:] - z[:-2]) >= 24))
    rx, ry = max(5, round(w * .10)), max(3, round(h * .064))
    dx = np.arange(-rx, rx + 1, dtype=np.float32)
    dy = np.arange(-ry, ry + 1, dtype=np.float32)
    x_weights, y_weights = dx / (dx @ dx), dy / (dy @ dy)
    rows = np.arange(h, dtype=np.float32)[:, None]
    # Depth can smooth right over keys or the thin front lip of a desk.
    # Prefer space without sharp color boundaries under the feet.
    detail = np.zeros_like(edge)
    detail[1:-1, 1:-1] = (
        (np.abs(color[2:, 1:-1] - color[:-2, 1:-1]).max(axis=2) > 20)
        | (np.abs(color[1:-1, 2:] - color[1:-1, :-2]).max(axis=2) > 20)
    )
    candidates = []
    for y in np.linspace(.61*h, .87*h, 7).astype(int):
        for x in np.linspace(rx + 2, w - rx - 3, 13).astype(int):
            cols = slice(x - rx, x + rx + 1)
            patch = z[y - ry:y + ry + 1, cols]
            # Closed-form least squares for a rectangular, centered sample grid.
            b = float(patch.mean(axis=1) @ y_weights)
            if b*h < 115:
                continue
            a = float(patch.mean(axis=0) @ x_weights)
            if abs(a) > .38*b:
                continue
            center = float(patch.mean())
            if center < 65:
                continue
            predicted = center + a*dx + b*(rows - y)
            error = np.abs(predicted - z[:, cols])
            footprint = error[y - ry:y + ry + 1]
            rms = float(np.sqrt(np.mean(footprint**2)))
            limit = min(8., 2.5 + .24*ry*b)
            if rms > limit or footprint.max() > 3*limit:
                continue

            # Stop at the first break in support. Never span an intervening object.
            broken = np.flatnonzero((error > max(12, 2.5*limit)).mean(axis=1) > .28)
            above, below = broken[broken < y], broken[broken > y]
            if not above.size:
                continue
            top = int(above[-1]) + 1
            end = int(below[0]) if below.size else h
            if top < .27*h or end - top < .16*h:
                continue
            band = edge[max(0, top - ry):min(y, top + ry + 1), cols]
            if not band.size:
                continue
            strength = float(band.mean(axis=1).max())
            if strength < .38:
                continue
            score = (.42 * (1 - rms / limit) + .23 * min(1., b*h / 300)
                     + .2 * strength + .15 * min(1., (end - top) / (.28*h)))
            center_detail = detail[y - ry//2:y + ry//2 + 1, x - rx//2:x + rx//2 + 1]
            clutter = float(center_detail.mean())
            if clutter > .28:
                continue
            score -= .52*clutter + .12*float(detail[y-ry:y+ry+1, cols].mean())
            if score >= .60:
                candidates.append(dict(
                    x=(int(x)+.5)/w, y=(int(y)+.5)/h, slope=-a/b,
                    confidence=score, width=len(dx)/w, height=len(dy)/h, depth=center/255,
                ))
    return sorted(candidates, key=lambda candidate: -candidate["confidence"])


class Room:
    """Offline Depth Anything V2 Small with a bounded CPU worker pool."""

    def __init__(self):
        verify_model(MODEL)
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.spin_duration_us", "250")
        self._session = ort.InferenceSession(
            str(MODEL), options, providers=["CPUExecutionProvider"]
        )

    def infer(self, rgb: np.ndarray) -> tuple[np.ndarray, dict | None]:
        depth, options = self.surfaces(rgb)
        return depth, options[0] if options else None

    def surfaces(self, rgb: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        """Return relative inverse depth and ranked desk candidates.

        x/y are normalized coordinates in the supplied RGB image, slope is
        dy/dx in pixels and depth is the local map value divided by 255.
        """
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError("Expected a nonempty H × W × 3 uint8 RGB image.")
        h, w = rgb.shape[:2]
        grid_scale = min(160 / w, 320 / h)
        grid = tuple(max(1, round(n * grid_scale)) for n in (w, h))
        preview = cv2.resize(rgb, grid, interpolation=cv2.INTER_AREA)
        # A covered lens or blank gradient can still produce confident learned
        # shapes. Require image structure before inferring any depth ordering.
        low, high = np.percentile(preview, (1, 99), axis=(0, 1))
        change = cv2.Laplacian(preview, cv2.CV_16S)[1:-1, 1:-1]
        if ((high - low).max() < 8
                or np.count_nonzero(np.abs(change) > 6) < max(12, grid[0] // 2)):
            return np.full(preview.shape[:2], 128, np.uint8), []
        # The ViT uses 14-pixel patches. Keep the token count bounded for portraits too.
        scale = min(25 / max(w, h), 19 / min(w, h))
        size = tuple(14 * max(2, round(n * scale)) for n in (w, h))
        image = cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC)
        image = (image.astype(np.float32) / 255 - MEAN) / STD
        tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
        inverse = self._session.run(["predicted_depth"], {"pixel_values": tensor})[0][0]
        small = cv2.resize(inverse, grid, interpolation=cv2.INTER_AREA)
        depth = normalize_inverse(small)
        return depth, desk_candidates(depth, preview)
