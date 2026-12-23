"""Synthetic contact and ordering replay. All coordinates are in camera space."""

from dataclasses import dataclass
from math import cos, sin, sqrt
from pathlib import Path
from struct import pack
import sys
import zlib

import numpy as np
from numpy.typing import NDArray

from companion.camera import Pinhole
from companion.contact import Contact, Observation, Patch, Release, Stance
from companion.occlusion import Order, depth_order


VIEW = Pinhole(480, 270, 760, 760, 239.5, 134.5)
STANCE = Stance((-0.026, 0), (0.026, 0), 0.011)
GOLD = (255, 180, 55)
INK = (19, 38, 59)
IVORY = (244, 249, 246)
TEAL = (30, 193, 177)


@dataclass(frozen=True)
class Frame:
    label: str
    patch: Patch | None
    feet: NDArray[np.float64] | None
    bar_z_m: float | None = None
    release: Release | None = None


def sequence() -> list[Frame]:
    """Two identical projected crossings change only the occluder's depth."""
    contact = Contact()
    slope, run = 0.4, sqrt(1 - 0.4**2)
    level = Patch(4, (0, 0.046, 0.81), (1, 0, 0), (0, -slope, run), (0.17, 0.08))
    angle = -0.32
    u = (cos(angle), sin(angle), 0)
    v = (slope * sin(angle), -slope * cos(angle), run)
    banked = Patch(4, (0.029, 0.038, 0.78), u, v, level.half_size_m)

    contact.advance(0, Observation(0, 0, 0, level))
    if not contact.land(STANCE):
        raise RuntimeError("Valid fixture failed to accept contact")
    frames = [Frame("Planted", level, contact.feet_m)]
    contact.advance(33, Observation(0, 1, 33, banked))
    frames.append(Frame("Rotated", banked, contact.feet_m))
    for number, label, z in [(2, "Near", 0.60), (3, "Far", 0.94)]:
        t = number * 33
        contact.advance(t, Observation(0, number, t, banked))
        frames.append(Frame(label, banked, contact.feet_m, z))
    release = contact.advance(132, Observation(0, 4, 132, None))
    frames.append(Frame("Removed", None, contact.feet_m, release=release))
    contact.reset_view()
    contact.advance(165, Observation(0, 5, 150, level))
    if contact.land(STANCE):
        raise RuntimeError("A pre-reset observation allowed a new landing")
    frames.append(Frame("Old sample rejected", None, contact.feet_m))
    return frames


def draw(frame: Frame) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Render analytic surfaces as a diagnostic. The airborne pose is a fixed probe."""
    y, x = np.indices((VIEW.height, VIEW.width))
    rays = VIEW.unproject(np.stack((x, y), axis=-1), 1)
    scene = np.full(x.shape, 2.0)
    rgb = np.empty((*x.shape, 3))
    rgb[:] = (18, 31, 50) + (y[..., None] / VIEW.height) * (13, 21, 25)
    rgb[(x % 30 == 0) & (y % 30 == 0)] += 28

    if frame.patch is not None:
        patch = frame.patch
        u, v = np.array(patch.axis_u), np.array(patch.axis_v)
        up = np.cross(u, v)
        z = np.dot(up, patch.center_m) / (rays @ up)
        uv = (rays * z[..., None] - patch.center_m) @ np.stack((u, v), axis=1)
        within = np.all(np.abs(uv) <= patch.half_size_m, axis=2)
        grid = np.min(np.abs((uv + 0.01) % 0.02 - 0.01), axis=2) < 0.00065
        scene[within] = z[within]
        rgb[within] = (40, 84, 108)
        rgb[within & grid] = (69, 123, 144)
        edge = np.min(patch.half_size_m - np.abs(uv), axis=2) < 0.002
        rgb[within & edge] = (102, 220, 205)
    else:
        u, up = np.array([1., 0., 0.]), np.array([0., -1., 0.])

    if frame.bar_z_m is not None:
        bar = (np.abs(x - 248) <= 14) & (y > 28) & (y < 236)
        visible = bar & (frame.bar_z_m < scene)
        rgb[visible] = (254, 104, 92)
        rgb[visible & (x < 238)] = (255, 170, 142)
        scene[visible] = frame.bar_z_m

    body = np.full_like(scene, np.inf)
    paint = np.zeros_like(rgb)
    forward = np.array([0., 0., -1.])

    a = np.sum(rays * rays, axis=-1)

    def sphere(center, radius, color):
        # The ray's Z component is one, so the first root is axial depth.
        b = rays @ center
        discriminant = b * b - a * (center @ center - radius * radius)
        depth = (b - np.sqrt(np.maximum(0, discriminant))) / a
        hits = (discriminant >= 0) & (depth > 0) & (depth < body)
        normal = (rays[hits] * depth[hits, None] - center) / radius
        diffuse = np.maximum(0, normal @ [-0.5, -0.68, -0.53])
        body[hits] = depth[hits]
        paint[hits] = (0.42 + 0.58 * diffuse[:, None]) * color

    if frame.feet is None:
        center = np.array([0., -0.016, 0.8])
    else:
        for foot in frame.feet:
            sphere(foot + up * STANCE.radius_m, STANCE.radius_m, GOLD)
        center = frame.feet.mean(axis=0) + up * 0.052

    sphere(center, 0.042, IVORY)
    sphere(center + forward * 0.018, 0.033, INK)
    for side in (-1, 1):
        sphere(center + side * 0.039 * u + up * 0.004, 0.014, TEAL)
        eye = center + side * 0.012 * u + forward * 0.048
        sphere(eye, 0.005, (73, 255, 217))
        if frame.feet is None:
            sphere(center + side * 0.021 * u - up * 0.035, 0.008, GOLD)

    order = depth_order(scene, body, 0.0001)
    front = order == Order.CREATURE_IN_FRONT
    rgb[front] = paint[front]
    rgb[order == Order.UNKNOWN] = (238, 108, 229)
    return np.clip(rgb, 0, 255).astype(np.uint8), order


def save_sheet(path: Path) -> None:
    """Write an RGB PNG using only the standard library and NumPy."""
    cells = []
    for frame in sequence():
        cell, order = draw(frame)
        count = np.count_nonzero(order == Order.REAL_IN_FRONT)
        print(f"{frame.label:<20} planted={frame.feet is not None!s:<5} hidden_px={count}")
        cells.append(np.pad(cell, ((3, 3), (3, 3), (0, 0)), constant_values=11))
    image = np.vstack((np.hstack(cells[:3]), np.hstack(cells[3:])))

    def chunk(kind, data):
        return pack(">I", len(data)) + kind + data + pack(">I", zlib.crc32(kind + data))

    header = pack(">IIBBBBB", image.shape[1], image.shape[0], 8, 2, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in image)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m diagnostics.replay OUTPUT.png")
    output = Path(sys.argv[1])
    if output.suffix.lower() != ".png":
        raise SystemExit("The diagnostic requires a .png destination")
    save_sheet(output)
