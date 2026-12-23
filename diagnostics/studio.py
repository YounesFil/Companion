"""Procedural RGB and axial depth fixtures. The painted backdrop has no depth."""

from math import cos, sin

import cv2
import numpy as np
from numpy.typing import NDArray

from companion.camera import Pinhole
from .motion import COUNT, FAR, HALF_WIDTH, LANE, NEAR, RADIUS, START_X, Ball

RGB = NDArray[np.uint8]
Depth = NDArray[np.float32]
EYE = 1.25
TILT = 0.298
C, S = cos(TILT), sin(TILT)


def camera_xyz(x: float, y: float, z: float) -> tuple[float, float, float]:
    down = EYE - y
    return x, C * down - S * z, S * down + C * z


def _backdrop(width: int, height: int) -> RGB:
    """Layered silhouettes make gaps in depth visible without filling them in."""
    v, u = np.mgrid[:height, :width].astype("f")
    u /= width
    v /= height
    ramp = np.array([[103, 126, 209], [166, 166, 237], [245, 193, 208],
                     [255, 217, 181], [234, 164, 184], [132, 116, 190]])
    sky = np.stack([np.interp(v, [0, .19, .4, .5, .6, 1], band)
                    for band in ramp.T], axis=-1).astype("f")
    d = np.hypot((u - .764) * width / height, v - .332)
    sky += np.exp(-6 * d)[..., None] * [72, 45, 14]
    sky[d < .116] = [255, 242, 211]
    for i, color in enumerate(((224, 171, 202), (188, 155, 212), (152, 134, 200),
                               (112, 113, 184), (78, 87, 154))):
        wave = u * 9 + 1.7 * i
        ridge = .46 + .075*i - .145*abs(u-.52) + .058*np.cos(wave)
        for scale in (2.4, 5, 12, 30, 63):
            ridge += .042 / scale * np.sin(scale * wave + i)
        above = v > ridge
        sky[above] = color + (v - ridge)[above, None] * [100, 68, 60]
    sky -= (38 * (u-.5)**2 + 54 * np.maximum(v-.7, 0))[..., None]
    image = sky.clip(0, 255).astype("uint8")
    rng = np.random.default_rng(17)
    for x, y in rng.uniform([0, 0], [width, height * .32], size=(48, 2)):
        cv2.circle(image, (int(x), int(y)), int(rng.random() > .91),
                   (247, 225, 244), -1, cv2.LINE_AA)
    return image


class Studio:
    def __init__(self, width: int = 960, height: int = 540):
        f = width * .825
        self.camera = Pinhole(width, height, f, f, (width-1)/2, (height-1)/2)
        self.background = _backdrop(width, height)
        self.u = (np.arange(width, dtype="f")[None, :] - self.camera.cx) / f
        self.v = (np.arange(height, dtype="f")[:, None] - self.camera.cy) / f
        self.surface = self.background.copy()
        self.plane = np.zeros((height, width), "f")
        self._platform()

    def _platform(self) -> None:
        down = self.v * C + S
        axial = EYE / np.maximum(down, 1e-6)
        x, z = self.u * axial, (C - self.v * S) * axial
        edge = np.minimum(HALF_WIDTH - abs(x), np.minimum(z-NEAR, FAR-z))
        mask = edge >= 0
        self.plane[mask] = np.broadcast_to(axial, mask.shape)[mask]
        # Only the upper face is a support. Leave the decorative lip unmeasured.
        for distance, color in ((14, (56, 65, 124)), (5, (166, 175, 249))):
            shift = round(distance * self.camera.width / 960)
            self.surface[np.roll(mask, shift, axis=0)] = color
        self.x, self.z = x, z
        grid_x, grid_z = abs((x+.125) % .25-.125), abs((z-LANE+.125) % .25-.125)
        grid = np.clip(1 - np.minimum(grid_x, grid_z) / .004, 0, 1)
        dots = np.hypot(grid_x, grid_z) < .009
        light = (z-NEAR) / (FAR-NEAR) + .13*x
        tone = light[..., None] * [77, 56, 40] + [89, 111, 194]
        tone += (grid * 35 + dots * 31)[..., None]
        tone[edge < .009] = [219, 218, 255]
        self.surface[mask] = tone[mask].clip(0, 255).astype("uint8")
        self.extent = np.flatnonzero(np.any(mask, axis=1))

    def render(self, ball: Ball) -> tuple[RGB, Depth]:
        if ball.supported_plane:
            rgb, depth = self.surface.copy(), self.plane.copy()
            if abs(ball.x) <= HALF_WIDTH:
                self._shadow(rgb, ball)
        else:
            rgb = self.background.copy()
            depth = np.zeros_like(self.plane)
        self._sphere(rgb, depth, ball)
        return rgb, depth

    def _shadow(self, rgb: RGB, ball: Ball) -> None:
        gap = max(0, ball.y - RADIUS)
        rows = slice(self.extent[0], self.extent[-1]+1)
        x = self.x[rows] - ball.x
        dz = self.z[rows] - LANE
        broad = ((x + .14 * ball.y)**2 + (dz-.075)**2) / (.06 + .06*gap)
        dark = .38 / (1 + 1.9*gap) * np.exp(-broad)
        dark += .53 * np.exp(-(x*x + dz*dz) / .012 - 18*gap)
        dark *= self.plane[rows] > 0
        cv2.multiply(rgb[rows], cv2.cvtColor(1-dark, cv2.COLOR_GRAY2RGB),
                     dst=rgb[rows], dtype=cv2.CV_8U)

    def _sphere(self, rgb: RGB, depth: Depth, ball: Ball) -> None:
        cx, cy, cz = camera_xyz(ball.x, ball.y, LANE)
        u0, v0 = self.camera.project((cx, cy, cz))
        margin = int(self.camera.fx * RADIUS * (1 + max(abs(cx), abs(cy))/cz)
                     / (cz - RADIUS)) + 2
        top, left = max(0, int(v0)-margin), max(0, int(u0)-margin)
        if top >= rgb.shape[0] or left >= rgb.shape[1]:
            return
        rows, cols = slice(top, int(v0)+margin), slice(left, int(u0)+margin)
        u, v = self.u[:, cols], self.v[rows]
        a = u*u + v*v + 1
        b = cx*u + cy*v + cz
        delta = b*b - a * (cx*cx + cy*cy + cz*cz - RADIUS**2)
        z = (b - np.sqrt(np.maximum(delta, 0))) / a
        target = depth[rows, cols]
        visible = (delta >= 0) & ((target == 0) | (z < target))
        target[visible] = z[visible]
        nx, ny, nz = (u*z-cx)/RADIUS, (v*z-cy)/RADIUS, (z-cz)/RADIUS
        light = np.clip(.35*nx - .79*ny - .5*nz, -1, 1)
        # Glossy orange enamel with a pair of inlaid latitude bands.
        phi = (ball.x - START_X) / RADIUS + .33
        band = abs(sin(phi)*nx - cos(phi)*ny + .27*nz)
        stripe = (band < .078) | ((band > .121) & (band < .146))
        rim = np.clip(1 + nz, 0, 1)**3
        shine = np.exp(-((nx-.31)**2/.019 + (ny+.55)**2/.009)) * (nz < 0)
        bounce = np.maximum(ny, 0)**3
        for k, (base, lit, white, fill) in enumerate(zip(
                (202, 40, 28), (77, 109, 19), (244, 228, 198), (38, 42, 89))):
            value = np.where(stripe, white + 67*light, base + lit*light)
            value += 133*shine + fill*bounce + rim * 115
            rgb[rows, cols, k][visible] = value[visible].clip(0, 255).astype("uint8")


def chart(index: int, width: int = 960, height: int = 540) -> RGB:
    colors = ((236, 236, 236), (255, 213, 47), (9, 206, 211), (43, 174, 96),
              (213, 83, 183), (238, 68, 63), (41, 92, 221), (22, 24, 30))
    image = np.empty((height, width, 3), "uint8")
    for i, color in enumerate(colors):
        image[:, i*width//8:(i+1)*width//8] = color
    image[height//2:] = (19, 24, 36)
    x = index * width // COUNT
    image[height//2:, x:x+5] = (250, 250, 250)
    cv2.putText(image, f"{index:03d}", (width//12, height*4//5),
                cv2.FONT_HERSHEY_DUPLEX, width/240, (255, 255, 255), 6, cv2.LINE_AA)
    return image


_VIRIDIS = cv2.cvtColor(
    cv2.applyColorMap(np.arange(256, dtype="uint8"), cv2.COLORMAP_VIRIDIS),
    cv2.COLOR_BGR2RGB,
)


def depth_colors(depth: Depth) -> RGB:
    """Fixed range, 1.8 to 4.0 m. Unobserved pixels stay dark."""
    indices = np.clip((4.0 - depth) * (255/2.2), 0, 255).astype("uint8")
    rgb = cv2.applyColorMap(indices, _VIRIDIS)
    # Scalar channel fills avoid gathering all the unknown RGB triples.
    unknown = depth == 0
    for channel, value in enumerate((19, 24, 36)):
        rgb[..., channel][unknown] = value
    return rgb
