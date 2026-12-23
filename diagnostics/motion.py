"""Analytic test trajectories in metres. World Y points up, Z points away."""

from dataclasses import dataclass
from math import sqrt

FPS = 30
COUNT = 120
SCENES = ("bounce", "edge", "remove", "chart")
G = 9.81
RADIUS = 0.205
HEIGHT = 1.13
START_X = -0.86
HALF_WIDTH = 1.33
NEAR, FAR = 1.86, 3.62
LANE = 2.58
REMOVAL = 2.0
FIRST_HIT = sqrt(2 * (HEIGHT - RADIUS) / G)
RESTITUTION = 0.60
REST_SPEED = 0.12


@dataclass(frozen=True, slots=True)
class Ball:
    x: float
    y: float
    vx: float
    vy: float
    hits: int
    phase: str
    supported_plane: bool

    @property
    def speed(self) -> float:
        return sqrt(self.vx**2 + self.vy**2)


def state_at(scene: str, t: float) -> Ball:
    """Resolve impact times exactly, independently of presentation rate.

    The edge fixture releases the centre at the boundary. Rolling resistance
    is prescribed after the last bounce. There is no rim collision or spin solver.
    """
    if scene not in SCENES[:3] or t < 0:
        raise ValueError("Invalid motion input")
    vx = 0.97 if scene == "edge" else 0.52
    cutoff = {"bounce": float("inf"), "edge": (HALF_WIDTH - START_X) / vx,
              "remove": REMOVAL}[scene]
    active = min(t, cutoff)
    x = START_X + vx * active
    hits = 0
    if active < FIRST_HIT:
        y = HEIGHT - 0.5 * G * active**2
        vy = -G * active
        phase = "Falling"
    else:
        hits = 1
        up = G * FIRST_HIT * RESTITUTION
        elapsed = active - FIRST_HIT
        while up >= REST_SPEED and elapsed >= 2 * up / G:
            elapsed -= 2 * up / G
            hits += 1
            up *= RESTITUTION
        if up >= REST_SPEED:
            y = RADIUS + elapsed * (up - 0.5 * G * elapsed)
            vy = up - G * elapsed
            phase = "Bouncing"
        else:
            y, vy = RADIUS, 0.0
            if scene != "edge":
                brake = 0.45
                duration = min(elapsed, vx / brake)
                x -= vx * (elapsed - duration) + 0.5 * brake * duration**2
                vx = max(0.0, vx - brake * duration)
            phase = "Rolling" if vx else "At rest"
    if t >= cutoff:
        dt = t - cutoff
        x += vx * dt
        y += dt * (vy - 0.5 * G * dt)
        vy -= G * dt
        phase = "Off edge" if scene == "edge" else "Released"
    return Ball(x, y, vx, vy, hits, phase, scene != "remove" or t < REMOVAL)
