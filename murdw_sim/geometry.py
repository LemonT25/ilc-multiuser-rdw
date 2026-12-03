"""Small 2D geometry helpers (pure Python for hot-loop speed)."""
import math

TWO_PI = 2.0 * math.pi


def wrap_angle(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return (a + math.pi) % TWO_PI - math.pi


def seg_closest_point(px, py, ax, ay, bx, by):
    """Closest point to (px,py) on segment (a,b)."""
    abx, aby = bx - ax, by - ay
    denom = abx * abx + aby * aby
    if denom <= 1e-12:
        return ax, ay
    t = ((px - ax) * abx + (py - ay) * aby) / denom
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return ax + t * abx, ay + t * aby
