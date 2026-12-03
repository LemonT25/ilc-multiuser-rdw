"""Physical tracked space: square room with axis-aligned box and circle obstacles.

Copied from an earlier single-user simulator/env.py (single-user simulator,
md5 19e902e503df42c2394c8fd76195e852, 2026-07-28) and extended for the
multi-user MARR protocol (arXiv 2306.11433):
  - configurable room half-size (E1 5x5 .. E3 20x20),
  - circle obstacles (MARR "circle" layout); circles are collision-checked
    exactly and polygonized (24-gon) only for the APF/nearest-surface
    segment machinery,
  - MARR layout catalog (simple / circle / four squares at 3 room sizes),
  - multi-user spawn: rejection-sampled free positions with minimum
    pairwise separation, deterministic given the rng.

Coordinates are centered at (0, 0); the square spans [-half, half]^2.
Box obstacles are (cx, cy, hx, hy) = center + half extents.
Circle obstacles are (cx, cy, r).
"""
import math

from .geometry import seg_closest_point

CIRCLE_NGON = 24  # polygonization of circles for segment-based machinery


class PhysicalSpace:
    def __init__(self, half=5.0, obstacles=(), circles=(), name="custom"):
        self.half = float(half)
        self.obstacles = [tuple(map(float, o)) for o in obstacles]
        self.circles = [tuple(map(float, c)) for c in circles]
        self.name = name
        self.center = (0.0, 0.0)
        self.segments = self._build_segments()  # (ax, ay, bx, by, length)

    def _build_segments(self):
        h = self.half
        corners = [(-h, -h), (h, -h), (h, h), (-h, h)]
        segs = []
        for i in range(4):
            ax, ay = corners[i]
            bx, by = corners[(i + 1) % 4]
            segs.append((ax, ay, bx, by, math.hypot(bx - ax, by - ay)))
        for (cx, cy, hx, hy) in self.obstacles:
            oc = [(cx - hx, cy - hy), (cx + hx, cy - hy),
                  (cx + hx, cy + hy), (cx - hx, cy + hy)]
            for i in range(4):
                ax, ay = oc[i]
                bx, by = oc[(i + 1) % 4]
                segs.append((ax, ay, bx, by, math.hypot(bx - ax, by - ay)))
        for (cx, cy, r) in self.circles:
            pts = [(cx + r * math.cos(2 * math.pi * k / CIRCLE_NGON),
                    cy + r * math.sin(2 * math.pi * k / CIRCLE_NGON))
                   for k in range(CIRCLE_NGON)]
            for i in range(CIRCLE_NGON):
                ax, ay = pts[i]
                bx, by = pts[(i + 1) % CIRCLE_NGON]
                segs.append((ax, ay, bx, by, math.hypot(bx - ax, by - ay)))
        return segs

    def collides(self, x, y, margin=0.0):
        """True if point (inflated by margin = user body radius) hits boundary or an obstacle."""
        lim = self.half - margin
        if x < -lim or x > lim or y < -lim or y > lim:
            return True
        for (cx, cy, hx, hy) in self.obstacles:
            if abs(x - cx) <= hx + margin and abs(y - cy) <= hy + margin:
                return True
        for (cx, cy, r) in self.circles:
            if (x - cx) ** 2 + (y - cy) ** 2 <= (r + margin) ** 2:
                return True
        return False

    def free_start(self, margin=0.0):
        """Collision-free physical start position: room center if free, else the
        nearest free point on a coarse polar scan (e.g. center-obstacle layouts)."""
        if not self.collides(0.0, 0.0, margin):
            return (0.0, 0.0)
        for r in [0.25 * k for k in range(1, 4 * int(self.half))]:
            for deg in range(0, 360, 15):
                a = math.radians(deg)
                x, y = r * math.cos(a), r * math.sin(a)
                if not self.collides(x, y, margin + 0.1):
                    return (x, y)
        raise RuntimeError("no free start position found")

    def spawn_positions(self, n, rng, margin=0.2, min_sep=1.0, tries=2000):
        """n collision-free spawn positions with pairwise distance >= min_sep.

        Deterministic given rng (random.Random). Rejection sampling over the
        free space; min_sep is relaxed (x0.5, then 0) if the space is too
        crowded to satisfy it within `tries` per stage.
        """
        for sep in (min_sep, 0.5 * min_sep, 0.0):
            pts = []
            for _ in range(tries):
                x = rng.uniform(-self.half + margin, self.half - margin)
                y = rng.uniform(-self.half + margin, self.half - margin)
                if self.collides(x, y, margin):
                    continue
                if all((x - px) ** 2 + (y - py) ** 2 >= sep * sep
                       for px, py in pts):
                    pts.append((x, y))
                    if len(pts) == n:
                        return pts
        raise RuntimeError(f"could not place {n} users (half={self.half})")

    def nearest_surface_point(self, x, y):
        best = None
        best_d2 = float("inf")
        for (ax, ay, bx, by, _L) in self.segments:
            px, py = seg_closest_point(x, y, ax, ay, bx, by)
            d2 = (x - px) ** 2 + (y - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best = (px, py)
        return best


# ---------------------------------------------------------------------------
# Layout catalog.
#
# Paper-1 gate layouts (10x10 m) kept unchanged for regression tests:
LAYOUTS = {
    "empty": [],
    "four_1x1": [(2.5, 2.5, 0.5, 0.5), (-2.5, 2.5, 0.5, 0.5),
                 (2.5, -2.5, 0.5, 0.5), (-2.5, -2.5, 0.5, 0.5)],
    "center_4x4": [(0.0, 0.0, 2.0, 2.0)],
}

# MARR-protocol environments (arXiv 2306.11433 Fig. 4 + sec. 4.1.1).
# Obstacle geometry is not dimensioned in the paper; shapes/positions follow
# Fig. 4 qualitatively, sized proportionally to the room:
#   simple       = one rectangle at the top-center of the room
#   circle       = one circle at the room center
#   four squares = four squares between center and corners
MU_ENVS = {
    # name: (half, boxes, circles)
    "e1":  (2.5, [], []),                          # 5x5 empty (2 users)
    "e2":  (5.0, [], []),                          # 10x10 empty (2-3 users)
    "e3":  (10.0, [(5.0, 5.0, 1.0, 1.0), (-5.0, 5.0, 1.0, 1.0),
                   (5.0, -5.0, 1.0, 1.0), (-5.0, -5.0, 1.0, 1.0)], []),
                                                   # 20x20 four squares (2-8)
    # e4 rectangle is flush with the top wall (MARR Fig. 4a); an earlier
    # version floated it 1 m off the wall, creating a degenerate 0.6 m wide
    # walkable corridor behind it that dominated reset counts.
    "e4":  (5.0, [(0.0, 4.0, 1.75, 1.0)], []),     # 10x10 simple rect (MARR simple)
    "e5":  (5.0, [], [(0.0, 0.0, 1.25)]),          # 10x10 center circle
    "e5b": (5.0, LAYOUTS["four_1x1"], []),         # 10x10 four squares
}


def make_env(name: str) -> PhysicalSpace:
    if name in MU_ENVS:
        half, boxes, circles = MU_ENVS[name]
        return PhysicalSpace(half=half, obstacles=boxes, circles=circles,
                             name=name)
    return PhysicalSpace(half=5.0, obstacles=LAYOUTS[name], name=name)
