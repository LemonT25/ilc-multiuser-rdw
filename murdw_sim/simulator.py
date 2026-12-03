"""Episode simulator: maps a virtual walker through redirection gains into the
physical space, triggers resets on boundary/obstacle collisions, collects
metrics (reset count, physical/virtual distance, MDbR).

Protocol aligned with OpenRDW: dt = 0.02 s (50 Hz), user modeled as a disc of
radius USER_RADIUS; a reset triggers when the next physical step would collide.
Reset strategies:
  turn21    -- 2:1-turn: user physically turns 180deg (360deg virtually), so the
               physical heading reverses and the virtual pose is unchanged.
  to_center -- reset-to-center: physical heading re-oriented toward the room
               center (with a free-space fallback for the center-obstacle
               layout, where "toward center" would point into the obstacle).
Both use a probe guard: if the primary reset heading is still blocked 0.3 m
ahead, fall back to the away-from-nearest-surface normal, then to scanning 16
directions. Resets are counted, not timed (standard simulation practice).
"""
import math

from .geometry import wrap_angle

DT = 0.02
USER_RADIUS = 0.2
PROBE = 0.3


def _probe_free(env, x, y, h):
    return not env.collides(x + PROBE * math.cos(h), y + PROBE * math.sin(h),
                            margin=USER_RADIUS)


def _reset_heading(env, x, y, heading, mode):
    if mode == "turn21":
        cands = [wrap_angle(heading + math.pi)]
    elif mode == "to_center":
        cands = [math.atan2(-y, -x) if (x, y) != (0.0, 0.0)
                 else wrap_angle(heading + math.pi)]
    else:
        raise ValueError(mode)
    # fallback 1: away from nearest surface
    px, py = env.nearest_surface_point(x, y)
    if (x - px, y - py) != (0.0, 0.0):
        cands.append(math.atan2(y - py, x - px))
    # fallback 2: scan
    cands += [wrap_angle(heading + math.pi + k * math.pi / 8) for k in range(1, 16)]
    for h in cands:
        if _probe_free(env, x, y, h):
            return h
    return cands[0]  # fully boxed in (should not happen)


class Simulator:
    def __init__(self, env, walker, controller, reset_mode="turn21",
                 dt=DT, max_steps=600_000):
        self.env = env
        self.walker = walker
        self.controller = controller
        self.reset_mode = reset_mode
        self.dt = dt
        self.max_steps = max_steps

    def run_episode(self, rng):
        env, walker, ctrl = self.env, self.walker, self.controller
        walker.reset(rng)
        x, y = env.free_start(USER_RADIUS)  # room center, or nearest free point
        heading = walker.heading
        resets = 0
        phys_dist = 0.0
        virt_dist = 0.0
        steps = 0
        done = False
        while steps < self.max_steps:
            steps += 1
            d_v, dth_v, done = walker.step(self.dt, rng)
            d_p, dth_p = ctrl.redirect(x, y, heading, d_v, dth_v, env)
            heading = wrap_angle(heading + dth_p)
            if d_p > 0.0:
                nx = x + d_p * math.cos(heading)
                ny = y + d_p * math.sin(heading)
                if env.collides(nx, ny, margin=USER_RADIUS):
                    resets += 1
                    heading = _reset_heading(env, x, y, heading, self.reset_mode)
                else:
                    x, y = nx, ny
                    phys_dist += d_p
            virt_dist += d_v
            if done:
                break
        return {
            "resets": resets,
            "phys_dist": phys_dist,
            "virt_dist": virt_dist,
            "mdbr": phys_dist / max(resets, 1),
            "steps": steps,
            "truncated": not done,
        }
