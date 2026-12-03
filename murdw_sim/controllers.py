"""Redirection controllers: None (NS) / S2C / S2O / APF, multi-user aware.

Copied from an earlier single-user simulator/controllers.py (single-user simulator,
md5 3a97ce2da632f1d6bcfebcc3ac4df6c8, 2026-07-28). Multi-user extension: the
steering interface takes `others` = positions of the other users in the same
physical space; APF treats them as mobile repulsors (Bachmann et al. TVCG 2019
multi-user APF convention: users are point charges, force ~ 1/d^2). S2C / S2O /
NS ignore other users, as in the MARR baseline protocol (arXiv 2306.11433).

Gain conventions (Steinicke et al., TVCG 2010 perceptual thresholds):
  translation gain g_T = virtual/physical distance,   g_T in [0.86, 1.26]
  rotation gain    g_R = virtual/physical rotation,   g_R in [0.67, 1.24]
  curvature radius r_c >= 7.5 m  (injected rotation dtheta = d_phys / r_c)

Steering machinery follows Hodgson & Bachmann (TVCG 2013) as implemented in
OpenRDW: each frame the controller produces a desired steering DIRECTION in
physical space; the redirection injected into the physical heading is the
larger-magnitude of
  (a) rotation-gain injection  dtheta_v * (1/g_R - 1), with g_R chosen so the
      injection turns the physical heading toward the steering direction
      (amplify with g_R=0.67 when the user rotates toward it, dampen with
      g_R=1.24 when away), and
  (b) curvature injection      sign(delta) * d_phys / 7.5,
scaled by a sine-style dampening factor min(1, |delta|/45deg) to avoid
oscillation when nearly aligned. A translation gain g_T=1.26 (physical motion
compressed) is applied when the user is heading away from the steering target
(|delta| > 90deg), else g_T=1.
"""
import math

from .geometry import wrap_angle, seg_closest_point

# Steinicke et al. 2010 thresholds
G_T_MIN, G_T_MAX = 0.86, 1.26
G_R_MIN, G_R_MAX = 0.67, 1.24
CURV_RADIUS = 7.5

DAMP_ANGLE = math.radians(45.0)
ALIGN_EPS = math.radians(1.0)


class BaseController:
    name = "base"

    def steer_dir(self, x, y, heading, env, others=()):
        """Desired steering direction (unit-ish vector) in physical space, or None.

        others: iterable of (x, y) positions of the other users (may be empty).
        """
        return None

    def extra_damp(self, x, y, env):
        """Controller-specific extra dampening factor in [0, 1]."""
        return 1.0

    def redirect(self, x, y, heading, d_v, dth_v, env, others=()):
        """Map this frame's virtual motion (d_v, dth_v) to physical (d_p, dth_p)."""
        sd = self.steer_dir(x, y, heading, env, others)
        if sd is None:
            return d_v, dth_v
        delta = wrap_angle(math.atan2(sd[1], sd[0]) - heading)
        abs_delta = abs(delta)
        if abs_delta < ALIGN_EPS:
            return d_v, dth_v
        damp = min(1.0, abs_delta / DAMP_ANGLE) * self.extra_damp(x, y, env)

        # translation gain: compress physical motion when heading away from target
        g_t = G_T_MAX if math.cos(delta) < 0.0 else 1.0
        d_p = d_v / g_t

        # rotation-gain injection (only when the user is rotating virtually)
        inj_rot = 0.0
        if abs(dth_v) > 1e-9:
            g_r = G_R_MIN if (dth_v > 0.0) == (delta > 0.0) else G_R_MAX
            inj_rot = dth_v * (1.0 / g_r - 1.0)
        # curvature injection (only when walking)
        inj_curv = 0.0
        if d_p > 0.0:
            inj_curv = math.copysign(d_p / CURV_RADIUS, delta)

        inj = inj_rot if abs(inj_rot) >= abs(inj_curv) else inj_curv
        return d_p, dth_v + damp * inj


class NoRedirection(BaseController):
    name = "ns"


class S2C(BaseController):
    """Steer-to-center (Razzaque; Hodgson & Bachmann formulation)."""
    name = "s2c"
    DIST_DAMP = 1.25  # m, dampen steering near the center target

    def steer_dir(self, x, y, heading, env, others=()):
        return (-x, -y)

    def extra_damp(self, x, y, env):
        return min(1.0, math.hypot(x, y) / self.DIST_DAMP)


class S2O(BaseController):
    """Steer-to-orbit: steer onto a circular orbit around the room center.

    Outside the orbit: aim at the tangent point requiring the smaller heading
    change. Inside: follow the tangential direction (sign closest to current
    heading) blended with an outward component proportional to (r_o - L)/r_o.
    """
    name = "s2o"

    def __init__(self, orbit_radius=2.5):
        self.r_o = orbit_radius

    def steer_dir(self, x, y, heading, env, others=()):
        L = math.hypot(x, y)
        if L < 0.3:
            return None  # at the center: direction ill-defined, no steering
        phi = math.atan2(y, x)
        best = None
        best_err = None
        if L >= self.r_o:
            beta = math.acos(self.r_o / L)
            for s in (1.0, -1.0):
                a = phi + s * beta
                vx = self.r_o * math.cos(a) - x
                vy = self.r_o * math.sin(a) - y
                err = abs(wrap_angle(math.atan2(vy, vx) - heading))
                if best_err is None or err < best_err:
                    best_err, best = err, (vx, vy)
        else:
            out = (self.r_o - L) / self.r_o
            for s in (1.0, -1.0):
                vx = -s * math.sin(phi) + out * math.cos(phi)
                vy = s * math.cos(phi) + out * math.sin(phi)
                err = abs(wrap_angle(math.atan2(vy, vx) - heading))
                if best_err is None or err < best_err:
                    best_err, best = err, (vx, vy)
        return best


def apf_force(env, x, y, others=(), k_user=1.5, d_min=0.1):
    """Total APF repulsive force at (x, y).

    Static geometry (Thomas & Rosenberg 2019): each boundary/obstacle segment j
    exerts F_j = (L_j / d_j) * e_j with e_j the unit vector from the closest
    segment point to the user. Other users (Bachmann et al. 2019 style): point
    repulsors with F = (k_user / d^2) * e, i.e. equivalent to a segment of
    length k_user [m] at the same distance; k_user=1.5 makes a user at 1 m
    comparable to a nearby 1.5 m wall section, and dominant below ~0.5 m.

    Shared by the APF steering controller and the R2G (reset-to-gradient)
    resetter, so steering and resetting see the same field.
    """
    fx = fy = 0.0
    for (ax, ay, bx, by, L) in env.segments:
        px, py = seg_closest_point(x, y, ax, ay, bx, by)
        dx, dy = x - px, y - py
        d = math.hypot(dx, dy)
        if d < d_min:
            d = d_min
            if dx == 0.0 and dy == 0.0:
                continue
        w = L / (d * d)  # (L/d) magnitude on unit vector (dx,dy)/d
        fx += w * dx
        fy += w * dy
    for (ox, oy) in others:
        dx, dy = x - ox, y - oy
        d = math.hypot(dx, dy)
        if d < d_min:
            d = d_min
            if dx == 0.0 and dy == 0.0:
                continue
        w = k_user / (d * d * d)  # k_user/d^2 magnitude on unit vector (dx,dy)/d
        fx += w * dx
        fy += w * dy
    if fx == 0.0 and fy == 0.0:
        return None
    return (fx, fy)


class APF(BaseController):
    """Artificial potential field steering; other users act as mobile repulsors."""
    name = "apf"
    D_MIN = 0.1  # clamp to avoid singularity at contact
    K_USER = 1.5

    def steer_dir(self, x, y, heading, env, others=()):
        return apf_force(env, x, y, others, k_user=self.K_USER, d_min=self.D_MIN)


CONTROLLERS = {
    "none": NoRedirection,   # legacy alias
    "ns": NoRedirection,
    "s2c": S2C,
    "s2o": S2O,
    "apf": APF,
}


def make_controller(name: str) -> BaseController:
    return CONTROLLERS[name]()
