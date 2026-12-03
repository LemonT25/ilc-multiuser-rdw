"""Virtual walker models.

Copied from an earlier single-user simulator/walker.py (single-user simulator,
md5 99e19329a84934b857ab7076cf538312, 2026-07-28). Additions for the
multi-user MARR protocol: TreasureHuntWalker (random targets 4-8 m away,
1.4 m/s, 90 deg/s, per arXiv 2306.11433) and ScriptedWalker (straight-line
walker for unit tests and handcrafted coupling-metric scenarios).

Walkers are pluggable policy classes (BaseWalker interface). A walker lives
purely in the VIRTUAL space; the simulator maps its motion into the physical
space via redirection gains. Walkers must be deterministic given the rng
passed in, and must not depend on physical state (this keeps virtual paths
identical across controllers/resetters -> paired comparisons).
"""
import math
from abc import ABC, abstractmethod

from .geometry import wrap_angle


class BaseWalker(ABC):
    """Interface: virtual pose (pos, heading) + per-frame desired motion."""

    pos = (0.0, 0.0)
    heading = 0.0

    @abstractmethod
    def reset(self, rng):
        """Initialize a new episode. rng is a random.Random instance."""

    @abstractmethod
    def step(self, dt, rng):
        """Advance the virtual pose by one frame.

        Returns (d_v, dtheta_v, done):
          d_v      -- virtual walked distance this frame (>= 0)
          dtheta_v -- virtual heading change this frame (already applied)
          done     -- True when the episode's task is finished
        """


class RandomWaypointWalker(BaseWalker):
    """Uniform random-waypoint navigation in a square virtual space.

    Walks at `speed` m/s, turns at up to `turn_rate` rad/s toward the current
    waypoint, walks only when roughly aligned (|err| < align_thresh, else turns
    in place). Direction noise is a slowly varying Ornstein-Uhlenbeck AIM BIAS
    (stationary std `noise_std` rad, correlation time `noise_tau` s): the
    walker aims at bearing+bias and corrects continuously, giving smooth gait
    wander whose turn direction persists over many frames.

    NOTE on `white_noise_std` (default 0, rad/sqrt(s)): per-frame white heading
    jitter is kept only as a sensitivity option. It is NOT a realistic gait
    model at 50 Hz: a per-frame sign-adaptive rotation gain rectifies zero-mean
    white noise into a large net steering drift (~0.24 rad/s at sigma=0.1),
    inflating every steering controller's performance ~4x (see Paper-1
    GATE_RESULT.md sec 5.2).
    """

    def __init__(self, area_half=20.0, speed=1.0, turn_rate=math.pi / 2,
                 n_waypoints=100, noise_std=0.1, noise_tau=2.0,
                 white_noise_std=0.0,
                 align_thresh=math.radians(30.0), reach_thresh=0.3):
        self.area_half = area_half
        self.speed = speed
        self.turn_rate = turn_rate
        self.n_waypoints = n_waypoints
        self.noise_std = noise_std
        self.noise_tau = noise_tau
        self.white_noise_std = white_noise_std
        self.align_thresh = align_thresh
        self.reach_thresh = reach_thresh

    def _sample_waypoint(self, rng):
        h = self.area_half
        self.waypoint = (rng.uniform(-h, h), rng.uniform(-h, h))

    def reset(self, rng):
        h = self.area_half
        self.pos = (rng.uniform(-h, h), rng.uniform(-h, h))
        self.heading = rng.uniform(-math.pi, math.pi)
        self.remaining = self.n_waypoints
        self.bias = rng.gauss(0.0, self.noise_std) if self.noise_std > 0 else 0.0
        self._sample_waypoint(rng)

    def step(self, dt, rng):
        x, y = self.pos
        wx, wy = self.waypoint
        if self.noise_std > 0.0:  # exact OU discretization, stationary std kept
            a = math.exp(-dt / self.noise_tau)
            self.bias = a * self.bias + math.sqrt(1.0 - a * a) * rng.gauss(
                0.0, self.noise_std)
        err = wrap_angle(math.atan2(wy - y, wx - x) + self.bias - self.heading)

        max_turn = self.turn_rate * dt
        dtheta = err
        if dtheta > max_turn:
            dtheta = max_turn
        elif dtheta < -max_turn:
            dtheta = -max_turn
        if self.white_noise_std > 0.0:
            dtheta += rng.gauss(0.0, self.white_noise_std * math.sqrt(dt))

        self.heading = wrap_angle(self.heading + dtheta)

        d_v = 0.0
        if abs(err) < self.align_thresh:
            d_v = self.speed * dt
            x += d_v * math.cos(self.heading)
            y += d_v * math.sin(self.heading)
            self.pos = (x, y)

        done = False
        if (wx - x) ** 2 + (wy - y) ** 2 < self.reach_thresh ** 2:
            self.remaining -= 1
            if self.remaining <= 0:
                done = True
            else:
                self._sample_waypoint(rng)
        return d_v, dtheta, done


class TreasureHuntWalker(RandomWaypointWalker):
    """MARR virtual task (arXiv 2306.11433): treasure chests spawn 4-8 m away
    from the user's current virtual position; the user walks to each in turn.

    Defaults follow the MARR simulation: virtual space 100x100 m, forward
    speed 1.4 m/s, rotation speed 90 deg/s. `n_waypoints` = treasures per
    episode (episode length knob; MARR's trials are much longer, we compare
    orderings and per-meter rates, not absolute totals).

    Direction noise: same OU aim bias as RandomWaypointWalker (Paper-1
    noise-spectrum lesson: no white per-frame jitter).
    """

    def __init__(self, area_half=50.0, speed=1.4, turn_rate=math.pi / 2,
                 n_waypoints=30, target_min=4.0, target_max=8.0,
                 noise_std=0.1, noise_tau=2.0, **kw):
        super().__init__(area_half=area_half, speed=speed, turn_rate=turn_rate,
                         n_waypoints=n_waypoints, noise_std=noise_std,
                         noise_tau=noise_tau, **kw)
        self.target_min = target_min
        self.target_max = target_max

    def _sample_waypoint(self, rng):
        h = self.area_half
        x, y = self.pos
        for _ in range(100):
            r = rng.uniform(self.target_min, self.target_max)
            a = rng.uniform(-math.pi, math.pi)
            wx, wy = x + r * math.cos(a), y + r * math.sin(a)
            if -h <= wx <= h and -h <= wy <= h:
                self.waypoint = (wx, wy)
                return
        self.waypoint = (0.0, 0.0)  # cornered against the virtual bounds

    def reset(self, rng):
        h = self.area_half - self.target_max  # keep first targets in bounds
        self.pos = (rng.uniform(-h, h), rng.uniform(-h, h))
        self.heading = rng.uniform(-math.pi, math.pi)
        self.remaining = self.n_waypoints
        self.bias = rng.gauss(0.0, self.noise_std) if self.noise_std > 0 else 0.0
        self._sample_waypoint(rng)


class ScriptedWalker(BaseWalker):
    """Deterministic straight-line walker: constant speed, fixed heading.

    For unit tests (collision-course construction) and handcrafted
    coupling-metric scenarios. Never done unless max_dist is set.
    """

    def __init__(self, heading=0.0, speed=1.4, max_dist=None):
        self._heading0 = heading
        self.speed = speed
        self.max_dist = max_dist

    def reset(self, rng):
        self.pos = (0.0, 0.0)
        self.heading = self._heading0
        self._walked = 0.0

    def step(self, dt, rng):
        if self.speed <= 0.0:
            return 0.0, 0.0, False
        d_v = self.speed * dt
        x, y = self.pos
        self.pos = (x + d_v * math.cos(self.heading),
                    y + d_v * math.sin(self.heading))
        self._walked += d_v
        done = self.max_dist is not None and self._walked >= self.max_dist
        return d_v, 0.0, done
