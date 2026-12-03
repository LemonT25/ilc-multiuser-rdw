"""Multi-user episode simulator (MARR protocol, arXiv 2306.11433).

Extends the Paper-1 single-user simulator (simulator.py, copied from
an earlier single-user simulator, md5 39f80f311e6b69f668d2375abc752f62) to N
walkers sharing one physical space, each with an independent virtual task.

Semantics (documented conventions):
- Frame loop at dt = 0.02 s (50 Hz); users are updated sequentially within a
  frame, each seeing the freshest positions of the others. (MARR runs 30 fps;
  we keep the Paper-1 50 Hz infra — noted as a protocol difference.)
- Boundary/obstacle reset: as in Paper-1 — if the next physical step would
  collide with a wall/obstacle (disc of USER_RADIUS), the move is blocked and
  the user resets (counted as a WALL reset).
- User-user reset (MARR usage: threshold-triggered, a collision is a proximity
  event, not a physical impact): if the next step would bring two users within
  `user_dist` (default 0.5 m center-to-center), the move is blocked and BOTH
  users reset (each is counted one USER reset; the pairwise event is counted
  once in `user_events`). Virtual poses are unchanged by resets (2:1-turn
  convention: reorientation is physical only).
- Pair latch: a pair that just triggered cannot re-trigger until its distance
  exceeds user_dist + LATCH_HYST. While latched and inside the threshold, a
  user may only make moves that increase its distance to the latched partner
  (no pass-through). This prevents infinite re-triggering while overlapping
  the threshold; after a reset both headings point away, so latches release
  within a few frames.
- Resetters:
    r2c -- Reset-to-Center (MARR Fig. 1a): heading re-oriented toward the room
           center UNCONDITIONALLY w.r.t. other users (that blindness is the
           phenomenon R2G/MRC fix); guarded only against static geometry
           (probe + fallback scan, as in Paper-1).
    r2g -- Reset-to-Gradient (Thomas et al. 2019, as used by MARR): heading =
           direction of the summed APF force of walls, obstacles AND other
           users (shared apf_force machinery), same static-geometry guard.
- Determinism: everything derives from the episode seed; walker rng streams
  are per-user (f"{seed}:w{i}") and never consumed by physical events, so
  virtual paths are identical across controllers/resetters (paired design)
  and re-running an episode reproduces trajectories bit-exactly (the
  counterfactual-replay requirement).
"""
import math
import random

from .geometry import wrap_angle
from .simulator import DT, USER_RADIUS, PROBE
from .controllers import apf_force

USER_COLLISION_DIST = 0.5   # m, center-to-center user-user reset threshold
LATCH_HYST = 0.05           # m, hysteresis on latch release

RESETTERS = ("r2c", "r2g")


def _probe_free(env, x, y, h):
    """Path-swept probe: sample the first PROBE meters of the candidate reset
    heading at 0.02 m spacing (finer than one walking step, 1.4 m/s / 50 Hz).

    The single-point probe inherited from the single-user simulator checks
    only the point AT 0.3 m; near the outer corner of a box obstacle the
    to-center path can clip a thin sliver of the margin-inflated corner
    (enter ~0.01 m, exit ~0.11 m) that the endpoint probe skips, producing
    step-collide-reset storms (thousands of wall resets pinned at one corner;
    found via the e3 R2C seed-variance anomaly). The same latent issue exists
    in rdw_sim/simulator.py upstream, where the convex empty/centered layouts
    mask it.
    """
    ch, sh = math.cos(h), math.sin(h)
    n = max(1, int(round(PROBE / 0.02)))
    for k in range(1, n + 1):
        d = 0.02 * k
        if env.collides(x + d * ch, y + d * sh, margin=USER_RADIUS):
            return False
    return True


def reset_heading(mode, env, x, y, heading, others):
    """New physical heading after a reset at (x, y).

    others: positions of the other users (used by r2g only).
    """
    if mode == "r2c":
        primary = (math.atan2(-y, -x) if (x, y) != (0.0, 0.0)
                   else wrap_angle(heading + math.pi))
    elif mode == "r2g":
        f = apf_force(env, x, y, others)
        primary = (math.atan2(f[1], f[0]) if f is not None
                   else wrap_angle(heading + math.pi))
    else:
        raise ValueError(mode)
    cands = [primary]
    # fallback 1: away from nearest static surface
    px, py = env.nearest_surface_point(x, y)
    if (x - px, y - py) != (0.0, 0.0):
        cands.append(math.atan2(y - py, x - px))
    # fallback 2: scan around the primary direction
    cands += [wrap_angle(primary + k * math.pi / 8) for k in range(1, 16)]
    for h in cands:
        if _probe_free(env, x, y, h):
            return h
    return cands[0]  # fully boxed in (should not happen)


class MultiUserSimulator:
    def __init__(self, env, walkers, controllers, resetter="r2c",
                 user_dist=USER_COLLISION_DIST, dt=DT, max_steps=60_000,
                 spawn_min_sep=None):
        assert resetter in RESETTERS, resetter
        assert len(walkers) == len(controllers)
        self.env = env
        self.walkers = walkers
        self.controllers = controllers
        self.resetter = resetter
        self.user_dist = user_dist
        self.dt = dt
        self.max_steps = max_steps
        self.spawn_min_sep = (spawn_min_sep if spawn_min_sep is not None
                              else max(2.0 * user_dist, 1.0))

    def run_episode(self, seed, record=False):
        env = self.env
        n = len(self.walkers)
        rngs = [random.Random(f"{seed}:w{i}") for i in range(n)]
        for i, w in enumerate(self.walkers):
            w.reset(rngs[i])
        spawn_rng = random.Random(f"{seed}:spawn")
        pos = list(env.spawn_positions(n, spawn_rng, margin=USER_RADIUS,
                                       min_sep=self.spawn_min_sep))
        heads = [spawn_rng.uniform(-math.pi, math.pi) for _ in range(n)]

        done = [False] * n
        latched = set()          # frozenset({i, j}) pairs
        resets_wall = [0] * n
        resets_user = [0] * n
        user_events = 0
        phys_dist = [0.0] * n
        virt_dist = [0.0] * n
        pair_min_series = []     # per-frame min pairwise distance
        traj = [] if record else None
        traj_heads = [] if record else None
        d2 = self.user_dist * self.user_dist
        steps = 0

        while steps < self.max_steps and not all(done):
            steps += 1
            for i in range(n):
                if done[i]:
                    continue
                d_v, dth_v, wdone = self.walkers[i].step(self.dt, rngs[i])
                x, y = pos[i]
                others = [pos[j] for j in range(n) if j != i]
                d_p, dth_p = self.controllers[i].redirect(
                    x, y, heads[i], d_v, dth_v, env, others)
                heads[i] = wrap_angle(heads[i] + dth_p)
                if d_p > 0.0:
                    nx = x + d_p * math.cos(heads[i])
                    ny = y + d_p * math.sin(heads[i])
                    if env.collides(nx, ny, margin=USER_RADIUS):
                        resets_wall[i] += 1
                        heads[i] = reset_heading(self.resetter, env, x, y,
                                                 heads[i], others)
                    else:
                        jhit, jd2 = -1, d2
                        for j in range(n):
                            if j == i:
                                continue
                            dd = ((nx - pos[j][0]) ** 2
                                  + (ny - pos[j][1]) ** 2)
                            if dd < jd2:
                                jhit, jd2 = j, dd
                        if jhit < 0:
                            pos[i] = (nx, ny)
                            phys_dist[i] += d_p
                        else:
                            pair = frozenset((i, jhit))
                            if pair not in latched:
                                latched.add(pair)
                                user_events += 1
                                resets_user[i] += 1
                                resets_user[jhit] += 1
                                heads[i] = reset_heading(
                                    self.resetter, env, x, y, heads[i], others)
                                jx, jy = pos[jhit]
                                j_others = [pos[k] for k in range(n)
                                            if k != jhit]
                                heads[jhit] = reset_heading(
                                    self.resetter, env, jx, jy, heads[jhit],
                                    j_others)
                            else:
                                # latched: only distance-increasing moves
                                jx, jy = pos[jhit]
                                if ((nx - jx) ** 2 + (ny - jy) ** 2
                                        > (x - jx) ** 2 + (y - jy) ** 2):
                                    pos[i] = (nx, ny)
                                    phys_dist[i] += d_p
                virt_dist[i] += d_v
                if wdone:
                    done[i] = True

            # frame end: pair statistics + latch release
            if n > 1:
                dmin2 = min((pos[i][0] - pos[j][0]) ** 2
                            + (pos[i][1] - pos[j][1]) ** 2
                            for i in range(n) for j in range(i + 1, n))
                pair_min_series.append(math.sqrt(dmin2))
                if latched:
                    rel = (self.user_dist + LATCH_HYST) ** 2
                    latched = {p for p in latched
                               if (lambda a, b:
                                   (pos[a][0] - pos[b][0]) ** 2
                                   + (pos[a][1] - pos[b][1]) ** 2 < rel)
                               (*tuple(p))}
            if record:
                traj.append(list(pos))
                traj_heads.append(list(heads))

        resets_tot = [resets_wall[i] + resets_user[i] for i in range(n)]
        out = {
            "n_users": n,
            "resets_wall": resets_wall,
            "resets_user": resets_user,
            "user_events": user_events,
            "phys_dist": phys_dist,
            "virt_dist": virt_dist,
            "mdbr": [phys_dist[i] / max(resets_tot[i], 1) for i in range(n)],
            "steps": steps,
            "truncated": not all(done),
        }
        if pair_min_series:
            s = sorted(pair_min_series)
            m = len(s)
            out["min_pair_dist"] = s[0]
            out["pair_dist_p1"] = s[int(0.01 * (m - 1))]
            out["pair_dist_p5"] = s[int(0.05 * (m - 1))]
            out["pair_dist_p50"] = s[int(0.50 * (m - 1))]
        if record:
            out["traj"] = traj
            out["traj_heads"] = traj_heads
        return out
