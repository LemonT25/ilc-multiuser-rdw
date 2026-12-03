"""Steppable multi-user simulator with snapshot/restore and intervention hooks.

Frame semantics are a faithful re-implementation of
murdw_sim/multi_sim.MultiUserSimulator.run_episode (Phase 1); with no
interventions the two produce bit-exact identical episodes (verified in
tests/test_cf_coord.py against traj + all counters). The loop is re-hosted
here (rather than refactoring multi_sim) so Phase 1 results stay untouched.

Additions over multi_sim:
  snapshot()/restore()  -- full state capture incl. walker attribute dicts and
      walker rng states (random.Random.getstate()), latch set, counters,
      pending interventions, and *lengths* of the append-only logs (events,
      pair_min_series, traj), which restore truncates. This implements the
      do(i, a) intervention query: snapshot -> apply a -> step T/dt frames ->
      read outcome -> restore. Rollouts therefore never consume the main
      episode's walker rng streams (paired-design requirement).
  Proactive (commanded) reset -- schedule_reset(i, frame, heading): at the
      given frame, user i's move is blocked and the physical heading is set to
      the commanded value (probe-guarded with the same fallback machinery as
      forced resets). Counted in resets_proact[i] -- a commanded reorientation
      interrupts the user exactly like a wall/user reset, so it is included in
      total resets and in the MDbR denominator (honest accounting; the
      coordinator only wins if a commanded reset prevents more than one
      future reset). A pending command is cancelled if the user suffers a
      forced reset first.
  Slow-down (gain intervention) -- set_slow(i, until_frame): translation gain
      forced to the Steinicke max G_T_MAX = 1.26 (physical motion compressed),
      i.e. never outside the perceptual thresholds already used by the
      steering controllers.
  Event log -- self.events: (frame, user, kind) with kind in
      {"wall", "user", "proact"}; one entry per per-user reset increment
      (a pairwise user event contributes two entries), so len(events) equals
      the total reset count. Used for scoring (time-to-first-reset) and for
      the explainable decision records.

Reset semantics, latch, pair statistics: identical to multi_sim (see its
module docstring for the conventions).
"""
import math
import random

from murdw_sim.geometry import wrap_angle
from murdw_sim.simulator import DT, USER_RADIUS
from murdw_sim.multi_sim import (USER_COLLISION_DIST, LATCH_HYST,
                                 RESETTERS, reset_heading, _probe_free)
from murdw_sim.controllers import G_T_MAX


def guarded_heading(env, x, y, h):
    """Probe-guard a commanded heading with the same fallback ladder as
    reset_heading: commanded -> away-from-nearest-surface -> 16-direction scan
    around the commanded heading."""
    cands = [h]
    px, py = env.nearest_surface_point(x, y)
    if (x - px, y - py) != (0.0, 0.0):
        cands.append(math.atan2(y - py, x - px))
    cands += [wrap_angle(h + k * math.pi / 8) for k in range(1, 16)]
    for c in cands:
        if _probe_free(env, x, y, c):
            return c
    return cands[0]


class SteppableSim:
    def __init__(self, env, walkers, controllers, resetter="r2c",
                 user_dist=USER_COLLISION_DIST, dt=DT, max_steps=60_000,
                 spawn_min_sep=None, record=False,
                 avoid_k=0.0, avoid_r=1.5):
        # avoid_k/avoid_r (self-avoiding walkers test): passive
        # user self-avoidance. When avoid_k > 0, each frame a walking user
        # gets a heading repulsion away from neighbours closer than avoid_r
        # (front half-plane only, |bearing| <= 90 deg -- users do not react to
        # people behind them), magnitude avoid_k [rad/s] * sum of linear
        # falloff weights (1 - d/avoid_r), sum clamped to 1. The turn is
        # applied to BOTH the virtual walker heading and the pre-redirect
        # virtual turn dth_v (the user genuinely turns; gains then map it to
        # the physical heading). Stateless and rng-free: determinism,
        # snapshot/restore and do()-rollouts (which therefore model the
        # avoidance) all carry over. avoid_k=0.0 is bit-exact legacy behavior.
        assert resetter in RESETTERS, resetter
        assert len(walkers) == len(controllers)
        self.avoid_k = avoid_k
        self.avoid_r = avoid_r
        self.env = env
        self.walkers = walkers
        self.controllers = controllers
        self.resetter = resetter
        self.user_dist = user_dist
        self.dt = dt
        self.max_steps = max_steps
        self.spawn_min_sep = (spawn_min_sep if spawn_min_sep is not None
                              else max(2.0 * user_dist, 1.0))
        self.record = record
        self.n = len(walkers)

    # ------------------------------------------------------------ lifecycle
    def init_episode(self, seed):
        env, n = self.env, self.n
        self.rngs = [random.Random(f"{seed}:w{i}") for i in range(n)]
        for i, w in enumerate(self.walkers):
            w.reset(self.rngs[i])
        spawn_rng = random.Random(f"{seed}:spawn")
        self.pos = list(env.spawn_positions(n, spawn_rng, margin=USER_RADIUS,
                                            min_sep=self.spawn_min_sep))
        self.heads = [spawn_rng.uniform(-math.pi, math.pi) for _ in range(n)]
        self.done = [False] * n
        self.latched = set()
        self.resets_wall = [0] * n
        self.resets_user = [0] * n
        self.resets_proact = [0] * n
        self.user_events = 0
        self.phys_dist = [0.0] * n
        self.virt_dist = [0.0] * n
        self.pair_min_series = []
        self.events = []          # (frame, user, kind)
        self.pending = {}         # user -> (apply_frame, heading)
        self.slow_until = [0] * n
        self.steps = 0
        self.traj = [] if self.record else None
        self.traj_heads = [] if self.record else None

    @property
    def finished(self):
        return all(self.done)

    # ------------------------------------------------------------ interventions
    def schedule_reset(self, i, frame, heading):
        """Command a proactive reset of user i at `frame` (>= next frame),
        physical heading -> `heading` (guarded at apply time)."""
        self.pending[i] = (frame, heading)

    def set_slow(self, i, until_frame):
        """Force max translation compression (g_T = 1.26) until `until_frame`."""
        self.slow_until[i] = until_frame

    # ------------------------------------------------------------ stepping
    def step_frame(self):
        """Advance one frame (mirrors multi_sim loop body). Returns finished."""
        if self.finished or self.steps >= self.max_steps:
            return True
        self.steps += 1
        env, n = self.env, self.n
        pos, heads, done = self.pos, self.heads, self.done
        d2 = self.user_dist * self.user_dist
        for i in range(n):
            if done[i]:
                continue
            d_v, dth_v, wdone = self.walkers[i].step(self.dt, self.rngs[i])
            x, y = pos[i]
            others = [pos[j] for j in range(n) if j != i]
            pend = self.pending.get(i)
            if pend is not None and pend[0] <= self.steps:
                # commanded reset: block this frame's move, reorient
                del self.pending[i]
                self.resets_proact[i] += 1
                heads[i] = guarded_heading(env, x, y, pend[1])
                self.events.append((self.steps, i, "proact"))
                self.virt_dist[i] += d_v
                if wdone:
                    done[i] = True
                continue
            if self.avoid_k > 0.0:
                acc = 0.0
                for j in range(n):
                    if j == i:
                        continue
                    ddx = pos[j][0] - x
                    ddy = pos[j][1] - y
                    dd = math.sqrt(ddx * ddx + ddy * ddy)
                    if 0.0 < dd < self.avoid_r:
                        beta = wrap_angle(math.atan2(ddy, ddx) - heads[i])
                        if abs(beta) <= math.pi / 2.0:
                            acc -= math.copysign(
                                1.0 - dd / self.avoid_r, beta)
                if acc != 0.0:
                    turn = (self.avoid_k * self.dt
                            * max(-1.0, min(1.0, acc)))
                    dth_v += turn
                    self.walkers[i].heading = wrap_angle(
                        self.walkers[i].heading + turn)
            d_p, dth_p = self.controllers[i].redirect(
                x, y, heads[i], d_v, dth_v, env, others)
            heads[i] = wrap_angle(heads[i] + dth_p)
            if self.slow_until[i] > self.steps and d_p > 0.0:
                d_p = min(d_p, d_v / G_T_MAX)
            if d_p > 0.0:
                nx = x + d_p * math.cos(heads[i])
                ny = y + d_p * math.sin(heads[i])
                if env.collides(nx, ny, margin=USER_RADIUS):
                    self.resets_wall[i] += 1
                    self.events.append((self.steps, i, "wall"))
                    self.pending.pop(i, None)
                    heads[i] = reset_heading(self.resetter, env, x, y,
                                             heads[i], others)
                else:
                    jhit, jd2 = -1, d2
                    for j in range(n):
                        if j == i:
                            continue
                        dd = ((nx - pos[j][0]) ** 2 + (ny - pos[j][1]) ** 2)
                        if dd < jd2:
                            jhit, jd2 = j, dd
                    if jhit < 0:
                        pos[i] = (nx, ny)
                        self.phys_dist[i] += d_p
                    else:
                        pair = frozenset((i, jhit))
                        if pair not in self.latched:
                            self.latched.add(pair)
                            self.user_events += 1
                            self.resets_user[i] += 1
                            self.resets_user[jhit] += 1
                            self.events.append((self.steps, i, "user"))
                            self.events.append((self.steps, jhit, "user"))
                            self.pending.pop(i, None)
                            self.pending.pop(jhit, None)
                            heads[i] = reset_heading(self.resetter, env, x, y,
                                                     heads[i], others)
                            jx, jy = pos[jhit]
                            j_others = [pos[k] for k in range(n) if k != jhit]
                            heads[jhit] = reset_heading(
                                self.resetter, env, jx, jy, heads[jhit],
                                j_others)
                        else:
                            jx, jy = pos[jhit]
                            if ((nx - jx) ** 2 + (ny - jy) ** 2
                                    > (x - jx) ** 2 + (y - jy) ** 2):
                                pos[i] = (nx, ny)
                                self.phys_dist[i] += d_p
            self.virt_dist[i] += d_v
            if wdone:
                done[i] = True

        if n > 1:
            dmin2 = min((pos[i][0] - pos[j][0]) ** 2
                        + (pos[i][1] - pos[j][1]) ** 2
                        for i in range(n) for j in range(i + 1, n))
            self.pair_min_series.append(math.sqrt(dmin2))
            if self.latched:
                rel = (self.user_dist + LATCH_HYST) ** 2
                self.latched = {p for p in self.latched
                                if (lambda a, b:
                                    (pos[a][0] - pos[b][0]) ** 2
                                    + (pos[a][1] - pos[b][1]) ** 2 < rel)
                                (*tuple(p))}
        if self.record:
            self.traj.append(list(pos))
            self.traj_heads.append(list(heads))
        return self.finished

    # ------------------------------------------------------------ snapshot
    def snapshot(self):
        return {
            "steps": self.steps,
            "pos": list(self.pos),
            "heads": list(self.heads),
            "done": list(self.done),
            "latched": set(self.latched),
            "rw": list(self.resets_wall),
            "ru": list(self.resets_user),
            "rp": list(self.resets_proact),
            "ue": self.user_events,
            "pd": list(self.phys_dist),
            "vd": list(self.virt_dist),
            "walk": [dict(w.__dict__) for w in self.walkers],
            "rng": [r.getstate() for r in self.rngs],
            "pending": dict(self.pending),
            "slow": list(self.slow_until),
            "n_events": len(self.events),
            "n_pair": len(self.pair_min_series),
            "n_traj": len(self.traj) if self.record else 0,
        }

    def restore(self, s):
        self.steps = s["steps"]
        self.pos = list(s["pos"])
        self.heads = list(s["heads"])
        self.done = list(s["done"])
        self.latched = set(s["latched"])
        self.resets_wall = list(s["rw"])
        self.resets_user = list(s["ru"])
        self.resets_proact = list(s["rp"])
        self.user_events = s["ue"]
        self.phys_dist = list(s["pd"])
        self.virt_dist = list(s["vd"])
        for w, d in zip(self.walkers, s["walk"]):
            w.__dict__.clear()
            w.__dict__.update(d)
        for r, st in zip(self.rngs, s["rng"]):
            r.setstate(st)
        self.pending = dict(s["pending"])
        self.slow_until = list(s["slow"])
        del self.events[s["n_events"]:]
        del self.pair_min_series[s["n_pair"]:]
        if self.record:
            del self.traj[s["n_traj"]:]
            del self.traj_heads[s["n_traj"]:]

    # ------------------------------------------------------------ results
    def result(self):
        n = self.n
        rt = [self.resets_wall[i] + self.resets_user[i]
              + self.resets_proact[i] for i in range(n)]
        out = {
            "n_users": n,
            "resets_wall": self.resets_wall,
            "resets_user": self.resets_user,
            "resets_proact": self.resets_proact,
            "resets_total": rt,
            "user_events": self.user_events,
            "phys_dist": self.phys_dist,
            "virt_dist": self.virt_dist,
            "mdbr": [self.phys_dist[i] / max(rt[i], 1) for i in range(n)],
            "steps": self.steps,
            "truncated": not self.finished,
            "events": list(self.events),
        }
        if self.pair_min_series:
            s = sorted(self.pair_min_series)
            m = len(s)
            out["min_pair_dist"] = s[0]
            out["pair_dist_p1"] = s[int(0.01 * (m - 1))]
            out["pair_dist_p5"] = s[int(0.05 * (m - 1))]
            out["pair_dist_p50"] = s[int(0.50 * (m - 1))]
        if self.record:
            out["traj"] = self.traj
            out["traj_heads"] = self.traj_heads
        return out

    def run_episode(self, seed, record=None):
        """Drop-in equivalent of MultiUserSimulator.run_episode (no coord)."""
        if record is not None:
            self.record = record
        self.init_episode(seed)
        while not self.step_frame():
            pass
        return self.result()
