"""MARR-style learned-resetter simulator hook (Phase 4).

MARR (arXiv 2306.11433) has no public code; this is our re-implementation of
its MRC *interface* on our simulator, clearly labelled as such in the paper.

PolicyResetSim mirrors cf_coord.stepsim.SteppableSim frame semantics exactly
(bit-exact with policy=None, tested in test_marl_sim.py) but routes every
reset direction decision through a policy object instead of the fixed
r2c/r2g rules:

  action    -- at reset trigger (wall or user), the policy picks the new
               physical heading within +-pi/2 of a reference angle; per the
               MARR spec we use K=16 discrete bins. Reference angle =
               heading + pi (the natural 2:1-turn turn-around direction; at a
               wall hit this points back into the free half-plane).
               The chosen heading passes through the SAME probe-guard ladder
               as the fixed resetters (guarded_heading: commanded ->
               away-from-nearest-surface -> 16-direction scan), so no arm
               gets extra safety machinery. Guard overrides are counted.
  state     -- normalized poses of all users (self + up to MAX_OTHERS=3
               nearest others, distance-sorted, mask+done flags; 3 = the
               maximum seen in training with 2-4 users, so higher user
               counts at eval time are a generalization test), trigger kind,
               room half-size. Critic additionally sees pooled statistics
               over ALL others (CTDE: centralized value, decentralized
               actor).
  reward    -- per decision (event-driven semi-MDP): -1 per reset
               + w_d * physical distance walked before the user's next reset
               + w_v * forward visible-area fraction after the reset
               (ray fan +-60 deg, 15 rays, 4 m range; walls, obstacles and
               other users block). Matches the MARR reward spec
               (eval/marr_reference.md); w_d, w_v are swept and logged
               (MARR gives no coefficients).

Determinism: the policy consumes NO python random state (torch generators
only), so walker rng streams and hence virtual paths are identical to all
other arms for the same episode seed (paired design; tested).
"""
import math

from murdw_sim.geometry import wrap_angle
from murdw_sim.simulator import USER_RADIUS
from murdw_sim.multi_sim import reset_heading, LATCH_HYST
from cf_coord.stepsim import SteppableSim, guarded_heading

K_ACTIONS = 16
MAX_OTHERS = 3
OBS_DIM = 9 + 7 * MAX_OTHERS        # 30
STATE_DIM = OBS_DIM + 5             # 35

VIS_RAYS = 15
VIS_HALF_FAN = math.radians(60.0)
VIS_RANGE = 4.0
VIS_STEP = 0.2
VIS_USER_R = 0.5                    # user blocking radius = reset threshold


def action_heading(cur_heading, a):
    """Physical heading for discrete action a in [0, K): reference angle
    (heading + pi) plus a bin-centered offset in (-pi/2, pi/2)."""
    ref = wrap_angle(cur_heading + math.pi)
    off = -0.5 * math.pi + math.pi * (a + 0.5) / K_ACTIONS
    return wrap_angle(ref + off)


def forward_visible_fraction(env, x, y, heading, others):
    """Fraction of the forward ray fan that is free space (see module doc)."""
    n_steps = int(round(VIS_RANGE / VIS_STEP))
    r2 = VIS_USER_R * VIS_USER_R
    tot = 0.0
    for k in range(VIS_RAYS):
        a = heading - VIS_HALF_FAN + 2.0 * VIS_HALF_FAN * k / (VIS_RAYS - 1)
        ca, sa = math.cos(a), math.sin(a)
        free = VIS_RANGE
        for s in range(1, n_steps + 1):
            d = VIS_STEP * s
            px, py = x + d * ca, y + d * sa
            if env.collides(px, py, margin=USER_RADIUS) or any(
                    (px - ox) ** 2 + (py - oy) ** 2 < r2 for ox, oy in others):
                free = d - VIS_STEP
                break
        tot += free / VIS_RANGE
    return tot / VIS_RAYS


def build_obs(sim, i, kind):
    """Per-agent observation at a reset decision. Returns (obs, others_all)
    with others_all = [(dist, dx, dy, heading, done), ...] for ALL j != i
    (done users remain physical obstacles and stay in the state)."""
    env = sim.env
    half = env.half
    x, y = sim.pos[i]
    h = sim.heads[i]
    px, py = env.nearest_surface_point(x, y)
    dsurf = math.hypot(x - px, y - py)
    obs = [x / half, y / half, math.cos(h), math.sin(h),
           1.0 if kind == "wall" else 0.0,
           1.0 if kind == "user" else 0.0,
           half / 10.0, min(dsurf, 2.0) / 2.0, dsurf / half]
    others = []
    for j in range(sim.n):
        if j == i:
            continue
        ox, oy = sim.pos[j]
        others.append((math.hypot(ox - x, oy - y), ox - x, oy - y,
                       sim.heads[j], 1.0 if sim.done[j] else 0.0))
    others.sort(key=lambda t: t[0])
    for k in range(MAX_OTHERS):
        if k < len(others):
            d, dx, dy, oh, dn = others[k]
            obs += [1.0, dx / half, dy / half, d / (2.0 * half),
                    math.cos(oh), math.sin(oh), dn]
        else:
            obs += [0.0] * 7
    return obs, others


def build_state(sim, obs, others):
    """Centralized-critic state: obs + pooled stats over ALL others."""
    half = sim.env.half
    if others:
        m = len(others)
        mdx = sum(o[1] for o in others) / m / half
        mdy = sum(o[2] for o in others) / m / half
        mdist = sum(o[0] for o in others) / m / (2.0 * half)
        mind = min(o[0] for o in others) / (2.0 * half)
    else:
        mdx = mdy = mdist = mind = 0.0
    return obs + [len(others) / 8.0, mdx, mdy, mdist, mind]


class PolicyResetSim(SteppableSim):
    """SteppableSim with reset directions delegated to a policy.

    policy protocol:
      heading = policy.choose(sim, i, kind)   # raw commanded heading
      policy.applied(sim, i, final_heading)   # after probe-guard (optional)
    policy=None falls back to the fixed resetter (bit-exact with SteppableSim,
    used by the equivalence test).
    """

    def __init__(self, *args, policy=None, **kw):
        super().__init__(*args, **kw)
        self.policy = policy

    def init_episode(self, seed):
        super().init_episode(seed)
        self.guard_overrides = 0
        self.n_decisions = 0

    def _reset_dir(self, i, kind, others):
        x, y = self.pos[i]
        if self.policy is None:
            return reset_heading(self.resetter, self.env, x, y,
                                 self.heads[i], others)
        raw = self.policy.choose(self, i, kind)
        final = guarded_heading(self.env, x, y, raw)
        self.n_decisions += 1
        if abs(wrap_angle(final - raw)) > 1e-9:
            self.guard_overrides += 1
        applied = getattr(self.policy, "applied", None)
        if applied is not None:
            applied(self, i, final)
        return final

    # ------------------------------------------------------------------
    # Frame loop: verbatim copy of SteppableSim.step_frame with the three
    # reset_heading(...) call sites replaced by self._reset_dir(...).
    # Equivalence with the parent loop is enforced by test_marl_sim.py.
    # ------------------------------------------------------------------
    def step_frame(self):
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
                del self.pending[i]
                self.resets_proact[i] += 1
                heads[i] = guarded_heading(env, x, y, pend[1])
                self.events.append((self.steps, i, "proact"))
                self.virt_dist[i] += d_v
                if wdone:
                    done[i] = True
                continue
            d_p, dth_p = self.controllers[i].redirect(
                x, y, heads[i], d_v, dth_v, env, others)
            heads[i] = wrap_angle(heads[i] + dth_p)
            from murdw_sim.controllers import G_T_MAX
            if self.slow_until[i] > self.steps and d_p > 0.0:
                d_p = min(d_p, d_v / G_T_MAX)
            if d_p > 0.0:
                nx = x + d_p * math.cos(heads[i])
                ny = y + d_p * math.sin(heads[i])
                if env.collides(nx, ny, margin=USER_RADIUS):
                    self.resets_wall[i] += 1
                    self.events.append((self.steps, i, "wall"))
                    self.pending.pop(i, None)
                    heads[i] = self._reset_dir(i, "wall", others)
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
                            heads[i] = self._reset_dir(i, "user", others)
                            jx, jy = pos[jhit]
                            j_others = [pos[k] for k in range(n) if k != jhit]
                            heads[jhit] = self._reset_dir(jhit, "user",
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

    def result(self):
        out = super().result()
        out["n_decisions"] = getattr(self, "n_decisions", 0)
        out["guard_overrides"] = getattr(self, "guard_overrides", 0)
        return out
