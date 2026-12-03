"""GhostSim: SteppableSim whose rollouts can replace users by "ghosts" that
follow externally supplied (predicted) trajectories.

Implements the predictor seam documented in cf_coord/predictor.py: inside a
do() query the OTHER users' futures come from a predictor, while the
intervention-target users keep the exact dynamics (walker + controller +
reset machinery, rng snapshot/restored as in Phase 2).

Ghost semantics (documented approximations, identical for every predictor arm
including the ghost-oracle arm, so arm differences isolate prediction quality):
  - A ghost moves along its predicted trajectory (10 Hz points, linearly
    interpolated to 50 Hz). Its heading is the along-track direction.
  - Events keep the real machinery: a predicted step into a wall/obstacle is
    a WALL reset (heading from the real resetter, move blocked); stepping
    within user_dist of any user is a pairwise USER reset for both (latch
    rules unchanged); a pending commanded reset fires as PROACT exactly like
    the real path. Every event is logged in self.events as usual.
  - After its first event a ghost's stale trajectory is invalid (predictors
    are trained on reset-free futures; phase2a sec 7(a)); it continues at its
    mean predicted speed along the post-reset heading (constant velocity, the
    known-resetter continuation), still event-checked.
  - A ghost with > MAX_GHOST_EVENTS events in one rollout freezes (storm
    guard; frozen ghosts still repel/collide as static bodies).
  - Ghosts never consume walker rng and never advance phys/virt distance
    (their outcome fields are discarded by restore anyway; only events and
    positions feed the coordinator's scores).

With no ghosts installed, step_frame must be bit-identical to SteppableSim
(checked in tests_p3): the main episode always runs ghost-free.

Additions for the predictors' input pipeline: self.mlog logs each frame's
per-user virtual motion (d_v, dth_v) -- the gains the RDW system itself
applies, i.e. legitimate bookkeeping, phase2a recovered the same quantity by
exact inversion. Append-only with snapshot/restore truncation like the other
logs. Pose history comes from record=True (traj/traj_heads).
"""
import math

from murdw_sim.geometry import wrap_angle
from murdw_sim.simulator import USER_RADIUS
from murdw_sim.multi_sim import LATCH_HYST, reset_heading
from murdw_sim.controllers import G_T_MAX
from cf_coord.stepsim import SteppableSim, guarded_heading

MAX_GHOST_EVENTS = 6


class GhostSim(SteppableSim):
    def init_episode(self, seed):
        super().init_episode(seed)
        self.mlog = []
        self.ghosts = {}        # user -> dict(mode, traj, speed, f0, events)

    # ------------------------------------------------------------ ghosts
    def set_ghosts(self, trajs, speeds):
        """trajs: {user: (T+1, 2) room-frame 10 Hz positions, [0] = current};
        speeds: {user: mean predicted speed m/s}. Active until clear_ghosts."""
        self.ghosts = {
            i: dict(mode="traj", traj=trajs[i], speed=speeds[i],
                    f0=self.steps, events=0)
            for i in trajs}

    def clear_ghosts(self):
        self.ghosts = {}

    # ------------------------------------------------------------ snapshot
    def snapshot(self):
        s = super().snapshot()
        s["n_mlog"] = len(self.mlog)
        return s

    def restore(self, s):
        super().restore(s)
        del self.mlog[s["n_mlog"]:]

    # ------------------------------------------------------------ stepping
    def _ghost_step(self, i, mrow):
        env, n, pos, heads, done = self.env, self.n, self.pos, self.heads, \
            self.done
        g = self.ghosts[i]
        if g["events"] > MAX_GHOST_EVENTS:      # storm guard: frozen
            return
        x, y = pos[i]
        pend = self.pending.get(i)
        if pend is not None and pend[0] <= self.steps:
            del self.pending[i]
            self.resets_proact[i] += 1
            heads[i] = guarded_heading(env, x, y, pend[1])
            self.events.append((self.steps, i, "proact"))
            g["mode"] = "cv"
            g["events"] += 1
            return
        if g["mode"] == "traj":
            traj = g["traj"]
            t = (self.steps - g["f0"]) / 5.0
            i0 = int(t)
            if i0 >= len(traj) - 1:
                nx, ny = traj[-1]
            else:
                fr = t - i0
                nx = traj[i0][0] * (1.0 - fr) + traj[i0 + 1][0] * fr
                ny = traj[i0][1] * (1.0 - fr) + traj[i0 + 1][1] * fr
            dx, dy = nx - x, ny - y
            if dx * dx + dy * dy > 1e-18:
                heads[i] = math.atan2(dy, dx)
        else:
            step = g["speed"] * self.dt
            nx = x + step * math.cos(heads[i])
            ny = y + step * math.sin(heads[i])
            dx, dy = nx - x, ny - y
        if dx * dx + dy * dy <= 1e-18:
            return
        others = [pos[j] for j in range(n) if j != i]
        if env.collides(nx, ny, margin=USER_RADIUS):
            self.resets_wall[i] += 1
            self.events.append((self.steps, i, "wall"))
            self.pending.pop(i, None)
            heads[i] = reset_heading(self.resetter, env, x, y, heads[i],
                                     others)
            g["mode"] = "cv"
            g["events"] += 1
            return
        d2 = self.user_dist * self.user_dist
        jhit, jd2 = -1, d2
        for j in range(n):
            if j == i:
                continue
            dd = (nx - pos[j][0]) ** 2 + (ny - pos[j][1]) ** 2
            if dd < jd2:
                jhit, jd2 = j, dd
        if jhit < 0:
            pos[i] = (nx, ny)
            return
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
            heads[i] = reset_heading(self.resetter, env, x, y, heads[i],
                                     others)
            g["mode"] = "cv"
            g["events"] += 1
            jx, jy = pos[jhit]
            j_others = [pos[k] for k in range(n) if k != jhit]
            heads[jhit] = reset_heading(self.resetter, env, jx, jy,
                                        heads[jhit], j_others)
            gj = self.ghosts.get(jhit)
            if gj is not None:
                gj["mode"] = "cv"
                gj["events"] += 1
        else:
            jx, jy = pos[jhit]
            if ((nx - jx) ** 2 + (ny - jy) ** 2
                    > (x - jx) ** 2 + (y - jy) ** 2):
                pos[i] = (nx, ny)

    def step_frame(self):
        """Parent loop body + ghost branch + mlog. Bit-identical to
        SteppableSim.step_frame when self.ghosts is empty (tested)."""
        if self.finished or self.steps >= self.max_steps:
            return True
        self.steps += 1
        env, n = self.env, self.n
        pos, heads, done = self.pos, self.heads, self.done
        d2 = self.user_dist * self.user_dist
        mrow = [(0.0, 0.0)] * n
        for i in range(n):
            if done[i]:
                continue
            if i in self.ghosts:
                self._ghost_step(i, mrow)
                continue
            d_v, dth_v, wdone = self.walkers[i].step(self.dt, self.rngs[i])
            mrow[i] = (d_v, dth_v)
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
                            gj = self.ghosts.get(jhit)
                            if gj is not None:
                                gj["mode"] = "cv"
                                gj["events"] += 1
                        else:
                            jx, jy = pos[jhit]
                            if ((nx - jx) ** 2 + (ny - jy) ** 2
                                    > (x - jx) ** 2 + (y - jy) ** 2):
                                pos[i] = (nx, ny)
                                self.phys_dist[i] += d_p
            self.virt_dist[i] += d_v
            if wdone:
                done[i] = True

        self.mlog.append(mrow)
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
