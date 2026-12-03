"""Coordinator variants for the revision experiments. Implemented as mixins
over cf_coord.CFCoordinator / phase3.PredCFCoordinator; earlier code is not
modified, and with delay 0 / no limit the behaviour is bit-identical to the
parent class (checked in tests7.py).

DelayMixin  (tracking updates during a rollout, delay
             between selecting and applying an intervention):
  A decision computed from the state at frame f only takes effect at frame
  f + D (D = delay in frames, D <= one decision cycle).
    policy "late"  : the coordinator plans as if actuation were immediate;
                     the command arrives D frames later and is applied as
                     is (commanded reset: now, with the stale heading;
                     direction-only choice: dropped when its frame has
                     passed; slow: one cycle from arrival).
    policy "aware" : the known latency is part of the query: every candidate
                     is evaluated as applied at f + D (reset heading chosen
                     at the position predicted for f + D; direction-only
                     choices are owned for events in (f+D, f+D+cycle]).

LimitMixin  (limits on repeated resets):
    cool=T : a user who received a commanded reset in the last T seconds is
             not eligible for another commanded (early) reset; direction
             choices for resets that would happen anyway and slow remain.
    cap=k  : a user whose reset count so far exceeds the mean of the other
             users by >= k is not eligible for a commanded (early) reset.
"""
import copy

from cf_coord.coordinator import CFCoordinator
from phase3.coord_pred import PredCFCoordinator


class DelayMixin:
    def _init_delay(self, delay_s, policy):
        sim = self.sim
        self.Df = int(round(delay_s / sim.dt))
        assert 0 <= self.Df <= self.Cf
        assert policy in ("late", "aware")
        self.policy = policy
        self._queue = []          # (due_frame, cand)   [late]
        self._slow_sched = {}     # user -> (start, until)   [aware]
        self._in_roll = 0
        self.stale_dropped = 0
        if self.Df > 0:
            orig = sim.step_frame

            def step():
                self._tick()
                return orig()
            sim.step_frame = step

    def _tick(self):
        sim = self.sim
        if self._slow_sched:
            for u, (st, un) in list(self._slow_sched.items()):
                if sim.steps >= st:
                    sim.set_slow(u, un)
                    del self._slow_sched[u]
        if self._in_roll or not self._queue:
            return
        keep = []
        for due, c in self._queue:
            if sim.steps < due:
                keep.append((due, c))
                continue
            u = c["user"]
            if c["type"] == "slow":
                sim.set_slow(u, sim.steps + self.Cf)
            elif c["type"] == "reset_now":
                if not sim.done[u]:
                    sim.schedule_reset(u, sim.steps + 1, c["heading"])
            else:                                   # reset_at
                if c["at"] > sim.steps and not sim.done[u]:
                    sim.schedule_reset(u, c["at"], c["heading"])
                else:
                    self.stale_dropped += 1
        self._queue = keep

    def _rollout(self, apply_fn=None, want_traj=False):
        if self.Df == 0:
            return super()._rollout(apply_fn, want_traj)
        saved = dict(self._slow_sched)
        self._in_roll += 1
        try:
            return super()._rollout(apply_fn, want_traj)
        finally:
            self._in_roll -= 1
            self._slow_sched = saved

    def _decide(self):
        if self.Df > 0:
            self._tick()          # D == cycle: arrivals precede the decision
        return super()._decide()

    def _candidates(self, u, ev_f, frame, traj):
        if self.Df == 0 or self.policy == "late":
            return super()._candidates(u, ev_f, frame, traj)
        sim, p, D = self.sim, self.p, self.Df
        out = []
        px, py = self._predict_pos(traj, u, D)
        pothers = [self._predict_pos(traj, j, D)
                   for j in range(sim.n) if j != u]
        for h in self._dir_candidates(px, py, sim.heads[u], pothers):
            out.append(dict(type="reset_now", user=u, heading=h,
                            at=frame + D + 1))
        if ev_f is not None and frame + D < ev_f <= frame + D + self.Cf:
            qx, qy = self._predict_pos(traj, u, ev_f - frame)
            qothers = [self._predict_pos(traj, j, ev_f - frame)
                       for j in range(sim.n) if j != u]
            for h in self._dir_candidates(qx, qy, sim.heads[u], qothers):
                out.append(dict(type="reset_at", user=u, heading=h, at=ev_f))
        if p["slow_cand"]:
            out.append(dict(type="slow", user=u, start=frame + D,
                            until=frame + D + self.Cf))
        return out

    def _apply(self, s, cand, count=False):
        if self.Df == 0:
            return super()._apply(s, cand, count)
        if self.policy == "aware":
            if cand["type"] == "slow":
                self._slow_sched[cand["user"]] = (cand["start"],
                                                  cand["until"])
                if count:
                    self.stats["interv_slow"] += 1
                return
            return super()._apply(s, cand, count)
        # late: rollouts plan with immediate actuation; the real command is
        # queued and arrives D frames later
        if not count:
            return super()._apply(s, cand, count)
        self._queue.append((self.sim.steps + self.Df, dict(cand)))
        k = {"slow": "interv_slow", "reset_now": "interv_now",
             "reset_at": "interv_at"}[cand["type"]]
        self.stats[k] += 1


class LimitMixin:
    def _init_limit(self, cool_s=0.0, cap=None):
        self.cool_f = int(round(cool_s / self.sim.dt))
        self.cap = cap
        self._last_cmd = {}
        self.limit_blocked = 0

    def _eligible(self, u, frame):
        sim = self.sim
        if self.cool_f and u in self._last_cmd \
                and frame - self._last_cmd[u] < self.cool_f:
            return False
        if self.cap is not None and sim.n > 1:
            rt = [sim.resets_wall[i] + sim.resets_user[i]
                  + sim.resets_proact[i] for i in range(sim.n)]
            others = (sum(rt) - rt[u]) / (sim.n - 1)
            if rt[u] - others >= self.cap:
                return False
        return True

    def _candidates(self, u, ev_f, frame, traj):
        out = super()._candidates(u, ev_f, frame, traj)
        if (self.cool_f or self.cap is not None) \
                and not self._eligible(u, frame):
            n0 = len(out)
            out = [c for c in out if c["type"] != "reset_now"]
            self.limit_blocked += (n0 != len(out))
        return out

    def _apply(self, s, cand, count=False):
        if count and cand["type"] == "reset_now":
            self._last_cmd[cand["user"]] = self.sim.steps
        return super()._apply(s, cand, count)


class DelayCFC(DelayMixin, CFCoordinator):
    def __init__(self, sim, delay=0.0, policy="aware", **params):
        CFCoordinator.__init__(self, sim, mode="full", **params)
        self._init_delay(delay, policy)


class DelayPredCFC(DelayMixin, PredCFCoordinator):
    def __init__(self, sim, predictor, delay=0.0, policy="aware", **params):
        PredCFCoordinator.__init__(self, sim, predictor, **params)
        self._init_delay(delay, policy)


class LimitCFC(LimitMixin, CFCoordinator):
    def __init__(self, sim, cool=0.0, cap=None, **params):
        CFCoordinator.__init__(self, sim, mode="full", **params)
        self._init_limit(cool, cap)
