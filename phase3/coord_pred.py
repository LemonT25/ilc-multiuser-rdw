"""CF-Coordinator over a real predictor (Phase 3).

Subclasses cf_coord.CFCoordinator (mode "full" only). Differences from the
oracle coordinator, all confined to where futures come from:

  1. Once per decision cycle the predictor supplies every user's future
     trajectory (31 x 2 @10 Hz). All rollouts of that cycle reuse it.
  2. MAINTAIN rollout: ALL users are ghosts (pure prediction) -- gate,
     conflict detection, reset_at positions, FeAR debt.
  3. Scoring rollouts: the conflicted users R (intervention targets) step
     with real dynamics, everyone else stays a ghost (the predictor seam of
     cf_coord/predictor.py). A "null" rollout (R real, no intervention) is
     the greedy baseline, so candidate-vs-baseline comparisons hold the
     real/ghost split fixed -- J differences isolate the intervention, not
     the predictor-vs-sim mismatch on the target user.
  4. If the greedy re-roll surfaces a new conflicted user, R grows and the
     baseline is re-rolled with the same R (comparability preserved).

Budget: predictor arms spend 1 extra rollout per acting cycle (the null
baseline), so max_rollouts is raised by 1 vs the oracle arm to keep the
candidate budget identical (documented in the phase report).

The target users' own future intent still comes from the walker model inside
the rollout (exact dynamics) -- the predictor replaces the OTHER users'
futures, per the seam contract. The paper states this: prediction quality is
probed on others_traj; the intervention response of the target is simulated
with the system's own user model.
"""
import math
import time

from cf_coord.coordinator import CFCoordinator, gini


class PredCFCoordinator(CFCoordinator):
    def __init__(self, sim, predictor, log_decisions=False, **params):
        super().__init__(sim, mode="full", log_decisions=log_decisions,
                         **params)
        self.predictor = predictor

    # ------------------------------------------------------------ episode
    def run_episode(self, seed):
        sim = self.sim
        sim.record = True                      # pose history for features
        sim.init_episode(seed)
        self.predictor.begin_episode(sim, seed)
        n = sim.n
        self.debt = [0.0] * n
        self.decisions = [] if self.log_decisions else None
        self.clean_until = -1
        st = self.stats = dict(cycles=0, skipped=0, rollouts=0, interv_now=0,
                               interv_at=0, interv_slow=0, decide_time=0.0,
                               fear_time=0.0, fear_evals=0,
                               pred_time=0.0, pred_calls=0)
        while not sim.finished and sim.steps < sim.max_steps:
            if sim.steps % self.Cf == 0:
                t0 = time.perf_counter()
                self._decide()
                st["decide_time"] += time.perf_counter() - t0
            sim.step_frame()
        out = sim.result()
        out["gini_resets"] = gini(out["resets_total"])
        out["fear_debt"] = list(self.debt)
        out.update({f"coord_{k}": v for k, v in st.items()})
        out["coord_time_per_frame"] = st["decide_time"] / max(out["steps"], 1)
        if self.log_decisions:
            out["decisions"] = self.decisions
        return out

    # ------------------------------------------------------------ rollouts
    def _rollout_g(self, real_set, apply_fn=None, want_traj=False):
        """do() query with ghosts: users outside real_set follow the cycle's
        predicted trajectories; real_set keeps exact dynamics."""
        sim = self.sim
        ghosts = {i: t for i, t in self._gtrajs.items() if i not in real_set}
        speeds = {i: self._gspeeds[i] for i in ghosts}

        def wrapped(s):
            s.set_ghosts(ghosts, speeds)
            if apply_fn is not None:
                apply_fn(s)

        try:
            return self._rollout(apply_fn=wrapped, want_traj=want_traj)
        finally:
            sim.clear_ghosts()

    # ------------------------------------------------------------ decision
    def _decide(self):
        sim, p, st = self.sim, self.p, self.stats
        st["cycles"] += 1
        frame = sim.steps
        if frame + self.Af < self.clean_until:
            st["skipped"] += 1
            return
        t0 = time.perf_counter()
        self._gtrajs, self._gspeeds = self.predictor.predict(sim)
        st["pred_time"] += time.perf_counter() - t0
        st["pred_calls"] += 1

        # MAINTAIN: all ghosts (pure prediction)
        events_m, pair_m, traj = self._rollout_g(frozenset(), want_traj=True)
        J_m, det_m = self._score(events_m, pair_m, frame)
        forced = [(f, u, k) for (f, u, k) in events_m if k != "proact"]
        first_f = forced[0][0] if forced else None
        self.clean_until = first_f if forced else frame + self.Hf

        if p["w_fear"] > 0:
            self._update_debt(traj)

        if first_f is None or first_f - frame > self.Af:
            return

        seen, conflict = set(), []
        for (f, u, k) in forced:
            if f - frame > self.Af:
                break
            if u not in seen and not sim.done[u]:
                seen.add(u)
                conflict.append((u, f))
        conflict = conflict[:p["max_users"]]
        if not conflict:
            return
        R = {u for (u, _f) in conflict}

        budget = [p["max_rollouts"] - 1]
        # null baseline: same real/ghost split as the candidates
        budget[0] -= 1
        ev0, pm0, _ = self._rollout_g(R)
        cur_J, cur_det = self._score(ev0, pm0, frame)

        applied = []
        record = dict(frame=frame, t=round(frame * sim.dt, 2),
                      maintain=det_m, null=cur_det,
                      debt=[round(d, 2) for d in self.debt],
                      cands=[], chosen=[], skipped_cands=0)
        for _pass in range(p["max_interv"]):
            best = None
            for (u, ev_f) in conflict:
                if any(a["user"] == u for a in applied):
                    continue
                for cand in self._candidates(u, ev_f, frame, traj):
                    if budget[0] <= 0:
                        record["skipped_cands"] += 1
                        continue
                    budget[0] -= 1
                    apply_all = applied + [cand]
                    ev, pm, _ = self._rollout_g(
                        R, apply_fn=lambda s, aa=apply_all: [
                            self._apply(s, a) for a in aa])
                    J, det = self._score(ev, pm, frame)
                    J_eff = J
                    if cand["type"] != "slow" and p["w_fear"] > 0:
                        tot = sum(self.debt) + 1e-9
                        J_eff = J - p["w_fear"] * self.debt[u] / tot
                    det.update(user=u, type=cand["type"],
                               dir_deg=(round(math.degrees(cand["heading"]))
                                        if "heading" in cand else None),
                               at=cand.get("at"), J_eff=round(J_eff, 3))
                    record["cands"].append(det)
                    if best is None or J_eff < best[0]:
                        best = (J_eff, J, cand, det)
            if best is None or best[0] >= cur_J - p["margin"]:
                break
            J_eff, J, cand, det = best
            applied.append(cand)
            record["chosen"].append(det)
            cur_J = J
            if len(applied) < p["max_interv"] and budget[0] > 0:
                budget[0] -= 1
                ev, pm, _ = self._rollout_g(
                    R, apply_fn=lambda s: [self._apply(s, a)
                                           for a in applied])
                cur_J, _ = self._score(ev, pm, frame)
                forced2 = [(f, u, k) for (f, u, k) in ev if k != "proact"
                           and f - frame <= self.Af]
                seen2 = {a["user"] for a in applied}
                conflict = []
                for (f, u, k) in forced2:
                    if u not in seen2 and not sim.done[u]:
                        seen2.add(u)
                        conflict.append((u, f))
                conflict = conflict[:p["max_users"]]
                if not conflict:
                    break
                new = {u for (u, _f) in conflict} - R
                if new and budget[0] > 0:
                    # real/ghost split changed: re-roll the baseline with
                    # the same enlarged R for comparability
                    R = R | new
                    budget[0] -= 1
                    ev, pm, _ = self._rollout_g(
                        R, apply_fn=lambda s: [self._apply(s, a)
                                               for a in applied])
                    cur_J, _ = self._score(ev, pm, frame)
            else:
                break
        for cand in applied:
            self._apply(sim, cand, count=True)
        if applied:
            self.clean_until = frame
        if self.decisions is not None and (applied or record["cands"]):
            record["applied"] = [c["type"] for c in applied]
            self.decisions.append(record)
