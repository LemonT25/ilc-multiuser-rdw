"""Independent predictive resets driven by a REAL predictor (equal-predictor
control for the coordination increment).

Until now the independent arm existed only with simulator-exact prediction
(cf_coord mode "independent", eval2/compare.npz), so "coordinator with a
learned predictor vs independent arm" mixed two things: coordination and
prediction error. This class is the independent arm behind the SAME
predictor seam as phase3.PredCFCoordinator:

  * one prediction per decision cycle; MAINTAIN rollout with all users as
    ghosts -> gate and conflicted users (identical to PredCFCoordinator);
  * each conflicted user u decides alone, exactly as cf_coord mode
    "independent" (_decide_local): own candidates, at most 5 candidate
    rollouts, score = own resets + own time-to-first-reset only, apply the
    own best if it beats the own baseline by `margin`; no ordering, no
    joint score, no responsibility term;
  * in u's rollouts u steps with real dynamics and everyone else is a ghost
    (the predictor seam); the baseline is a null rollout with the same
    real/ghost split (same convention as PredCFCoordinator).
"""
import time

from cf_coord.coordinator import gini
from phase3.coord_pred import PredCFCoordinator


class PredIndepCoordinator(PredCFCoordinator):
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

        events_m, pair_m, traj = self._rollout_g(frozenset(), want_traj=True)
        forced = [(f, u, k) for (f, u, k) in events_m if k != "proact"]
        first_f = forced[0][0] if forced else None
        self.clean_until = first_f if forced else frame + self.Hf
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

        to_apply = []
        for (u, ev_f) in conflict:
            R = frozenset((u,))
            ev0, _pm, _ = self._rollout_g(R)
            J_base, _ = self._score_own(ev0, frame, u)
            best, n_roll = None, 0
            for cand in self._candidates(u, ev_f, frame, traj):
                if n_roll >= 5:
                    break
                n_roll += 1
                ev, _pm, _ = self._rollout_g(
                    R, apply_fn=lambda s, c=cand: self._apply(s, c))
                J, _det = self._score_own(ev, frame, u)
                if best is None or J < best[0]:
                    best = (J, cand)
            if best is not None and best[0] < J_base - p["margin"]:
                to_apply.append(best[1])
        for cand in to_apply:
            self._apply(sim, cand, count=True)
        if to_apply:
            self.clean_until = frame
