"""CF-Coordinator: counterfactual reset coordination for multi-user RDW.

Every decision cycle (default 0.5 s) the coordinator runs do(i, a)
intervention queries on the shared simulator via snapshot/restore:

  1. MAINTAIN rollout: snapshot, roll the full simulator forward H = 3 s with
     no new intervention, read the predicted events (wall/user resets,
     per-user first-reset time, min pair distance), restore. Other users'
     futures come from the *deterministic Phase-1 walker model* rolled through
     the real dynamics -- i.e. an oracle predictor (the sim is deterministic).
     The interface seam for the Paper-1 Phi+residual predictor is
     predictor.OthersPredictor (see that module); results here are therefore
     an upper bound w.r.t. prediction quality, stated honestly in the paper.
  2. Gate: if no predicted reset within the acting horizon (1.5 s), do
     nothing (and skip whole cycles while the previous clean prediction is
     still valid -- valid because the sim is deterministic and no
     intervention was applied).
  3. Candidates, for each conflicted user i (users appearing in predicted
     events within the acting horizon, earliest first, capped):
       reset_now(theta)  -- commanded reset immediately, candidate headings
                            {R2C dir, R2G dir, away-from-nearest-partner},
                            deduplicated, probe-guarded;
       reset_at(theta)   -- same headings evaluated at the *predicted* state
                            of i at its first predicted event frame (pure
                            direction choice, no timing advance; only when
                            that frame falls before the next decision cycle,
                            otherwise a later cycle will own it);
       slow              -- translation gain forced to G_T_MAX for one cycle
                            (within perceptual thresholds, zero reset cost).
     Each candidate is scored by its own do-rollout (same H, same window).
  4. Joint score (lower is better), computed over the rollout window:
       J = (sum of ALL predicted resets incl. the commanded one)
           + w_tti  * sum_u max(0, 1 - t_first_forced_reset(u)/H)
           + w_dist * max(0, (1 m - min_pair_dist)/1 m)
     Selection additionally subtracts a responsibility bonus
       J_eff = J - w_fear * debt_share(i)
     for reset-type interventions on user i, where debt is the time-integral
     of freeze-counterfactual FeAR (feasible-space reduction j -> others,
     murdw_sim.feasible) accumulated over the episode: users who have taken
     more feasible space from others are preferred when someone must reset
     ("who owes, pays first"). Freeze CF per Phase-1: standing still incurs
     no debt; wall-absorbed constraints attribute no inter-user debt, which
     is exactly why J combines V-type terms (resets/min-dist) with
     time-to-infeasible instead of relying on FeAR alone.
  5. Combinatorial part: greedy sequential search -- apply the best improving
     intervention (must beat MAINTAIN by `margin`), then re-roll and repeat
     for a remaining conflicted user, up to `max_interv` per cycle, within a
     per-cycle rollout budget (reported).
  6. Every decision appends an explainable record: who/when/why with the
     per-candidate score breakdown.

Modes (single implementation, flags -- used for the comparison arms and the
ablations; all share the same rollout machinery and budget accounting):
  full        -- everything above.
  no_fear     -- (a) w_fear = 0; selection ignores responsibility debt.
  local       -- (b) no ordering/coordination: every conflicted user evaluates
                 its own candidates against the same MAINTAIN rollout and
                 applies its own best independently (no cap, no greedy
                 re-rolling, no cross-conditioning); scoring still joint.
  no_timing   -- (c) only reset_at direction choice at the predicted forced
                 reset frame; no reset_now, no slow.
  naive       -- (d) naive single-rollout scoring (Ri et al. 2025 style): if
                 the MAINTAIN rollout predicts a reset for user u within the
                 acting horizon, u resets NOW with the base resetter
                 direction; no do() comparison, no candidate search, no joint
                 score. Per-user refractory of 1 s to prevent re-fire spam
                 (stabilizer in the ablation's favor).
  independent -- comparison arm 3 (uncoordinated predictive reset, isolates
                 the coordination contribution): like `local` but each user
                 scores ONLY its own outcome (own resets + own tti; no pair
                 distance, no FeAR), i.e. per-user optimal reactive
                 prediction with zero inter-user objective.
"""
import math
import time

from murdw_sim.multi_sim import reset_heading
from murdw_sim.feasible import feasible_mask
from .stepsim import SteppableSim, guarded_heading

MODES = ("full", "no_fear", "local", "no_timing", "naive", "independent",
         "no_margin")
# no_margin (zero-margin test): identical to "full"
# (directions, timing, slow, best-candidate selection, FeAR tie-break) except
# the margin gate against MAINTAIN is removed -- the best candidate is applied
# UNCONDITIONALLY (even if its rollout scores worse than doing nothing).
# Isolates the contribution of the do()-comparison gate itself.

DEFAULTS = dict(
    cycle=0.5,          # s, decision period
    horizon=3.0,        # s, rollout/scoring window (Phase-1 T)
    act_horizon=1.5,    # s, act only on events predicted this close
    w_tti=0.5,          # weight: time-to-first-forced-reset term
    w_dist=0.5,         # weight: min-pair-distance term (ref 1.0 m)
    w_fear=0.5,         # weight: FeAR responsibility selection bonus
    margin=0.35,        # required improvement vs MAINTAIN to intervene
    max_users=3,        # conflicted users considered per cycle (full mode)
    max_interv=2,       # interventions applied per cycle (full mode)
    max_rollouts=14,    # rollout budget per cycle (full mode)
    slow_cand=True,     # include the gain (slow) candidate
    fear_gate=3.0,      # m, compute FeAR only for users with a partner closer
    fear_dirs=12,       # reduced action grid for the debt integral
    fear_speeds=(0.7, 1.4),
    dir_dedup=math.radians(20.0),
    naive_refractory=1.0,  # s
    dir_cands="heur",   # candidate heading generator: "heur" (3 heuristics:
                        # r2c / r2g / away-from-nearest, legacy behavior),
                        # "grid8" / "grid16" (uniform full-circle grid,
                        # probe-guarded; phase6_sensitivity candidate-set sensitivity).
                        # "heur" is bit-identical to the pre-phase6 code.
)


def gini(xs):
    xs = sorted(xs)
    n = len(xs)
    tot = sum(xs)
    if n == 0 or tot == 0:
        return 0.0
    cum = 0.0
    for i, x in enumerate(xs):
        cum += (2 * (i + 1) - n - 1) * x
    return cum / (n * tot)


class CFCoordinator:
    def __init__(self, sim: SteppableSim, mode="full", log_decisions=False,
                 **params):
        assert mode in MODES, mode
        self.sim = sim
        self.mode = mode
        self.log_decisions = log_decisions
        p = dict(DEFAULTS)
        p.update(params)
        self.p = p
        self.Hf = int(round(p["horizon"] / sim.dt))       # rollout frames
        self.Af = int(round(p["act_horizon"] / sim.dt))   # acting frames
        self.Cf = int(round(p["cycle"] / sim.dt))         # cycle frames
        self.fear_stride = max(1, int(round(0.1 / sim.dt)))

    # ------------------------------------------------------------ episode
    def run_episode(self, seed):
        sim = self.sim
        sim.init_episode(seed)
        n = sim.n
        self.debt = [0.0] * n
        self.decisions = [] if self.log_decisions else None
        self.clean_until = -1
        st = self.stats = dict(cycles=0, skipped=0, rollouts=0, interv_now=0,
                               interv_at=0, interv_slow=0, decide_time=0.0,
                               fear_time=0.0, fear_evals=0)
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

    # ------------------------------------------------------------ rollout
    def _rollout(self, apply_fn=None, want_traj=False):
        """do() query: snapshot -> apply -> roll H frames -> read -> restore.

        Returns (events, pair_min, traj_or_None); events are the NEW
        (frame, user, kind) entries produced inside the window."""
        sim = self.sim
        snap = sim.snapshot()
        if apply_fn is not None:
            apply_fn(sim)
        traj = [] if want_traj else None
        for k in range(self.Hf):
            if want_traj and k % self.fear_stride == 0:
                traj.append(list(sim.pos))
            if sim.step_frame():
                break
        if want_traj:
            traj.append(list(sim.pos))
        events = sim.events[snap["n_events"]:]
        pair = sim.pair_min_series[snap["n_pair"]:]
        pair_min = min(pair) if pair else None
        pos_at = None
        sim.restore(snap)
        self.stats["rollouts"] += 1
        return events, pair_min, traj

    def _score(self, events, pair_min, frame):
        """Joint score of a rollout window (lower better)."""
        p = self.p
        n_resets = len(events)
        first = {}
        for (f, u, kind) in events:
            if kind != "proact" and u not in first:
                first[u] = f
        tti = sum(max(0.0, 1.0 - (f - frame) / self.Hf)
                  for f in first.values())
        dpen = 0.0
        if pair_min is not None:
            dpen = max(0.0, 1.0 - pair_min)
        J = n_resets + p["w_tti"] * tti + p["w_dist"] * dpen
        return J, dict(resets=n_resets, tti=round(tti, 3),
                       dmin=(None if pair_min is None else round(pair_min, 3)),
                       J=round(J, 3))

    def _score_own(self, events, frame, u):
        """Per-user score for independent mode: own resets + own tti only."""
        own = [(f, uu, k) for (f, uu, k) in events if uu == u]
        n_resets = len(own)
        tti = 0.0
        for (f, uu, k) in own:
            if k != "proact":
                tti = max(0.0, 1.0 - (f - frame) / self.Hf)
                break
        J = n_resets + self.p["w_tti"] * tti
        return J, dict(resets=n_resets, tti=round(tti, 3), J=round(J, 3))

    # ------------------------------------------------------------ candidates
    def _dir_candidates(self, x, y, heading, others):
        env = self.sim.env
        dc = self.p["dir_cands"]
        if dc == "heur":
            dirs = [reset_heading("r2c", env, x, y, heading, others),
                    reset_heading("r2g", env, x, y, heading, others)]
            if others:
                nearest = min(others, key=lambda o: (x - o[0]) ** 2
                              + (y - o[1]) ** 2)
                away = math.atan2(y - nearest[1], x - nearest[0])
                dirs.append(guarded_heading(env, x, y, away))
        else:
            m = int(dc[4:])          # "grid8" -> 8, "grid16" -> 16
            dirs = [guarded_heading(env, x, y,
                                    -math.pi + 2.0 * math.pi * k / m)
                    for k in range(m)]
        out = []
        for h in dirs:
            if all(abs(math.remainder(h - g, 2 * math.pi))
                   > self.p["dir_dedup"] for g in out):
                out.append(h)
        return out

    def _predict_pos(self, traj, user, frame_off):
        """Position of `user` at frame offset `frame_off` from the MAINTAIN
        rollout traj (recorded every fear_stride frames)."""
        idx = min(frame_off // self.fear_stride, len(traj) - 1)
        return traj[idx][user]

    # ------------------------------------------------------------ FeAR debt
    def _update_debt(self, traj):
        """Accumulate freeze-CF FeAR responsibility from the MAINTAIN rollout
        prediction. Reduced action grid + distance gating (fear_gate) keep the
        per-cycle cost bounded; sampled at the decision cycles where a rollout
        was computed (documented approximation)."""
        sim, p = self.sim, self.p
        n = sim.n
        if n < 2:
            return
        t0 = time.perf_counter()
        act = [i for i in range(n) if not sim.done[i]]
        near = set()
        for a in range(len(act)):
            for b in range(a + 1, len(act)):
                i, j = act[a], act[b]
                dx = sim.pos[i][0] - sim.pos[j][0]
                dy = sim.pos[i][1] - sim.pos[j][1]
                if dx * dx + dy * dy < p["fear_gate"] ** 2:
                    near.add(i)
                    near.add(j)
        near = sorted(near)
        if len(near) < 2:
            return
        sub = {u: k for k, u in enumerate(near)}
        sub_traj = [[fr[u] for u in near] for fr in traj]
        n_steps = int(round(p["horizon"] / 0.1))
        while len(sub_traj) < n_steps + 1:          # pad if episode ended
            sub_traj.append(sub_traj[-1])
        kw = dict(T=p["horizon"], dt=0.1, n_dirs=p["fear_dirs"],
                  speeds=p["fear_speeds"], user_dist=sim.user_dist)
        env = sim.env

        def vol(i_sub, freeze=None):
            x, y = sub_traj[0][i_sub]
            oth = []
            for fr in sub_traj:
                row = []
                for k2, q in enumerate(fr):
                    if k2 == i_sub:
                        continue
                    row.append(freeze[k2] if freeze and k2 in freeze else q)
                oth.append(row)
            v, _, _ = feasible_mask(env, x, y, oth, **kw)
            return v

        V = {u: vol(sub[u]) for u in near}
        for j in near:
            for i in near:
                if i == j:
                    continue
                v_fr = vol(sub[i], freeze={sub[j]: sub_traj[0][sub[j]]})
                fear = (v_fr - V[i]) / max(v_fr, 1e-9)
                self.debt[j] += max(0.0, fear)
                self.stats["fear_evals"] += 1
        self.stats["fear_time"] += time.perf_counter() - t0

    # ------------------------------------------------------------ decision
    def _decide(self):
        sim, p, st = self.sim, self.p, self.stats
        st["cycles"] += 1
        frame = sim.steps
        if frame + self.Af < self.clean_until:
            st["skipped"] += 1
            return
        # traj is always recorded: reset_at candidates need predicted
        # positions, and the FeAR debt integral needs predicted others.
        events_m, pair_m, traj = self._rollout(want_traj=True)
        J_m, det_m = self._score(events_m, pair_m, frame)
        forced = [(f, u, k) for (f, u, k) in events_m if k != "proact"]
        first_f = forced[0][0] if forced else None
        self.clean_until = first_f if forced else frame + self.Hf

        use_fear = self.mode in ("full", "local", "no_timing", "no_margin")
        if use_fear and p["w_fear"] > 0:
            self._update_debt(traj)

        if first_f is None or first_f - frame > self.Af:
            return

        if self.mode == "naive":
            self._decide_naive(forced, frame)
            return

        # conflicted users, earliest event first
        seen, conflict = set(), []
        for (f, u, k) in forced:
            if f - frame > self.Af:
                break
            if u not in seen and not sim.done[u]:
                seen.add(u)
                conflict.append((u, f))
        conflict = conflict[:p["max_users"]]

        if self.mode in ("local", "independent"):
            self._decide_local(conflict, events_m, J_m, det_m, frame, traj)
            return

        # ---- full / no_fear / no_timing: greedy joint search
        budget = [p["max_rollouts"] - 1]        # MAINTAIN already spent 1
        applied = []
        cur_J, cur_det, cur_events = J_m, det_m, events_m
        record = dict(frame=frame, t=round(frame * sim.dt, 2),
                      maintain=det_m, debt=[round(d, 2) for d in self.debt],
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
                    ev, pm, _ = self._rollout(
                        apply_fn=lambda s, aa=apply_all: [
                            self._apply(s, a) for a in aa])
                    J, det = self._score(ev, pm, frame)
                    J_eff = J
                    if cand["type"] != "slow" and use_fear and p["w_fear"] > 0:
                        tot = sum(self.debt) + 1e-9
                        J_eff = J - p["w_fear"] * self.debt[u] / tot
                    det.update(user=u, type=cand["type"],
                               dir_deg=(round(math.degrees(cand["heading"]))
                                        if "heading" in cand else None),
                               at=cand.get("at"), J_eff=round(J_eff, 3))
                    record["cands"].append(det)
                    if best is None or J_eff < best[0]:
                        best = (J_eff, J, cand, det)
            if best is None:
                break
            if self.mode != "no_margin" and best[0] >= cur_J - p["margin"]:
                break
            J_eff, J, cand, det = best
            applied.append(cand)
            record["chosen"].append(det)
            cur_J = J
            # re-roll with everything applied to find residual conflicts
            if len(applied) < p["max_interv"] and budget[0] > 0:
                budget[0] -= 1
                ev, pm, _ = self._rollout(
                    apply_fn=lambda s: [self._apply(s, a) for a in applied])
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
            else:
                break
        for cand in applied:
            self._apply(sim, cand, count=True)
        if applied:
            self.clean_until = frame     # plan changed, re-roll next cycle
        if self.decisions is not None and (applied or record["cands"]):
            record["applied"] = [c["type"] for c in applied]
            self.decisions.append(record)

    def _candidates(self, u, ev_f, frame, traj):
        """Candidate interventions for user u whose first predicted forced
        reset is at frame ev_f."""
        sim, p = self.sim, self.p
        out = []
        x, y = sim.pos[u]
        others = [sim.pos[j] for j in range(sim.n) if j != u]
        allow_now = self.mode != "no_timing"
        if allow_now:
            for h in self._dir_candidates(x, y, sim.heads[u], others):
                out.append(dict(type="reset_now", user=u, heading=h,
                                at=frame + 1))
        # direction choice at the predicted event frame (within this cycle)
        if ev_f is not None and frame < ev_f <= frame + self.Cf:
            px, py = self._predict_pos(traj, u, ev_f - frame)
            pothers = [self._predict_pos(traj, j, ev_f - frame)
                       for j in range(sim.n) if j != u]
            for h in self._dir_candidates(px, py, sim.heads[u], pothers):
                out.append(dict(type="reset_at", user=u, heading=h, at=ev_f))
        if allow_now and p["slow_cand"]:
            out.append(dict(type="slow", user=u,
                            until=frame + self.Cf))
        return out

    def _apply(self, s, cand, count=False):
        if cand["type"] == "slow":
            s.set_slow(cand["user"], cand["until"])
            if count:
                self.stats["interv_slow"] += 1
        else:
            s.schedule_reset(cand["user"], cand["at"], cand["heading"])
            if count:
                self.stats["interv_now" if cand["type"] == "reset_now"
                           else "interv_at"] += 1

    # ---- local / independent: per-user decisions, no ordering
    def _decide_local(self, conflict, events_m, J_m, det_m, frame, traj):
        sim, p = self.sim, self.p
        use_fear = self.mode == "local" and p["w_fear"] > 0
        record = dict(frame=frame, t=round(frame * sim.dt, 2),
                      maintain=det_m, cands=[], chosen=[])
        to_apply = []
        for (u, ev_f) in conflict:      # NOTE: no max_users interplay --
            if self.mode == "independent":
                J_base, _ = self._score_own(events_m, frame, u)
            else:
                J_base = J_m
            best = None
            n_roll = 0
            for cand in self._candidates(u, ev_f, frame, traj):
                if n_roll >= 5:      # per-user budget (each user's own compute)
                    break
                n_roll += 1
                ev, pm, _ = self._rollout(
                    apply_fn=lambda s, c=cand: self._apply(s, c))
                if self.mode == "independent":
                    J, det = self._score_own(ev, frame, u)
                else:
                    J, det = self._score(ev, pm, frame)
                J_eff = J
                if cand["type"] != "slow" and use_fear:
                    tot = sum(self.debt) + 1e-9
                    J_eff = J - p["w_fear"] * self.debt[u] / tot
                det.update(user=u, type=cand["type"], J_eff=round(J_eff, 3))
                record["cands"].append(det)
                if best is None or J_eff < best[0]:
                    best = (J_eff, cand, det)
            if best is not None and best[0] < J_base - p["margin"]:
                to_apply.append(best[1])
                record["chosen"].append(best[2])
        for cand in to_apply:
            self._apply(sim, cand, count=True)
        if to_apply:
            self.clean_until = frame
        if self.decisions is not None and record["cands"]:
            self.decisions.append(record)

    # ---- naive (ablation d): threshold on a single rollout, no do() compare
    def _decide_naive(self, forced, frame):
        sim, p = self.sim, self.p
        if not hasattr(self, "_naive_last"):
            self._naive_last = [-10**9] * sim.n
        refr = int(round(p["naive_refractory"] / sim.dt))
        fired = False
        seen = set()
        for (f, u, k) in forced:
            if f - frame > self.Af or u in seen:
                continue
            seen.add(u)
            if sim.done[u] or frame - self._naive_last[u] < refr:
                continue
            x, y = sim.pos[u]
            others = [sim.pos[j] for j in range(sim.n) if j != u]
            h = reset_heading(sim.resetter, sim.env, x, y, sim.heads[u],
                              others)
            sim.schedule_reset(u, frame + 1, h)
            self._naive_last[u] = frame
            self.stats["interv_now"] += 1
            fired = True
        if fired:
            self.clean_until = frame
