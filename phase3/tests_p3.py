"""Phase-3 verification chain (run BEFORE any experiment):

  A  vectorized APF redirect == scalar controller (float tolerance)
  B  joint Phi rollout == real sim with constant-virtual-motion walker
     (single user exact; n=2 sequential-vs-simultaneous gap quantified)
  C  GhostSim without ghosts == SteppableSim, bit-exact episodes
  D  ghost rollouts leak nothing into the main episode (paired discipline)
  E  online (deploy) features == offline (training) features, same episode
  F  GhostOracle prediction == the actual future (restore fidelity)
  G  predictor-arm coordinator is deterministic (incl. seeded noise arm)
  H  smoke: PredCFCoordinator runs and intervenes on e2 n3 with every
     predictor type available without checkpoints

Run: nice -n 10 python -m phase3.tests_p3
"""
import math
import random
import sys

import numpy as np

sys.path.insert(0, ".")
from murdw_sim import make_env, make_controller, TreasureHuntWalker
from murdw_sim.walker import BaseWalker
from cf_coord import SteppableSim, CFCoordinator
from phase3.phi_mu import EnvSegs, apf_redirect_vec, phi_rollout_mu
from phase3.ghost_sim import GhostSim
from phase3.predictors import GhostOracle, NoisyOracle, PhiPred
from phase3.coord_pred import PredCFCoordinator
from phase3 import features as FT

FAIL = []


def check(name, cond, detail=""):
    print(f"[{'ok' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAIL.append(name)


def mk(env_name, n, cls=GhostSim, n_wp=6, resetter="r2c", **kw):
    env = make_env(env_name)
    walkers = [TreasureHuntWalker(n_waypoints=n_wp) for _ in range(n)]
    ctrls = [make_controller("apf") for _ in range(n)]
    return cls(env, walkers, ctrls, resetter=resetter, **kw)


class ConstWalker(BaseWalker):
    def __init__(self, v, w):
        self.v, self.w = v, w

    def reset(self, rng):
        self.pos = (0.0, 0.0)
        self.heading = 0.0

    def step(self, dt, rng):
        return self.v * dt, self.w * dt, False


# ---------------------------------------------------------------- A
def test_vec_redirect():
    rng = random.Random(7)
    worst = 0.0
    for env_name in ("e2", "e3", "e5b"):
        env = make_env(env_name)
        es = EnvSegs(env)
        ctrl = make_controller("apf")
        for _ in range(300):
            n = rng.randint(1, 6)
            pts = []
            while len(pts) < n:
                x = rng.uniform(-env.half + 0.3, env.half - 0.3)
                y = rng.uniform(-env.half + 0.3, env.half - 0.3)
                if not env.collides(x, y, margin=0.2):
                    pts.append((x, y))
            heads = [rng.uniform(-math.pi, math.pi) for _ in range(n)]
            d_v = [rng.uniform(0.0, 0.03) for _ in range(n)]
            dth_v = [rng.uniform(-0.05, 0.05) if rng.random() < 0.8 else 0.0
                     for _ in range(n)]
            dp_v, dth_p_v = apf_redirect_vec(
                es, np.array([p[0] for p in pts]),
                np.array([p[1] for p in pts]), np.array(heads),
                np.array(d_v), np.array(dth_v),
                np.zeros(n, dtype=bool))
            for i in range(n):
                others = [pts[j] for j in range(n) if j != i]
                dp_s, dth_s = ctrl.redirect(pts[i][0], pts[i][1], heads[i],
                                            d_v[i], dth_v[i], env, others)
                worst = max(worst, abs(dp_s - dp_v[i]),
                            abs(dth_s - dth_p_v[i]))
    check("A: apf_redirect_vec == scalar controller", worst < 1e-9,
          f"(max |diff| {worst:.2e}, 900 states x users)")


# ---------------------------------------------------------------- B
def test_phi_vs_sim():
    env = make_env("e2")
    es = EnvSegs(env)
    worst = 0.0
    for (v, w, slow) in [(1.2, 0.0, 0), (1.0, 0.3, 0), (0.8, -0.5, 0),
                         (1.2, 0.1, 75)]:
        sim = GhostSim(env, [ConstWalker(v, w)], [make_controller("apf")])
        sim.init_episode(seed="phi-b")
        sim.pos = [(1.5, -2.0)]
        sim.heads = [0.7]
        if slow:
            sim.set_slow(0, slow)
        ref = []
        for k in range(150):
            sim.step_frame()
            if (k + 1) % 5 == 0:
                ref.append(sim.pos[0])
        phi = phi_rollout_mu(es, np.array([[1.5, -2.0]]), np.array([0.7]),
                             np.array([v]), np.array([w]),
                             np.array([float(slow)]))
        worst = max(worst, np.abs(np.asarray(ref) - phi[0]).max())
    check("B1: joint Phi == sim w/ constant walker (1 user, incl slow)",
          worst < 1e-9, f"(max |diff| {worst:.2e})")

    # n=2: sequential (sim) vs simultaneous (Phi) update gap, quantified on
    # an event-free segment (resets would invalidate the comparison)
    sim = GhostSim(env, [ConstWalker(1.2, 0.05), ConstWalker(1.0, -0.1)],
                   [make_controller("apf") for _ in range(2)])
    sim.init_episode(seed="phi-b2")
    sim.pos = [(-1.5, 0.5), (0.5, -1.5)]
    sim.heads = [0.3, 0.9]
    p0, h0 = list(sim.pos), list(sim.heads)
    ref = []
    for k in range(150):
        sim.step_frame()
        if (k + 1) % 5 == 0:
            ref.append(list(sim.pos))
    assert not sim.events, f"B2 config must be event-free, got {sim.events}"
    phi = phi_rollout_mu(es, np.array(p0), np.array(h0),
                         np.array([1.2, 1.0]), np.array([0.05, -0.1]),
                         np.zeros(2))
    gap = np.abs(np.asarray(ref).transpose(1, 0, 2) - phi).max()
    check("B2: n=2 sequential-vs-simultaneous gap over 3 s", gap < 0.05,
          f"(max |diff| {gap:.4f} m)")


# ---------------------------------------------------------------- C
def test_ghostsim_bitexact():
    ok = True
    for env_name, n in [("e2", 3), ("e3", 4), ("e5b", 2)]:
        a = mk(env_name, n, cls=SteppableSim, record=True).run_episode(
            seed=f"gs-{env_name}")
        b = mk(env_name, n, cls=GhostSim, record=True).run_episode(
            seed=f"gs-{env_name}")
        same = (a["traj"] == b["traj"] and a["traj_heads"] == b["traj_heads"]
                and a["resets_wall"] == b["resets_wall"]
                and a["resets_user"] == b["resets_user"]
                and a["steps"] == b["steps"]
                and a["events"] == b["events"])
        ok &= same
        if not same:
            print(f"    mismatch {env_name} n{n}")
    check("C: GhostSim (no ghosts) bit-exact vs SteppableSim (3 combos)", ok)


# ---------------------------------------------------------------- D
def test_ghost_no_leakage():
    def run(with_rollouts):
        sim = mk("e2", 3, n_wp=4)
        sim.init_episode(seed="leak-1")
        while not sim.step_frame():
            if with_rollouts and sim.steps % 100 == 0 and sim.steps < 3000:
                snap = sim.snapshot()
                trajs = {1: np.tile(np.asarray(sim.pos[1]), (31, 1))
                         + np.linspace(0, 1.5, 31)[:, None]
                         * np.array([1.0, 0.3])}
                sim.set_ghosts(trajs, {1: 0.9})
                sim.schedule_reset(0, sim.steps + 10, 1.0)
                sim.set_slow(2, sim.steps + 25)
                for _ in range(150):
                    sim.step_frame()
                sim.restore(snap)
                sim.clear_ghosts()
        return sim.result()

    a, b = run(False), run(True)
    same = all(a[k] == b[k] for k in
               ("resets_wall", "resets_user", "resets_proact", "phys_dist",
                "virt_dist", "steps", "events"))
    check("D: ghost rollouts leak nothing into the episode", same)


# ---------------------------------------------------------------- E
def test_feature_skew():
    env = make_env("e2")
    es = EnvSegs(env)
    sim = mk("e2", 2, n_wp=8, record=True)
    sim.init_episode(seed="feat-1")
    pred = PhiPred()
    pred.begin_episode(sim, "feat-1")
    anchors = (251, 501, 751)   # log row r = steps-1 must sit on the stride
    online = {}
    rows = []
    while not sim.step_frame():
        rows.append([(sim.pos[i][0], sim.pos[i][1], sim.heads[i],
                      sim.mlog[-1][i][0], sim.mlog[-1][i][1],
                      0.0, max(0, sim.slow_until[i] - sim.steps))
                     for i in range(sim.n)])
        if sim.steps % 100 == 17 and sim.steps < 300:   # exercise slow input
            sim.set_slow(1, sim.steps + 60)
        if sim.steps in anchors:
            active, v, w, srem, act = pred._phi_inputs(sim)
            phi_room = phi_rollout_mu(es, np.asarray(sim.pos),
                                      np.asarray(sim.heads), v, w, srem,
                                      active=act)
            feats = []
            for i in active:
                from phase3.predictors import pose_hist_10hz
                poses = pose_hist_10hz(sim, i)
                anc = np.array([sim.pos[i][0], sim.pos[i][1], sim.heads[i]])
                others = [sim.pos[j] for j in range(sim.n) if j != i]
                delta = FT.steer_delta(es, anc[0], anc[1], anc[2], others)
                feats.append((FT.hist_feats(poses, anc),
                              FT.ctx_feats(anc, env.half,
                                           srem[i] / FT.HORIZON_FRAMES,
                                           delta),
                              FT.to_anchor(phi_room[i], anc)))
            online[sim.steps] = feats
    # reset flags per frame/user from the event log
    log = np.asarray(rows)
    for (f, u, kind) in sim.events:
        log[f - 1, u, 5] = 1.0
    win = FT.episode_windows(log, env, es)
    worst = 0.0
    n_hit = 0
    for k in anchors:
        # log row r = state after frame r+1, so sim.steps == k is row k-1
        m = win["k"] == k - 1
        if not m.any() or k not in online:
            continue
        for row, i in zip(np.where(m)[0], win["user"][m]):
            oh, oc, op = online[k][i]
            worst = max(worst,
                        np.abs(win["hist"][row] - oh).max(),
                        np.abs(win["ctx"][row] - oc).max(),
                        np.abs(win["phi"][row] - op).max())
            n_hit += 1
    check("E: online features == offline windows", worst < 1e-5 and n_hit,
          f"(max |diff| {worst:.2e}, {n_hit} windows, float32 storage)")


# ---------------------------------------------------------------- F
def test_oracle_pred_exact():
    """On a window whose REAL future contains no events, the no-reset oracle
    must equal the real future exactly (contract check); and on some window
    it must predict a wall crossing (warning-signal check)."""
    sim = mk("e2", 3, n_wp=6, record=True)
    sim.init_episode(seed="orc-1")
    pred = GhostOracle()
    pred.begin_episode(sim, "orc-1")
    clean_ok = None
    saw_crossing = False
    for _ in range(40):
        for _k in range(100):
            if sim.step_frame():
                break
        if sim.finished:
            break
        # probe: does the real future window contain events?
        snap = sim.snapshot()
        n_ev0 = len(sim.events)
        for _k in range(150):
            sim.step_frame()
        clean = len(sim.events) == n_ev0
        sim.restore(snap)
        trajs, speeds = pred.predict(sim)
        for i in trajs:
            if any(sim.env.collides(x, y, margin=0.2)
                   for (x, y) in trajs[i][1:]):
                saw_crossing = True
        if clean and clean_ok is None:
            ref = {i: [] for i in trajs}
            snap = sim.snapshot()
            for k in range(150):
                sim.step_frame()
                if (k + 1) % 5 == 0:
                    for i in ref:
                        ref[i].append(sim.pos[i])
            sim.restore(snap)
            clean_ok = max(np.abs(np.asarray(ref[i]) - trajs[i][1:]).max()
                           for i in ref)
    check("F1: GhostOracle == real future on event-free window",
          clean_ok is not None and clean_ok == 0.0,
          f"(max |diff| {clean_ok})")
    check("F2: GhostOracle predicts wall crossings (warning signal)",
          saw_crossing)


# ---------------------------------------------------------------- G
def test_determinism():
    def run(predictor):
        sim = mk("e2", 3, n_wp=4)
        coord = PredCFCoordinator(sim, predictor, margin=0.75, w_dist=0.0,
                                  w_tti=0.25, w_fear=0.5, max_rollouts=15)
        return coord.run_episode(seed="det-1")

    a = run(PhiPred())
    b = run(PhiPred())
    c = run(NoisyOracle(0.25))
    d = run(NoisyOracle(0.25))
    check("G: predictor-arm coordinator deterministic",
          a["resets_total"] == b["resets_total"] and a["steps"] == b["steps"]
          and a["events"] == b["events"]
          and c["resets_total"] == d["resets_total"]
          and c["events"] == d["events"],
          f"(phi resets {sum(a['resets_total'])}, "
          f"noise resets {sum(c['resets_total'])})")


# ---------------------------------------------------------------- H
def test_smoke_arms():
    res = {}
    for name, mkpred in [("go", GhostOracle), ("phi", PhiPred),
                         ("noise0.5", lambda: NoisyOracle(0.5))]:
        sim = mk("e2", 3, n_wp=6)
        coord = PredCFCoordinator(sim, mkpred(), margin=0.75, w_dist=0.0,
                                  w_tti=0.25, w_fear=0.5, max_rollouts=15)
        out = coord.run_episode(seed="smoke-1")
        res[name] = (sum(out["resets_total"]),
                     out["coord_interv_now"] + out["coord_interv_at"]
                     + out["coord_interv_slow"], out["coord_rollouts"])
    sim = mk("e2", 3, n_wp=6)
    base = sim.run_episode(seed="smoke-1")
    oracle = CFCoordinator(mk("e2", 3, n_wp=6), mode="full", margin=0.75,
                           w_dist=0.0, w_tti=0.25,
                           w_fear=0.5).run_episode(seed="smoke-1")
    print(f"    base {sum(base['resets_total'])}, "
          f"oracle-cfc {sum(oracle['resets_total'])}, arms {res}")
    check("H: all predictor arms run and intervene",
          all(v[1] > 0 for v in res.values()))


if __name__ == "__main__":
    test_vec_redirect()
    test_phi_vs_sim()
    test_ghostsim_bitexact()
    test_ghost_no_leakage()
    test_feature_skew()
    test_oracle_pred_exact()
    test_determinism()
    test_smoke_arms()
    print(f"\n{'ALL OK' if not FAIL else 'FAILURES: ' + str(FAIL)}")
    sys.exit(1 if FAIL else 0)
