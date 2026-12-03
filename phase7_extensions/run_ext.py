"""Runner for the revision experiments B (latency) and C (repeat-reset
limits). Same protocol as eval2/run_compare.py (5 seeds x 50 eps, seeds
f"{s}-{ep}", frozen tuned params) -> paired with eval2/compare.npz.

Arm names:
  base, cfc                  re-run for the extra burden metrics (and as a
                             bit-exactness check against compare.npz)
  late{ms}, aware{ms}        oracle coordinator with actuation delay
  res, reslate{ms}, resaware{ms}   learned predictor (Phi+residual)
  cool{s}, cap{k}            repeat-reset limits (oracle coordinator)
  la{H}                      lookahead reference for reset-direction
                             policies in the MARR action space, horizon H s
                             (lookahead_reset.py; APF steering, rollout
                             resetter = the condition's base resetter)
  nt, nt16, nt16m0           Phase-2 "no_timing" coordinator arm with 3
                             heuristic / 16 grid headings / margin 0 (kept
                             for reference, not part of an experiment)

Usage: python -m phase7_extensions.run_ext {delay|limit} [workers]
"""
import os, re, sys, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "eval2"))

SEEDS, EPISODES = 5, 50
EXP = {
    "delay": dict(
        conds=[("e2", 3), ("e3", 4), ("e3", 8), ("e5b", 2)],
        # trimmed 2026-12-02 (user: finish early): 200 and 500 ms only;
        # the learned-predictor arms keep the delay-aware policy only
        arms=["late200", "late500", "aware200", "aware500",
              "resaware200", "resaware500"]),
    "limit": dict(
        conds=[("e1", 2), ("e2", 3), ("e3", 4), ("e3", 6), ("e3", 8),
               ("e4", 2)],
        arms=["base", "cfc", "cool5", "cool10", "cool20", "cap2", "cap4"]),
    "dironly": dict(
        conds=[("e1", 2), ("e2", 2), ("e2", 3), ("e3", 2), ("e3", 4),
               ("e3", 6), ("e3", 8), ("e4", 2), ("e5", 2), ("e5b", 2)],
        arms=["la3", "la6"]),
    # equal-horizon control for la6: the oracle coordinator with a 6 s
    # rollout/scoring window (everything else frozen)
    "horizon": dict(
        conds=[("e1", 2), ("e2", 2), ("e2", 3), ("e3", 2), ("e3", 4),
               ("e3", 6), ("e3", 8), ("e4", 2), ("e5", 2), ("e5b", 2)],
        arms=["cfcH6"]),
    # equal-predictor control: independent predictive resets behind the same
    # predictor seam (indep_pred.py). indres = Phi+residual, indgru =
    # blackbox GRU, indgo = zero-error predictor (seam check against the
    # simulator-exact independent arm in compare.npz).
    "indep": dict(
        conds=[("e1", 2), ("e2", 2), ("e2", 3), ("e3", 2), ("e3", 4),
               ("e3", 6), ("e3", 8), ("e4", 2), ("e5", 2), ("e5b", 2)],
        arms=["indres", "indgo", "indgru"]),
}
EXTRA = ["max_user_resets", "repeat5", "repeat10", "gap_p5", "gap_p50",
         "stale_dropped", "limit_blocked", "cmd_gini"]


def burden(events, n, dt):
    """Per-user reset-burden metrics from the event log."""
    per = [[] for _ in range(n)]
    for (f, u, k) in events:
        per[u].append(f * dt)
    gaps = [b - a for t in per for a, b in zip(t, t[1:])]
    g = np.array(gaps) if gaps else np.array([np.nan])
    return (max(len(t) for t in per), float(np.sum(g < 5.0)),
            float(np.sum(g < 10.0)), float(np.nanpercentile(g, 5)),
            float(np.nanpercentile(g, 50)))


def run_block(args):
    env_name, n, arm, seed, params = args
    import torch
    torch.set_num_threads(1)
    from murdw_sim import make_env, make_controller, TreasureHuntWalker
    from cf_coord import gini
    from cf_coord.stepsim import SteppableSim
    from phase3.ghost_sim import GhostSim
    from phase3 import predictors as P
    from run_compare import BEST, N_TARGETS, FIELDS
    from phase7_extensions import variants as V
    st, rs = BEST[(env_name, n)]
    rows = np.zeros((EPISODES, len(FIELDS) + len(EXTRA)))
    per_user = np.zeros((EPISODES, n, 3))    # total, fear debt, commanded
    m = re.fullmatch(r"(res)?(late|aware|cool|cap)?(\d+)?", arm)
    is_res = arm.startswith("res")
    for ep in range(EPISODES):
        sd = f"{seed}-{ep}"
        env = make_env(env_name)
        Sim = GhostSim if is_res else SteppableSim
        sim = Sim(env, [TreasureHuntWalker(n_waypoints=N_TARGETS)
                        for _ in range(n)],
                  [make_controller(st) for _ in range(n)], resetter=rs)
        coord = None
        if arm in ("indres", "indgo", "indgru"):
            from phase7_extensions.indep_pred import PredIndepCoordinator
            from phase7_extensions.run_pred5 import ckpt
            sim = GhostSim(env, [TreasureHuntWalker(n_waypoints=N_TARGETS)
                                 for _ in range(n)],
                           [make_controller(st) for _ in range(n)],
                           resetter=rs)
            pred = (P.GhostOracle() if arm == "indgo" else
                    P.PhiResPred(ckpt("res", env_name)) if arm == "indres"
                    else P.GRUPred(ckpt("bb", env_name)))
            coord = PredIndepCoordinator(sim, pred, **params)
            out = coord.run_episode(seed=sd)
        elif re.fullmatch(r"la\d+", arm):
            from phase4_marl.marl_sim import PolicyResetSim
            from phase7_extensions.lookahead_reset import LookaheadResetPolicy
            pol = LookaheadResetPolicy(float(arm[2:]), params["w_tti"])
            sim = PolicyResetSim(
                env, [TreasureHuntWalker(n_waypoints=N_TARGETS)
                      for _ in range(n)],
                [make_controller(st) for _ in range(n)], resetter=rs,
                policy=pol)
            out = sim.run_episode(seed=sd)
            out["gini_resets"] = gini(out["resets_total"])
            out["fear_debt"] = [0.0] * n
            out["coord_rollouts"] = pol.rollouts
        elif arm == "base":
            out = sim.run_episode(seed=sd)
            out["gini_resets"] = gini(out["resets_total"])
            out["fear_debt"] = [0.0] * n
        else:
            if is_res:
                pp = dict(params); pp["max_rollouts"] = 15
                pred = P.PhiResPred(os.path.join(
                    _ROOT, "phase3", "results", f"res_{env_name}_s0.pt"))
                coord = V.DelayPredCFC(
                    sim, pred, delay=(int(m.group(3)) / 1000.0
                                      if m.group(3) else 0.0),
                    policy=m.group(2) or "aware", **pp)
            elif arm == "cfc":
                coord = V.LimitCFC(sim, **params)
            elif arm == "cfcH6":
                coord = V.LimitCFC(sim, **dict(params, horizon=6.0))
            elif arm in ("nt", "nt16", "nt16m0"):
                from cf_coord.coordinator import CFCoordinator
                pp = dict(params)
                if arm != "nt":
                    pp["dir_cands"] = "grid16"
                    pp["max_rollouts"] = 66
                if arm == "nt16m0":
                    pp["margin"] = 0.0
                coord = CFCoordinator(sim, mode="no_timing", **pp)
            elif m.group(2) in ("late", "aware"):
                coord = V.DelayCFC(sim, delay=int(m.group(3)) / 1000.0,
                                   policy=m.group(2), **params)
            elif m.group(2) == "cool":
                coord = V.LimitCFC(sim, cool=float(m.group(3)), **params)
            elif m.group(2) == "cap":
                coord = V.LimitCFC(sim, cap=float(m.group(3)), **params)
            else:
                raise ValueError(arm)
            out = coord.run_episode(seed=sd)
        rw = float(np.sum(out["resets_wall"]))
        ru = float(np.sum(out["resets_user"]))
        rp = float(np.sum(out.get("resets_proact", [0] * n)))
        base_row = [
            rw, ru, rp, rw + ru + rp, out["user_events"],
            float(np.sum(out["phys_dist"])), float(np.sum(out["virt_dist"])),
            float(np.mean(out["mdbr"])), out.get("min_pair_dist", np.nan),
            out.get("pair_dist_p5", np.nan), out.get("pair_dist_p50", np.nan),
            out["gini_resets"], out["steps"], out["truncated"],
            out.get("coord_time_per_frame", 0.0) * 1000,
            out.get("coord_rollouts", 0), out.get("coord_interv_now", 0),
            out.get("coord_interv_at", 0), out.get("coord_interv_slow", 0),
            (out.get("coord_fear_time", 0.0) / max(out["steps"], 1)) * 1000,
        ]
        rp_u = list(out.get("resets_proact", [0] * n))
        rows[ep] = base_row + list(burden(out["events"], n, sim.dt)) + [
            getattr(coord, "stale_dropped", 0),
            getattr(coord, "limit_blocked", 0), gini(rp_u)]
        per_user[ep, :, 0] = out["resets_total"]
        per_user[ep, :, 1] = out["fear_debt"]
        per_user[ep, :, 2] = rp_u
    return args[:4], rows, per_user


def key(e, n, arm):
    return f"{e}_n{n}_{arm}"


def _init():
    try:
        os.nice(10)
    except OSError:
        pass


def main(which, workers):
    from run_compare import tuned_params, FIELDS
    cfg = EXP[which]
    blk = os.path.join(_HERE, f"blocks_{which}")
    os.makedirs(blk, exist_ok=True)
    params = tuned_params()
    bp = lambda e, n, a, s: os.path.join(blk, f"{key(e, n, a)}_{s}.npz")
    tasks = [(e, n, a, s, params) for (e, n) in cfg["conds"]
             for a in cfg["arms"] for s in range(SEEDS)
             if not os.path.exists(bp(e, n, a, s))]
    cost = {"e3": 4, "e2": 2, "e1": 3}
    tasks.sort(key=lambda t: -(t[1] ** 2) * cost.get(t[0], 1)
               * (1 if t[2] == "base" else 8))
    print(f"{which}: {len(tasks)} blocks", flush=True)
    t0 = time.time()
    if tasks:
        with Pool(workers, initializer=_init) as pool:
            for i, (a, rows, pu) in enumerate(
                    pool.imap_unordered(run_block, tasks, chunksize=1)):
                np.savez(bp(*a), rows=rows, pu=pu)
                print(f"  [{i+1}/{len(tasks)}] {key(*a[:3])} s{a[3]} "
                      f"{time.time()-t0:.0f}s", flush=True)
    data = {}
    for (e, n) in cfg["conds"]:
        for a in cfg["arms"]:
            ds = [np.load(bp(e, n, a, s)) for s in range(SEEDS)]
            data[key(e, n, a)] = np.stack([d["rows"] for d in ds])
            data["pu_" + key(e, n, a)] = np.stack([d["pu"] for d in ds])
    np.savez_compressed(os.path.join(_HERE, f"{which}.npz"),
                        fields=np.array(list(FIELDS) + EXTRA), **data)
    print(f"{which} done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
