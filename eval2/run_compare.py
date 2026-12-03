"""Phase-2 comparison (MARR protocol E1-E5, 5 seeds x 50 eps, paired):

  base   -- Phase-1 strongest baseline per environment (apf + best resetter
            per env from eval/baselines.npz; re-run here for per-user splits,
            bit-identical to Phase 1 by the stepsim equivalence test).
  indep  -- independent trigger + optimal reactive per-user predictive reset
            (mode "independent"): same rollout machinery, own-outcome scoring,
            no ordering/joint objective/FeAR. Single-variable isolation of
            the *coordination* contribution.
  cfc    -- CF-Coordinator (mode "full", params frozen from E1/E2 tuning).

All arms share the same steering, base resetter, and episode seeds
(seed = f"{s}-{ep}"), i.e. identical virtual paths (paired design).
Metrics per episode: resets (wall/user/proact split), MDbR, min-pair-dist
distribution, per-user resets (responsibility Gini), FeAR debt (cfc),
coordinator compute cost.

Output: eval2/compare.npz
Run: nice -n 10 python eval2/run_compare.py
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from murdw_sim import make_env, make_controller, TreasureHuntWalker
from cf_coord import SteppableSim, CFCoordinator

SEEDS = 5
EPISODES = 50
N_TARGETS = 30

# strongest Phase-1 combo per (env, N) -- from eval/baseline_table.md
BEST = {
    ("e1", 2): ("apf", "r2c"), ("e2", 2): ("apf", "r2g"),
    ("e2", 3): ("apf", "r2c"), ("e3", 2): ("apf", "r2c"),
    ("e3", 4): ("apf", "r2c"), ("e3", 6): ("apf", "r2g"),
    ("e3", 8): ("apf", "r2g"), ("e4", 2): ("apf", "r2g"),
    ("e5", 2): ("apf", "r2g"), ("e5b", 2): ("apf", "r2c"),
}
ENV_N = list(BEST)
ARMS = ["base", "indep", "cfc"]
ARM_MODE = {"indep": "independent", "cfc": "full"}


def arm_mode(arm):
    """Coordinator mode for an arm name; ablation modes pass through."""
    return ARM_MODE.get(arm, arm)

FIELDS = ["resets_wall", "resets_user", "resets_proact", "resets_total",
          "user_events", "phys_dist", "virt_dist", "mdbr", "min_pair_dist",
          "pair_dist_p5", "pair_dist_p50", "gini_resets", "steps",
          "truncated", "coord_ms_per_frame", "coord_rollouts",
          "coord_interv_now", "coord_interv_at", "coord_interv_slow",
          "coord_fear_ms"]


def tuned_params():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "tuned_params.json")) as fh:
        return json.load(fh)


def run_block(args):
    env_name, n, arm, seed, params = args
    st, rs = BEST[(env_name, n)]
    rows = np.zeros((EPISODES, len(FIELDS)))
    per_user = np.zeros((EPISODES, n, 2))   # resets_total, fear_debt
    for ep in range(EPISODES):
        sd = f"{seed}-{ep}"
        env = make_env(env_name)
        walkers = [TreasureHuntWalker(n_waypoints=N_TARGETS)
                   for _ in range(n)]
        sim = SteppableSim(env, walkers,
                           [make_controller(st) for _ in range(n)],
                           resetter=rs)
        if arm == "base":
            out = sim.run_episode(seed=sd)
            from cf_coord import gini
            out["gini_resets"] = gini(out["resets_total"])
            out["fear_debt"] = [0.0] * n
        else:
            coord = CFCoordinator(sim, mode=arm_mode(arm), **params)
            out = coord.run_episode(seed=sd)
        rw = float(np.sum(out["resets_wall"]))
        ru = float(np.sum(out["resets_user"]))
        rp = float(np.sum(out.get("resets_proact", [0] * n)))
        rows[ep] = [
            rw, ru, rp, rw + ru + rp, out["user_events"],
            float(np.sum(out["phys_dist"])), float(np.sum(out["virt_dist"])),
            float(np.mean(out["mdbr"])), out.get("min_pair_dist", np.nan),
            out.get("pair_dist_p5", np.nan), out.get("pair_dist_p50", np.nan),
            out["gini_resets"], out["steps"], out["truncated"],
            out.get("coord_time_per_frame", 0.0) * 1000,
            out.get("coord_rollouts", 0), out.get("coord_interv_now", 0),
            out.get("coord_interv_at", 0), out.get("coord_interv_slow", 0),
            (out.get("coord_fear_time", 0.0)
             / max(out["steps"], 1)) * 1000,
        ]
        per_user[ep, :, 0] = out["resets_total"]
        per_user[ep, :, 1] = out["fear_debt"]
    return args[:4], rows, per_user


def key(env_name, n, arm):
    return f"{env_name}_n{n}_{arm}"


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    params = tuned_params()
    print(f"tuned params: {params}")
    tasks = [(e, n, arm, sd, params)
             for (e, n) in ENV_N for arm in ARMS for sd in range(SEEDS)]
    # heavy blocks first for better load balance
    cost = {"e3": 4, "e2": 2}
    tasks.sort(key=lambda t: -(t[1] ** 2) * cost.get(t[0], 1)
               * (1 if t[2] == "base" else 8))
    print(f"{len(tasks)} blocks x {EPISODES} episodes")
    t0 = time.time()
    results, pu = {}, {}
    with Pool(8) as pool:
        for i, (args, rows, per_user) in enumerate(
                pool.imap_unordered(run_block, tasks, chunksize=1)):
            e, n, arm, sd = args
            results.setdefault(key(e, n, arm), {})[sd] = rows
            pu.setdefault(key(e, n, arm), {})[sd] = per_user
            if (i + 1) % 15 == 0:
                print(f"  {i+1}/{len(tasks)} blocks  {time.time()-t0:.0f}s",
                      flush=True)
    data = {}
    for k, per_seed in results.items():
        data[k] = np.stack([per_seed[sd] for sd in range(SEEDS)])
    for k, per_seed in pu.items():
        data["pu_" + k] = np.stack([per_seed[sd] for sd in range(SEEDS)])
    here = os.path.dirname(os.path.abspath(__file__))
    np.savez_compressed(os.path.join(here, "compare.npz"),
                        fields=np.array(FIELDS), **data)
    print(f"done in {time.time()-t0:.0f}s -> eval2/compare.npz")


if __name__ == "__main__":
    main()
