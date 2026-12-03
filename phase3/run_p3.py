"""Phase-3 experiments: predictor arms behind the CF-Coordinator.

Conditions (representative set): e2 n2/n3, e3 n4/n8, e5b n2.
Protocol identical to Phase 2 (5 seeds x 50 eps, seed strings f"{s}-{ep}",
frozen tuned params) -> fully paired with eval2/compare.npz, from which the
`base`, `cfc` (true-oracle coordinator) and `indep` arms are REUSED rather
than re-run (bit-identical protocol; analyze3 cross-checks the seeds).

Arms run here (all PredCFCoordinator, max_rollouts=15 -- one extra rollout
for the null baseline, candidate budget matches the oracle arm):
  go      ghost-oracle: exact no-reset futures through the ghost machinery
          (isolates the prediction-contract/machinery cost from accuracy)
  phi     pure structure, zero learning
  res     Phi + residual (seed-0 checkpoint; seed spread reported offline)
  gru     blackbox GRU (seed-0 checkpoint)
  n{s}    ghost-oracle + random-walk noise, RMS sigma at 3 s in
          {0.1, 0.25, 0.5, 1.0} m (prediction-quality budget curve)

Usage: nice -n 10 python -m phase3.run_p3 main
       nice -n 10 python -m phase3.run_p3 noise
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "eval2"))
from run_compare import BEST, N_TARGETS  # noqa: E402

SEEDS = 5
EPISODES = 50
CONDS = [("e2", 2), ("e2", 3), ("e3", 4), ("e3", 8), ("e5b", 2)]
MAIN_ARMS = ["go", "phi", "res", "gru"]
NOISE_ARMS = ["n0.1", "n0.25", "n0.5", "n1.0"]

FIELDS = ["resets_wall", "resets_user", "resets_proact", "resets_total",
          "user_events", "phys_dist", "virt_dist", "mdbr", "min_pair_dist",
          "pair_dist_p5", "pair_dist_p50", "gini_resets", "steps",
          "truncated", "coord_ms_per_frame", "coord_rollouts",
          "coord_interv_now", "coord_interv_at", "coord_interv_slow",
          "coord_fear_ms", "pred_ms_per_frame", "pred_calls"]

_HERE = os.path.dirname(os.path.abspath(__file__))


def tuned_params():
    with open(os.path.join(_HERE, "..", "eval2", "tuned_params.json")) as fh:
        p = json.load(fh)
    p["max_rollouts"] = 15
    return p


def make_predictor(arm, env_name):
    from phase3 import predictors as P
    if arm == "go":
        return P.GhostOracle()
    if arm == "phi":
        return P.PhiPred()
    if arm in ("res", "gru"):
        kind = "res" if arm == "res" else "bb"
        return (P.PhiResPred if arm == "res" else P.GRUPred)(
            os.path.join(_HERE, "results", f"{kind}_{env_name}_s0.pt"))
    if arm.startswith("n"):
        return P.NoisyOracle(float(arm[1:]))
    raise ValueError(arm)


def run_block(args):
    env_name, n, arm, seed, params = args
    import torch
    torch.set_num_threads(1)
    from murdw_sim import make_env, make_controller, TreasureHuntWalker
    from phase3.ghost_sim import GhostSim
    from phase3.coord_pred import PredCFCoordinator
    st, rs = BEST[(env_name, n)]
    rows = np.zeros((EPISODES, len(FIELDS)))
    per_user = np.zeros((EPISODES, n, 2))
    for ep in range(EPISODES):
        sd = f"{seed}-{ep}"
        env = make_env(env_name)
        sim = GhostSim(env, [TreasureHuntWalker(n_waypoints=N_TARGETS)
                             for _ in range(n)],
                       [make_controller(st) for _ in range(n)], resetter=rs)
        coord = PredCFCoordinator(sim, make_predictor(arm, env_name),
                                  **params)
        out = coord.run_episode(seed=sd)
        rw = float(np.sum(out["resets_wall"]))
        ru = float(np.sum(out["resets_user"]))
        rp = float(np.sum(out["resets_proact"]))
        rows[ep] = [
            rw, ru, rp, rw + ru + rp, out["user_events"],
            float(np.sum(out["phys_dist"])), float(np.sum(out["virt_dist"])),
            float(np.mean(out["mdbr"])), out.get("min_pair_dist", np.nan),
            out.get("pair_dist_p5", np.nan), out.get("pair_dist_p50", np.nan),
            out["gini_resets"], out["steps"], out["truncated"],
            out["coord_time_per_frame"] * 1000,
            out["coord_rollouts"], out["coord_interv_now"],
            out["coord_interv_at"], out["coord_interv_slow"],
            (out["coord_fear_time"] / max(out["steps"], 1)) * 1000,
            (out["coord_pred_time"] / max(out["steps"], 1)) * 1000,
            out["coord_pred_calls"],
        ]
        per_user[ep, :, 0] = out["resets_total"]
        per_user[ep, :, 1] = out["fear_debt"]
    return args[:4], rows, per_user


def key(env_name, n, arm):
    return f"{env_name}_n{n}_{arm}"


def _init():
    try:
        os.nice(10)
    except OSError:
        pass


def main(which):
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_v] = "1"
    arms = MAIN_ARMS if which == "main" else NOISE_ARMS
    out_path = os.path.join(_HERE, f"{which}.npz")
    blk_dir = os.path.join(_HERE, "blocks", which)
    os.makedirs(blk_dir, exist_ok=True)
    params = tuned_params()
    print(f"params: {params}\narms: {arms}")

    def blk_path(e, n, arm, sd):
        return os.path.join(blk_dir, f"{key(e, n, arm)}_{sd}.npz")

    tasks = [(e, n, arm, sd, params)
             for (e, n) in CONDS for arm in arms for sd in range(SEEDS)
             if not os.path.exists(blk_path(e, n, arm, sd))]
    cost = {"e3": 4, "e2": 2}
    tasks.sort(key=lambda t: -(t[1] ** 2) * cost.get(t[0], 1))
    print(f"{len(tasks)} blocks x {EPISODES} episodes (resume-aware)")
    t0 = time.time()
    if tasks:
        with Pool(8, initializer=_init) as pool:
            for i, (args, rows, per_user) in enumerate(
                    pool.imap_unordered(run_block, tasks, chunksize=1)):
                e, n, arm, sd = args
                np.savez(blk_path(e, n, arm, sd), rows=rows, pu=per_user)
                print(f"  [{i+1}/{len(tasks)}] {key(e, n, arm)} s{sd}  "
                      f"{time.time()-t0:.0f}s", flush=True)
    data = {}
    for (e, n) in CONDS:
        for arm in arms:
            rows, pus = [], []
            for sd in range(SEEDS):
                d = np.load(blk_path(e, n, arm, sd))
                rows.append(d["rows"])
                pus.append(d["pu"])
            data[key(e, n, arm)] = np.stack(rows)
            data["pu_" + key(e, n, arm)] = np.stack(pus)
    np.savez_compressed(out_path, fields=np.array(FIELDS), **data)
    print(f"done in {time.time()-t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "main")
