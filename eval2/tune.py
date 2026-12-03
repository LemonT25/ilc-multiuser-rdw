"""Hyperparameter tuning for the CF-Coordinator -- E1/E2 ONLY (zero-training
generalization protocol: E3 population scaling and E4/E5 obstacle variants
are never touched here). Small paired grids, logged honestly to
eval2/tune_log.md; the frozen setting is written to eval2/tuned_params.json.

Stage 1: margin x w_dist       (w_tti=0.5, w_fear=0.5)
Stage 2: w_tti x w_fear        (margin/w_dist frozen from stage 1)
Selection: mean paired delta resets vs base over {e1 n2, e2 n3}; w_fear
additionally judged on responsibility Gini (should not hurt resets).

Run: nice -n 10 python eval2/tune.py
"""
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from murdw_sim import make_env, make_controller, TreasureHuntWalker
from cf_coord import SteppableSim, CFCoordinator

N_TARGETS = 30
SEEDS = 3
EPISODES = 15
CONDS = [("e1", 2, "apf", "r2c"), ("e2", 3, "apf", "r2c")]


def run_block(args):
    env_name, n, st, rs, seed, params = args
    rows = []
    for ep in range(EPISODES):
        sd = f"{seed}-{ep}"
        env = make_env(env_name)
        walkers = [TreasureHuntWalker(n_waypoints=N_TARGETS)
                   for _ in range(n)]
        sim = SteppableSim(env, walkers,
                           [make_controller(st) for _ in range(n)],
                           resetter=rs)
        if params is None:
            out = sim.run_episode(seed=sd)
            g = 0.0
        else:
            out = CFCoordinator(sim, mode="full", **params).run_episode(sd)
            g = out["gini_resets"]
        rows.append([sum(out["resets_total"]), g])
    return args[:5], np.array(rows)


def sweep(configs, pool):
    tasks = []
    for name, params in configs:
        for (e, n, st, rs) in CONDS:
            for sd in range(SEEDS):
                tasks.append(((e, n, st, rs, sd, params), name))
    res = {}
    for (args, rows), (task, name) in zip(
            pool.imap(run_block, [t for t, _ in tasks], chunksize=1), tasks):
        e, n = args[0], args[1]
        res.setdefault(name, {}).setdefault((e, n), []).append(rows)
    return {name: {c: np.concatenate(v) for c, v in d.items()}
            for name, d in res.items()}


def report(res, base, lines):
    scores = {}
    for name, d in sorted(res.items()):
        deltas, ginis = [], []
        for c, rows in d.items():
            db = rows[:, 0] - base[c][:, 0]
            deltas.append(db.mean())
            ginis.append(rows[:, 1].mean())
        s = float(np.mean(deltas))
        scores[name] = s
        msg = (f"| {name} | " + " | ".join(
            f"{d[c][:, 0].mean():.1f} ({(d[c][:, 0] - base[c][:, 0]).mean():+.1f})"
            for c in sorted(d)) + f" | {np.mean(ginis):.3f} |")
        lines.append(msg)
        print(msg, flush=True)
    return scores


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    lines = ["# CF-Coordinator tuning log (E1/E2 only)", "",
             f"{SEEDS} seeds x {EPISODES} episodes, paired vs base "
             "(apf + best Phase-1 resetter); values: resets/ep (delta vs "
             "base) per condition, then mean Gini.", ""]
    with Pool(8) as pool:
        base = sweep([("base", None)], pool)["base"]
        lines.append("| config | e1 n2 | e2 n3 | gini |")
        lines.append("|---|---|---|---|")
        lines.append("| base | " + " | ".join(
            f"{base[c][:, 0].mean():.1f}" for c in sorted(base)) + " | - |")

        stage1 = []
        for margin, w_dist in itertools.product([0.35, 0.75, 1.25],
                                                [0.0, 0.25, 0.5]):
            stage1.append((f"m{margin}_d{w_dist}",
                           dict(margin=margin, w_dist=w_dist)))
        print("stage 1: margin x w_dist")
        res1 = sweep(stage1, pool)
        sc1 = report(res1, base, lines)
        best1 = min(sc1, key=sc1.get)
        m, d = [float(x[1:]) for x in best1.split("_")]
        lines += ["", f"stage 1 best: {best1}", ""]
        print(f"stage 1 best: {best1}")

        stage2 = []
        for w_tti, w_fear in itertools.product([0.25, 0.5],
                                               [0.0, 0.5, 1.0]):
            stage2.append((f"t{w_tti}_f{w_fear}",
                           dict(margin=m, w_dist=d, w_tti=w_tti,
                                w_fear=w_fear)))
        print("stage 2: w_tti x w_fear")
        res2 = sweep(stage2, pool)
        sc2 = report(res2, base, lines)
        # w_fear pick: among configs within 0.5 resets of the best, prefer
        # lowest Gini (responsibility term must not cost resets)
        best_s = min(sc2.values())
        cand = [k for k, v in sc2.items() if v <= best_s + 0.5]
        def mgini(k):
            return float(np.mean([res2[k][c][:, 1].mean() for c in res2[k]]))
        best2 = min(cand, key=mgini)
        t, f = [float(x[1:]) for x in best2.split("_")]
        lines += ["", f"stage 2 best: {best2} (within 0.5 resets of best, "
                  "lowest Gini)", ""]
        print(f"stage 2 best: {best2}")

    params = dict(margin=m, w_dist=d, w_tti=t, w_fear=f)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "tuned_params.json"), "w") as fh:
        json.dump(params, fh, indent=1)
    lines += ["", f"frozen: `{params}`", f"({time.time()-t0:.0f}s)"]
    with open(os.path.join(here, "tune_log.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"frozen: {params}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
