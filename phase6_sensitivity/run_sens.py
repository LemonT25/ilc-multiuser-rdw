"""Phase-6 experiments 1+2: candidate-set and horizon sensitivity.

Exp 1 (candidate set): cfc "full" with the 3 heuristic reset directions
(r2c / r2g / away-from-nearest, the paper's version = compare.npz control)
replaced by uniform probe-guarded direction grids:
    grid8   8 directions,  max_rollouts 14 -> 34 (scaled with candidate count)
    grid16  16 directions, max_rollouts 14 -> 66
Everything else (margin gate, FeAR tie-break, timing/slow candidates, greedy
joint search) unchanged. Answers Q6: does a denser candidate set change the
gain, and is "the do() comparison is load-bearing" robust to candidate density?

Exp 2 (horizon): cfc "full" with H in {2, 4} s (control H = 3 from
compare.npz), acting horizon scaled proportionally (H/2), cycle fixed 0.5 s.

Protocol: e2 n3 / e3 n6 / e5b n2, 5 seeds x 50 eps, episode seeds identical
to eval2 -> paired with compare.npz (avoid_k = 0 so virtual paths are
bit-identical across arms). Checkpointed per block in blocks_sens/.

Output: phase6_sensitivity/sens.npz
Run: nice -n 10 python phase6_sensitivity/run_sens.py
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval2"))
from run_compare import (BEST, FIELDS, N_TARGETS, EPISODES,  # noqa: E402
                         tuned_params)
from murdw_sim import make_env, make_controller, TreasureHuntWalker  # noqa
from cf_coord import SteppableSim, CFCoordinator  # noqa: E402

CONDS = [("e2", 3), ("e3", 6), ("e5b", 2)]
# variant tag -> extra CFCoordinator params on top of tuned_params()
VARIANTS = {
    "grid8":  dict(dir_cands="grid8", max_rollouts=34),
    "grid16": dict(dir_cands="grid16", max_rollouts=66),
    "H2":     dict(horizon=2.0, act_horizon=1.0),
    "H4":     dict(horizon=4.0, act_horizon=2.0),
}
SEEDS = 5
BLOCKS = os.path.join(_HERE, "blocks_sens")


def run_block(args):
    env_name, n, tag, seed, params = args
    st, rs = BEST[(env_name, n)]
    rows = np.zeros((EPISODES, len(FIELDS)))
    for ep in range(EPISODES):
        sd = f"{seed}-{ep}"
        env = make_env(env_name)
        walkers = [TreasureHuntWalker(n_waypoints=N_TARGETS)
                   for _ in range(n)]
        sim = SteppableSim(env, walkers,
                           [make_controller(st) for _ in range(n)],
                           resetter=rs)
        coord = CFCoordinator(sim, mode="full", **params)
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
            out.get("coord_time_per_frame", 0.0) * 1000,
            out.get("coord_rollouts", 0), out.get("coord_interv_now", 0),
            out.get("coord_interv_at", 0), out.get("coord_interv_slow", 0),
            (out.get("coord_fear_time", 0.0) / max(out["steps"], 1)) * 1000,
        ]
    return args[:4], rows


def key(env_name, n, tag):
    return f"{env_name}_n{n}_{tag}"


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.makedirs(BLOCKS, exist_ok=True)
    base = tuned_params()
    tasks = []
    for (e, n) in CONDS:
        for tag, extra in VARIANTS.items():
            p = dict(base)
            p.update(extra)
            for sd in range(SEEDS):
                tasks.append((e, n, tag, sd, p))
    # heaviest first: grid16 > grid8 > H4 > H2, denser cells first
    weight = {"grid16": 5, "grid8": 3, "H4": 2, "H2": 1}
    tasks.sort(key=lambda t: -(t[1] ** 2) * weight[t[2]])
    todo = [t for t in tasks if not os.path.exists(
        os.path.join(BLOCKS, f"{key(t[0], t[1], t[2])}_s{t[3]}.npy"))]
    print(f"{len(tasks)} blocks x {EPISODES} eps "
          f"({len(tasks) - len(todo)} checkpointed, resuming)", flush=True)
    t0 = time.time()
    if todo:
        with Pool(8) as pool:
            for i, (args, rows) in enumerate(
                    pool.imap_unordered(run_block, todo, chunksize=1)):
                e, n, tag, sd = args
                np.save(os.path.join(BLOCKS, f"{key(e, n, tag)}_s{sd}.npy"),
                        rows)
                print(f"  {i+1}/{len(todo)} {key(e, n, tag)} s{sd}  "
                      f"{time.time()-t0:.0f}s", flush=True)
    data = {}
    for (e, n) in CONDS:
        for tag in VARIANTS:
            k = key(e, n, tag)
            data[k] = np.stack([
                np.load(os.path.join(BLOCKS, f"{k}_s{sd}.npy"))
                for sd in range(SEEDS)])
    np.savez_compressed(os.path.join(_HERE, "sens.npz"),
                        fields=np.array(FIELDS), **data)
    print(f"done in {time.time()-t0:.0f}s -> phase6_sensitivity/sens.npz")


if __name__ == "__main__":
    main()
