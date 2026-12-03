"""Phase-5 experiment 3: single-factor margin-gate ablation.

New arm "no_margin": identical to cfc "full" (direction/timing/slow
candidates, best-candidate selection, FeAR tie-break) except the margin gate
against MAINTAIN is removed -- the best candidate is applied unconditionally.
Isolates the contribution of the do()-comparison gate itself, complementing
ablation (d) naive (which removes the whole do() comparison AND the candidate
search at once).

Protocol: e2 n3 / e3 n6 / e5 n2 (same representative envs as the Phase-2
ablations), 5 seeds x 50 eps, episode seeds identical to eval2 -> paired with
compare.npz (cfc/base) and ablations.npz (naive).

Output: phase5_robustness/margin_abl.npz
Run: nice -n 10 python phase5_robustness/run_margin.py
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
from run_compare import run_block, FIELDS, tuned_params  # noqa: E402

CONDS = [("e2", 3), ("e3", 6), ("e5", 2)]
SEEDS = 5


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    params = tuned_params()
    tasks = [(e, n, "no_margin", sd, params)
             for (e, n) in CONDS for sd in range(SEEDS)]
    tasks.sort(key=lambda t: -(t[1] ** 2))
    print(f"{len(tasks)} blocks x 50 eps")
    t0 = time.time()
    results, pu = {}, {}
    with Pool(8) as pool:
        for args, rows, per_user in pool.imap_unordered(
                run_block, tasks, chunksize=1):
            e, n, mode, sd = args
            k = f"{e}_n{n}_{mode}"
            results.setdefault(k, {})[sd] = rows
            pu.setdefault(k, {})[sd] = per_user
            print(f"  done {k} s{sd}  {time.time()-t0:.0f}s", flush=True)
    data = {k: np.stack([v[sd] for sd in range(SEEDS)])
            for k, v in results.items()}
    for k, v in pu.items():
        data["pu_" + k] = np.stack([v[sd] for sd in range(SEEDS)])
    np.savez_compressed(os.path.join(_HERE, "margin_abl.npz"),
                        fields=np.array(FIELDS), **data)
    print(f"done in {time.time()-t0:.0f}s -> phase5_robustness/margin_abl.npz")


if __name__ == "__main__":
    main()
