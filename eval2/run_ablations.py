"""Phase-2 ablations (5 seeds x 50 eps, paired with the compare arms):

  (a) no_fear    -- scoring keeps everything, selection drops the FeAR
                    responsibility bonus (w_fear = 0).
  (b) local      -- no ordering/coordination: per-user independent decisions,
                    joint scoring kept.
  (c) no_timing  -- no proactive timing: only direction choice at the
                    predicted forced-reset frame (no reset_now, no slow).
  (d) naive      -- naive single-rollout trigger (Ri et al. style), no do()
                    comparison, base resetter direction.

Representative environments: e2 n3 (tuned regime), e3 n6 (OOD density),
e5 n2 (OOD obstacle). Output: eval2/ablations.npz
Run: nice -n 10 python eval2/run_ablations.py
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from run_compare import run_block, FIELDS, tuned_params  # noqa: E402

CONDS = [("e2", 3), ("e3", 6), ("e5", 2)]
MODES = ["no_fear", "local", "no_timing", "naive"]
SEEDS = 5


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    params = tuned_params()
    tasks = []
    for (e, n) in CONDS:
        for mode in MODES:
            p = dict(params)
            if mode == "no_fear":
                p["w_fear"] = 0.0
            for sd in range(SEEDS):
                tasks.append((e, n, mode, sd, p))
    tasks.sort(key=lambda t: -(t[1] ** 2))
    print(f"{len(tasks)} blocks")
    t0 = time.time()
    results, pu = {}, {}
    with Pool(8) as pool:
        for i, (args, rows, per_user) in enumerate(
                pool.imap_unordered(run_block, tasks, chunksize=1)):
            e, n, mode, sd = args
            k = f"{e}_n{n}_{mode}"
            results.setdefault(k, {})[sd] = rows
            pu.setdefault(k, {})[sd] = per_user
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(tasks)}  {time.time()-t0:.0f}s",
                      flush=True)
    data = {}
    for k, per_seed in results.items():
        data[k] = np.stack([per_seed[sd] for sd in range(SEEDS)])
    for k, per_seed in pu.items():
        data["pu_" + k] = np.stack([per_seed[sd] for sd in range(SEEDS)])
    here = os.path.dirname(os.path.abspath(__file__))
    np.savez_compressed(os.path.join(here, "ablations.npz"),
                        fields=np.array(FIELDS), **data)
    print(f"done in {time.time()-t0:.0f}s -> eval2/ablations.npz")


if __name__ == "__main__":
    main()
