"""Offline predictor quality on held-out multi-user episodes (val split).

Reports ADE/FDE@3s for CV / Phi / blackbox / Phi+residual, overall and on
the deployment-critical subsets: dirty history (right after a reset) and
slow-active windows (gain intervention in force). Places the learned
predictors on the noise-budget axis via their FDE@3s.

Run: nice -n 10 python -m phase3.eval_pred_mu
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "8")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase3.models import TrajNet, Normalizer, predict
from phase3.gen_data_mu import DATA_DIR, GROUPS
from phase3.train_mu import RES_DIR, SEEDS, load


def err(pred, fut):
    d = np.hypot(*(pred - fut).transpose(2, 0, 1))     # (N, 30)
    return d.mean(axis=1), d[:, -1]                    # ade, fde per window


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(8)
    out_rows = []
    npz = {}
    for group in GROUPS:
        va = load(group, "val")
        subsets = {"all": np.ones(len(va["fut"]), bool),
                   "hist_dirty": ~va["hist_clean"],
                   "slow": va["ctx"][:, 4] > 0}
        preds = {"cv": va["cv"], "phi": va["phi"]}
        for kind in ("bb", "res"):
            ps = []
            for seed in SEEDS:
                ck = torch.load(os.path.join(RES_DIR,
                                             f"{kind}_{group}_s{seed}.pt"),
                                map_location=device, weights_only=False)
                model = TrajNet(use_phi=(kind == "res")).to(device)
                model.load_state_dict(ck["state"])
                norm = Normalizer.from_state(ck["norm"])
                ps.append(predict(model, norm, va, device))
            preds[kind] = ps                      # per-seed list
        for sub, m in subsets.items():
            row = {"group": group, "subset": sub, "n": int(m.sum())}
            for name, p in preds.items():
                if isinstance(p, list):
                    ades = [err(pp[m], va["fut"][m])[0].mean() for pp in p]
                    fdes = [err(pp[m], va["fut"][m])[1].mean() for pp in p]
                    row[name] = (float(np.mean(ades)), float(np.std(ades)),
                                 float(np.mean(fdes)))
                else:
                    a, f = err(p[m], va["fut"][m])
                    row[name] = (float(a.mean()), 0.0, float(f.mean()))
            out_rows.append(row)
            npz[f"{group}_{sub}"] = np.array(
                [row[nm][0] for nm in ("cv", "phi", "bb", "res")]
                + [row[nm][2] for nm in ("cv", "phi", "bb", "res")])
    print(f"{'group':5s} {'subset':10s} {'n':>6s} | ADE3s (FDE3s) m")
    for r in out_rows:
        cells = "  ".join(
            f"{nm} {r[nm][0]:.3f}±{r[nm][1]:.3f} ({r[nm][2]:.3f})"
            if nm in ("bb", "res") else f"{nm} {r[nm][0]:.3f} ({r[nm][2]:.3f})"
            for nm in ("cv", "phi", "bb", "res"))
        print(f"{r['group']:5s} {r['subset']:10s} {r['n']:6d} | {cells}")
    np.savez(os.path.join(RES_DIR, "pred_eval_mu.npz"), **npz)
    print(f"-> {os.path.join(RES_DIR, 'pred_eval_mu.npz')}")


if __name__ == "__main__":
    main()
