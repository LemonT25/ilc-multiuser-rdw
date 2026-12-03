"""Phase-5 experiment 2: cost-model sensitivity of the net benefit.

Concern: the accounting counts a commanded (proactive) reset as
exactly 1 interruption, same UX cost as a forced wall/user reset. Here we
re-weight: weighted resets W(arm; w) = wall + user + w * proact, and net
benefit vs base B(w) = W(base) - W(arm) (base has proact = 0, so
B(w) = B(1) - (w-1) * proact_arm). For each condition and arm we sweep
w in {1.0, 1.25, 1.5, 2.0, 3.0}, report B(w) with seed-level paired t
(dof=4), and the flip point w* where B crosses 0:
    w* = (forced_base - forced_arm) / proact_arm.
Also reported: w*_sig, the w where seed-level significance (p<0.05) is lost
(scanned on a fine grid). Pure analysis over existing npz -- no re-simulation.

Arms: cfc, indep (eval2/compare.npz, 10 conds); res = Phi+residual predictor
coordinator (phase3/main.npz, 5 conds).

Output: phase5_robustness/cost_sens.md + cost_curves.csv
Run: nice -n 10 python phase5_robustness/cost_sens.py
"""
import os
import sys

import numpy as np
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval2"))
from run_compare import ENV_N, FIELDS, key  # noqa: E402

WS = [1.0, 1.25, 1.5, 2.0, 3.0]
FINE = np.arange(1.0, 12.001, 0.05)


def seed_t(d):
    sm = d.mean(axis=1)
    t = sm.mean() / max(sm.std(ddof=1) / np.sqrt(len(sm)), 1e-12)
    return t, 2 * stats.t.sf(abs(t), len(sm) - 1)


def wsum(npz, k, fields, w):
    f = {x: i for i, x in enumerate(fields)}
    a = npz[k]
    return (a[:, :, f["resets_wall"]] + a[:, :, f["resets_user"]]
            + w * a[:, :, f["resets_proact"]])


def main():
    comp = np.load(os.path.join(ROOT, "eval2", "compare.npz"),
                   allow_pickle=True)
    p3 = np.load(os.path.join(ROOT, "phase3", "main.npz"), allow_pickle=True)
    f2, f3 = FIELDS, list(p3["fields"])

    L = ["# Cost-model sensitivity", "",
         "B(w) = weighted resets(base) - weighted resets(arm), commanded "
         "resets weighted w. t = seed-level paired t (dof=4). w* = benefit "
         "flip point; w*sig = where seed-level p<0.05 is lost (fine grid, "
         "'>12' = beyond scan).", ""]
    csv = ["cond,arm," + ",".join(f"B_w{w}" for w in WS)
           + "," + ",".join(f"t_w{w}" for w in WS) + ",proact_per_ep,"
           "wstar,wstar_sig"]

    arms = [("cfc", comp, f2, ENV_N, lambda e, n, a: key(e, n, a)),
            ("indep", comp, f2, ENV_N, lambda e, n, a: key(e, n, a)),
            ("res", p3, f3,
             [("e2", 2), ("e2", 3), ("e3", 4), ("e3", 8), ("e5b", 2)],
             lambda e, n, a: f"{e}_n{n}_{a}")]

    for arm, npz, ff, conds, kf in arms:
        L += [f"## arm = {arm}", "",
              "| cond | proact/ep | " + " | ".join(f"B(w={w}) [t]"
                                                   for w in WS)
              + " | w* | w*sig |",
              "|" + "---|" * (len(WS) + 4)]
        for (e, n) in conds:
            base = wsum(comp, key(e, n, "base"), f2, 1.0)
            fmap = {x: i for i, x in enumerate(ff)}
            pro = npz[kf(e, n, arm)][:, :, fmap["resets_proact"]]
            cells, bs, ts = [], [], []
            for w in WS:
                d = base - wsum(npz, kf(e, n, arm), ff, w)
                t, p = seed_t(d)
                cells.append(f"{d.mean():+.1f} [{t:+.1f}]")
                bs.append(f"{d.mean():.3f}")
                ts.append(f"{t:.2f}")
            b1 = (base - wsum(npz, kf(e, n, arm), ff, 1.0)).mean()
            pm = pro.mean()
            wstar = 1.0 + b1 / pm if pm > 1e-9 else float("inf")
            wsig = None
            for w in FINE:
                d = base - wsum(npz, kf(e, n, arm), ff, w)
                t, p = seed_t(d)
                if not (p < 0.05 and d.mean() > 0):
                    wsig = w
                    break
            wsig_s = ">12" if wsig is None else f"{wsig:.2f}"
            wstar_s = "inf" if wstar == float("inf") else f"{wstar:.2f}"
            L.append(f"| {e} n{n} | {pm:.1f} | " + " | ".join(cells)
                     + f" | {wstar_s} | {wsig_s} |")
            csv.append(f"{e}_n{n},{arm}," + ",".join(bs) + ","
                       + ",".join(ts) + f",{pm:.2f},{wstar_s},{wsig_s}")
        L.append("")

    with open(os.path.join(_HERE, "cost_sens.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(_HERE, "cost_curves.csv"), "w") as fh:
        fh.write("\n".join(csv) + "\n")
    print("\n".join(L))
    print("-> cost_sens.md, cost_curves.csv")


if __name__ == "__main__":
    main()
