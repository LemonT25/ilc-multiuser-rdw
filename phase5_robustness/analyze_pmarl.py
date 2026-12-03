"""Phase-5 exp 5 analysis: action-set-aligned MAPPO (pmarl) vs cfc / base /
indep / Phase-4 marl on the E2/E3 cells. Episode- and seed-level paired t.

Run: nice -n 10 python phase5_robustness/analyze_pmarl.py
"""
import os
import sys

import numpy as np
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval2"))
from run_compare import FIELDS, key  # noqa: E402

F = {f: i for i, f in enumerate(FIELDS)}
CONDS = [("e2", 2), ("e2", 3), ("e3", 2), ("e3", 4), ("e3", 6), ("e3", 8)]


def ts(a, b):
    d = a - b
    fl = d.ravel()
    t_ep = fl.mean() / max(fl.std(ddof=1) / np.sqrt(fl.size), 1e-12)
    sm = d.mean(axis=1)
    t_sd = sm.mean() / max(sm.std(ddof=1) / np.sqrt(len(sm)), 1e-12)
    return fl.mean(), t_ep, t_sd, 2 * stats.t.sf(abs(t_sd), len(sm) - 1)


def main():
    comp = np.load(os.path.join(ROOT, "eval2", "compare.npz"),
                   allow_pickle=True)
    marl = np.load(os.path.join(ROOT, "phase4_marl", "marl_v2.npz"),
                   allow_pickle=True)
    f4 = list(marl["fields"])
    pm = np.load(os.path.join(_HERE, "pmarl.npz"), allow_pickle=True)
    fp = list(pm["fields"])
    FP = {f: i for i, f in enumerate(fp)}
    F4 = {f: i for i, f in enumerate(f4)}

    L = ["# Exp 5: action-set-aligned MAPPO (pmarl)", "",
         "pmarl = Phase-4 MAPPO + cfc action set (proactive commanded reset "
         "8 dirs + slow, cycle decisions every 0.5 s) + interval reward. "
         "3 policy seeds, best-val ckpt, deterministic eval, Phase-2 "
         "protocol.", "",
         "| cond | base | cfc | marl(P4, mean) | pmarl (3 seeds) | "
         "proact/ep | slow/ep | d(pmarl-cfc) t_seed range | "
         "d(pmarl-marl) t_seed range |", "|" + "---|" * 9]
    for (e, n) in CONDS:
        b = comp[key(e, n, "base")][:, :, F["resets_total"]]
        c = comp[key(e, n, "cfc")][:, :, F["resets_total"]]
        m4 = [marl[f"{e}_n{n}_marl{k}"][:, :, F4["resets_total"]]
              for k in range(3)]
        pms = [pm[f"{e}_n{n}_pmarl{k}"][:, :, FP["resets_total"]]
               for k in range(3)]
        pro = np.mean([pm[f"{e}_n{n}_pmarl{k}"][:, :, FP["resets_proact"]]
                       .mean() for k in range(3)])
        slo = np.mean([pm[f"{e}_n{n}_pmarl{k}"][:, :, FP["n_slow"]].mean()
                       for k in range(3)])
        tc = [ts(p, c)[2] for p in pms]
        tm = [ts(p, m) [2] for p, m in zip(pms, m4)]
        pmean = np.mean([p.mean() for p in pms])
        psd = np.std([p.mean() for p in pms])
        m4mean = np.mean([m.mean() for m in m4])
        L.append(
            f"| {e} n{n} | {b.mean():.1f} | {c.mean():.1f} | {m4mean:.1f} | "
            f"{pmean:.1f}±{psd:.1f} | {pro:.1f} | {slo:.1f} | "
            f"[{min(tc):+.1f},{max(tc):+.1f}] | [{min(tm):+.1f},{max(tm):+.1f}] |")
    L += ["", "pmarl vs base (seed-level t range over policy seeds):", ""]
    for (e, n) in CONDS:
        b = comp[key(e, n, "base")][:, :, F["resets_total"]]
        tb = [ts(pm[f"{e}_n{n}_pmarl{k}"][:, :, FP["resets_total"]], b)[2]
              for k in range(3)]
        L.append(f"- {e} n{n}: [{min(tb):+.1f}, {max(tb):+.1f}]")
    out = os.path.join(_HERE, "pmarl_table.md")
    with open(out, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
