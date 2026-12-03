"""Phase-5 analysis for experiments 3 (margin ablation) and 4
(self-avoiding walkers). Reads margin_abl.npz / avoid.npz plus the Phase-2
compare.npz / ablations.npz reference arms. Seed-level paired t (dof=4)
alongside episode-level t (dof=249).

Output: phase5_robustness/margin_avoid.md
Run: nice -n 10 python phase5_robustness/analyze5.py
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


def ts(a, b):
    """Episode + seed-level paired t. a, b: [S,E]."""
    d = a - b
    fl = d.ravel()
    t_ep = fl.mean() / max(fl.std(ddof=1) / np.sqrt(fl.size), 1e-12)
    sm = d.mean(axis=1)
    t_sd = sm.mean() / max(sm.std(ddof=1) / np.sqrt(len(sm)), 1e-12)
    p_sd = 2 * stats.t.sf(abs(t_sd), len(sm) - 1)
    return fl.mean(), t_ep, t_sd, p_sd


def g(npz, k, f):
    return npz[k][:, :, F[f]]


def main():
    comp = np.load(os.path.join(ROOT, "eval2", "compare.npz"),
                   allow_pickle=True)
    abl = np.load(os.path.join(ROOT, "eval2", "ablations.npz"),
                  allow_pickle=True)
    L = []

    # ================= experiment 3: margin ablation =================
    mp = os.path.join(_HERE, "margin_abl.npz")
    if os.path.exists(mp):
        marg = np.load(mp, allow_pickle=True)
        L += ["# Exp 3: single-factor margin-gate ablation (no_margin)", "",
              "no_margin = full cfc minus the margin gate (best candidate "
              "applied unconditionally). naive shown for context (removes "
              "do() comparison AND candidate search).", "",
              "| cond | base | cfc | no_margin | d(nm-cfc) [t_ep/t_seed, p] |"
              " naive | nm interv now/at/slow | cfc interv now/at/slow |",
              "|---|---|---|---|---|---|---|---|"]
        for (e, n) in [("e2", 3), ("e3", 6), ("e5", 2)]:
            kb, kc = key(e, n, "base"), key(e, n, "cfc")
            km = f"{e}_n{n}_no_margin"
            b = g(comp, kb, "resets_total")
            c = g(comp, kc, "resets_total")
            m = g(marg, km, "resets_total")
            nv = g(abl, f"{e}_n{n}_naive", "resets_total")
            d, tep, tsd, psd = ts(m, c)
            iv = tuple(g(marg, km, f"coord_interv_{x}").mean()
                       for x in ("now", "at", "slow"))
            ivc = tuple(g(comp, kc, f"coord_interv_{x}").mean()
                        for x in ("now", "at", "slow"))
            L.append(
                f"| {e} n{n} | {b.mean():.1f} | {c.mean():.1f} | "
                f"{m.mean():.1f} | {d:+.1f} [{tep:+.1f}/{tsd:+.1f}, "
                f"p={psd:.3g}] | {nv.mean():.1f} | "
                f"{iv[0]:.1f}/{iv[1]:.1f}/{iv[2]:.1f} | "
                f"{ivc[0]:.1f}/{ivc[1]:.1f}/{ivc[2]:.1f} |")
        L += ["", "no_margin vs base (does the unconditional variant still "
              "beat doing nothing?):", ""]
        for (e, n) in [("e2", 3), ("e3", 6), ("e5", 2)]:
            b = g(comp, key(e, n, "base"), "resets_total")
            m = g(np.load(mp, allow_pickle=True), f"{e}_n{n}_no_margin",
                  "resets_total")
            d, tep, tsd, psd = ts(m, b)
            L.append(f"- {e} n{n}: d={d:+.1f} (t_ep {tep:+.1f}, t_seed "
                     f"{tsd:+.1f}, p={psd:.3g})")
        L.append("")

    # ================= experiment 4: self-avoiding walkers ============
    ap = os.path.join(_HERE, "avoid.npz")
    if os.path.exists(ap):
        av = np.load(ap, allow_pickle=True)
        L += ["# Exp 4: self-avoiding walker probe (e3 n4 / n8)", "",
              "k = avoidance strength [rad/s] (0 = Phase-2 original, from "
              "compare.npz). Pair channel = user-user resets per episode "
              "(pair events x2). B = base - arm net benefit "
              "(resets_total).", ""]
        for (e, n) in [("e3", 4), ("e3", 8)]:
            L += [f"## {e} n{n}", "",
                  "| k | base tot (w/u) | pair ev | cfc tot (w/u/p) | "
                  "B_cfc [t_seed] | indep tot | B_indep [t_seed] | "
                  "d(cfc-indep) [t_seed] |",
                  "|---|---|---|---|---|---|---|---|"]
            for kk in [0.0, 0.5, 1.0, 2.0]:
                if kk == 0.0:
                    kb, ki, kc = (key(e, n, a)
                                  for a in ("base", "indep", "cfc"))
                    src_b = src_i = src_c = comp
                else:
                    kb = f"{e}_n{n}_base_k{kk}"
                    ki = f"{e}_n{n}_indep_k{kk}"
                    kc = f"{e}_n{n}_cfc_k{kk}"
                    src_b = src_i = src_c = av
                b = g(src_b, kb, "resets_total")
                bw = g(src_b, kb, "resets_wall").mean()
                bu = g(src_b, kb, "resets_user").mean()
                pe = g(src_b, kb, "user_events").mean()
                c = g(src_c, kc, "resets_total")
                cw = g(src_c, kc, "resets_wall").mean()
                cu = g(src_c, kc, "resets_user").mean()
                cp = g(src_c, kc, "resets_proact").mean()
                i_ = g(src_i, ki, "resets_total")
                _, _, tbc, _ = ts(b, c)
                _, _, tbi, _ = ts(b, i_)
                _, _, tci, pci = ts(c, i_)
                L.append(
                    f"| {kk} | {b.mean():.1f} ({bw:.0f}/{bu:.0f}) | "
                    f"{pe:.1f} | {c.mean():.1f} ({cw:.0f}/{cu:.0f}/"
                    f"{cp:.0f}) | {b.mean()-c.mean():+.1f} [{tbc:+.1f}] | "
                    f"{i_.mean():.1f} | {b.mean()-i_.mean():+.1f} "
                    f"[{tbi:+.1f}] | {c.mean()-i_.mean():+.1f} "
                    f"[{tci:+.1f}, p={pci:.3g}] |")
            L.append("")
        # channel shrink + benefit erosion summary
        L += ["## Erosion summary", ""]
        for (e, n) in [("e3", 4), ("e3", 8)]:
            b0u = g(comp, key(e, n, "base"), "resets_user").mean()
            b0 = g(comp, key(e, n, "base"), "resets_total").mean()
            c0 = g(comp, key(e, n, "cfc"), "resets_total").mean()
            i0 = g(comp, key(e, n, "indep"), "resets_total").mean()
            for kk in [0.5, 1.0, 2.0]:
                bu = g(av, f"{e}_n{n}_base_k{kk}", "resets_user").mean()
                b = g(av, f"{e}_n{n}_base_k{kk}", "resets_total").mean()
                c = g(av, f"{e}_n{n}_cfc_k{kk}", "resets_total").mean()
                i_ = g(av, f"{e}_n{n}_indep_k{kk}", "resets_total").mean()
                L.append(
                    f"- {e} n{n} k={kk}: pair channel {b0u:.1f} -> {bu:.1f} "
                    f"({100*(1-bu/b0u):.0f}% shrink); base total {b0:.1f} -> "
                    f"{b:.1f}; B_cfc {b0-c0:+.1f} -> {b-c:+.1f} "
                    f"({100*(b-c)/(b0-c0):.0f}% retained); B_indep "
                    f"{b0-i0:+.1f} -> {b-i_:+.1f}; coord increment "
                    f"{i0-c0:+.1f} -> {i_-c:+.1f}")
        L.append("")

    out = os.path.join(_HERE, "margin_avoid.md")
    with open(out, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
