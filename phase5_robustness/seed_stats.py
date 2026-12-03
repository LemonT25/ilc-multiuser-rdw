"""Phase-5 experiment 1: seed-level recomputation of all headline
paired tests (episode-level pairing overstates dof; episodes within
a seed share the walker-rng stream head, so the conservative unit is the
seed).

For every headline claim we report OLD (episode-level paired t, dof=S*E-1=249)
vs NEW (seed-level paired t on the 5 per-seed mean differences, dof=4; this is
the exact paired t on the seed means and a conservative approximation of a
mixed-effects model with seed random intercepts). Two-sided p values.

Covers: Phase-2 main comparison (cfc vs base/indep, indep vs base, E1-E5),
MDbR, Gini fairness deltas, Phase-2 ablations (incl. new no_margin arm when
available), Phase-4 MARL comparison (per policy seed), Phase-3 predictor
retention + noise sigma=1.0 arm.

Output: phase5_robustness/seed_stats.md
Run: nice -n 10 python phase5_robustness/seed_stats.py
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

F = {f: i for i, f in enumerate(FIELDS)}
F3 = None  # phase3 fields (superset), set in main


def tests(a, b):
    """a, b: [S, E] episode matrices, paired. Returns dict with old/new t,p."""
    d = a - b
    flat = d.ravel()
    t_old = flat.mean() / max(flat.std(ddof=1) / np.sqrt(flat.size), 1e-12)
    p_old = 2 * stats.t.sf(abs(t_old), flat.size - 1)
    sm = d.mean(axis=1)                      # per-seed mean diffs
    t_new = sm.mean() / max(sm.std(ddof=1) / np.sqrt(len(sm)), 1e-12)
    p_new = 2 * stats.t.sf(abs(t_new), len(sm) - 1)
    return dict(delta=flat.mean(), t_old=t_old, p_old=p_old,
                t_new=t_new, p_new=p_new, seed_means=sm)


def fmt_p(p):
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def verdict(r, alpha=0.05):
    so, sn = r["p_old"] < alpha, r["p_new"] < alpha
    if so and sn:
        return "survives"
    if so and not sn:
        return "**loses sig.**"
    if not so and not sn:
        return "ns->ns"
    return "**gains sig.**"


def row(name, r):
    return (f"| {name} | {r['delta']:+.2f} | {r['t_old']:+.1f} | "
            f"{fmt_p(r['p_old'])} | {r['t_new']:+.1f} | {fmt_p(r['p_new'])} | "
            f"{verdict(r)} |")


HDR = ("| comparison | delta | t(ep,df249) | p(ep) | t(seed,df4) | p(seed) | "
       "verdict |")
SEP = "|---|---|---|---|---|---|---|"


def get(npz, k, field, fields=None):
    fmap = F if fields is None else {f: i for i, f in enumerate(fields)}
    return npz[k][:, :, fmap[field]]


def main():
    comp = np.load(os.path.join(ROOT, "eval2", "compare.npz"),
                   allow_pickle=True)
    abl = np.load(os.path.join(ROOT, "eval2", "ablations.npz"),
                  allow_pickle=True)
    p3 = np.load(os.path.join(ROOT, "phase3", "main.npz"), allow_pickle=True)
    p3n = np.load(os.path.join(ROOT, "phase3", "noise.npz"),
                  allow_pickle=True)
    f3 = list(p3["fields"])
    marl = np.load(os.path.join(ROOT, "phase4_marl", "marl_v2.npz"),
                   allow_pickle=True)
    f4 = list(marl["fields"])
    marg_path = os.path.join(_HERE, "margin_abl.npz")
    marg = (np.load(marg_path, allow_pickle=True)
            if os.path.exists(marg_path) else None)

    L = ["# Seed-level statistics recomputation", "",
         "Unit of pairing changed from episode (dof=249) to seed (dof=4): "
         "paired t on the 5 per-seed mean differences. alpha=0.05 "
         "two-sided; 'survives' = significant under both.", ""]

    # -------- Phase-2 main comparison
    L += ["## Phase-2 main comparison (resets_total)", "", HDR, SEP]
    for (e, n) in ENV_N:
        b = get(comp, key(e, n, "base"), "resets_total")
        i_ = get(comp, key(e, n, "indep"), "resets_total")
        c = get(comp, key(e, n, "cfc"), "resets_total")
        L.append(row(f"{e} n{n} cfc-base", tests(c, b)))
        L.append(row(f"{e} n{n} cfc-indep", tests(c, i_)))
        L.append(row(f"{e} n{n} indep-base", tests(i_, b)))

    # -------- MDbR
    L += ["", "## Phase-2 MDbR (cfc-base)", "", HDR, SEP]
    for (e, n) in ENV_N:
        r = tests(get(comp, key(e, n, "cfc"), "mdbr"),
                  get(comp, key(e, n, "base"), "mdbr"))
        L.append(row(f"{e} n{n} mdbr cfc-base", r))

    # -------- Gini fairness cost
    L += ["", "## Phase-2 fairness (gini_resets, cfc-base; + = cfc less "
          "fair)", "", HDR, SEP]
    for (e, n) in ENV_N:
        r = tests(get(comp, key(e, n, "cfc"), "gini_resets"),
                  get(comp, key(e, n, "base"), "gini_resets"))
        L.append(row(f"{e} n{n} gini cfc-base", r))

    # -------- ablations (vs cfc; + = worse than cfc)
    L += ["", "## Phase-2 ablations (resets_total, arm-cfc)", "", HDR, SEP]
    modes = ["no_fear", "local", "no_timing", "naive"]
    for (e, n) in [("e2", 3), ("e3", 6), ("e5", 2)]:
        c = get(comp, key(e, n, "cfc"), "resets_total")
        for m in modes:
            r = tests(get(abl, f"{e}_n{n}_{m}", "resets_total"), c)
            L.append(row(f"{e} n{n} {m}-cfc", r))
        if marg is not None:
            r = tests(get(marg, f"{e}_n{n}_no_margin", "resets_total"), c)
            L.append(row(f"{e} n{n} no_margin-cfc", r))

    # -------- Phase-3 retention
    L += ["", "## Phase-3 predictor arms (resets_total)", "", HDR, SEP]
    p3conds = [("e2", 2), ("e2", 3), ("e3", 4), ("e3", 8), ("e5b", 2)]
    for (e, n) in p3conds:
        b = get(comp, key(e, n, "base"), "resets_total")
        c = get(comp, key(e, n, "cfc"), "resets_total")
        i_ = get(comp, key(e, n, "indep"), "resets_total")
        res = get(p3, f"{e}_n{n}_res", "resets_total", f3)
        gru = get(p3, f"{e}_n{n}_gru", "resets_total", f3)
        phi = get(p3, f"{e}_n{n}_phi", "resets_total", f3)
        go = get(p3, f"{e}_n{n}_go", "resets_total", f3)
        L.append(row(f"{e} n{n} res-base", tests(res, b)))
        L.append(row(f"{e} n{n} phi-base", tests(phi, b)))
        L.append(row(f"{e} n{n} res-cfc", tests(res, c)))
        L.append(row(f"{e} n{n} res-indep", tests(res, i_)))
        L.append(row(f"{e} n{n} res-gru", tests(res, gru)))
        L.append(row(f"{e} n{n} go-cfc", tests(go, c)))
        n1 = get(p3n, f"{e}_n{n}_n1.0", "resets_total", f3)
        L.append(row(f"{e} n{n} noise1.0-base", tests(n1, b)))

    # -------- Phase-4 MARL (per policy seed; eval-seed-level t, dof=4)
    L += ["", "## Phase-4 MARL (resets_total; one line per policy seed)",
          "", HDR, SEP]
    for (e, n) in ENV_N:
        b4 = get(comp, key(e, n, "base"), "resets_total")
        c4 = get(comp, key(e, n, "cfc"), "resets_total")
        for ps in range(3):
            m = get(marl, f"{e}_n{n}_marl{ps}", "resets_total", f4)
            L.append(row(f"{e} n{n} marl{ps}-cfc", tests(m, c4)))
        for ps in range(3):
            m = get(marl, f"{e}_n{n}_marl{ps}", "resets_total", f4)
            L.append(row(f"{e} n{n} marl{ps}-base", tests(m, b4)))

    # -------- summary of verdict flips
    flips = [ln for ln in L if "loses sig." in ln or "gains sig." in ln]
    L += ["", "## Verdict changes (episode-level significant, seed-level "
          "not, or vice versa)", ""]
    L += (flips if flips else ["(none)"])

    out = os.path.join(_HERE, "seed_stats.md")
    with open(out, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
