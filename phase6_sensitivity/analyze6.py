"""Phase-6 analysis: candidate-set sensitivity (exp 1), horizon sensitivity
(exp 2), self-avoidance extension to low-coupling cells (exp 3).

Reads phase6_sensitivity/sens.npz + avoid_ext.npz plus reference arms from
eval2/compare.npz (heur / H=3 controls, k=0 references) and, for exp 3
context, phase5_robustness/avoid.npz. Episode-level and seed-level paired t
(dof=4), same conventions as phase5_robustness/analyze5.py.

Output: phase6_sensitivity/tables6.md (raw tables; R2_EXP.md is written by hand)
Run: nice -n 10 python phase6_sensitivity/analyze6.py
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
CONDS = [("e2", 3), ("e3", 6), ("e5b", 2)]


def ts(a, b):
    """Episode + seed-level paired t. a, b: [S,E]. Returns
    (mean diff, t_ep, t_seed, p_seed)."""
    d = a - b
    fl = d.ravel()
    t_ep = fl.mean() / max(fl.std(ddof=1) / np.sqrt(fl.size), 1e-12)
    sm = d.mean(axis=1)
    t_sd = sm.mean() / max(sm.std(ddof=1) / np.sqrt(len(sm)), 1e-12)
    p_sd = 2 * stats.t.sf(abs(t_sd), len(sm) - 1)
    return fl.mean(), t_ep, t_sd, p_sd


def g(npz, k, f):
    return npz[k][:, :, F[f]]


def arm_row(src, k):
    """Summary numbers for one arm block."""
    return dict(
        tot=g(src, k, "resets_total").mean(),
        proact=g(src, k, "resets_proact").mean(),
        slow=g(src, k, "coord_interv_slow").mean(),
        rollouts=g(src, k, "coord_rollouts").mean(),
        ms=g(src, k, "coord_ms_per_frame").mean(),
    )


def main():
    comp = np.load(os.path.join(ROOT, "eval2", "compare.npz"),
                   allow_pickle=True)
    sens = np.load(os.path.join(_HERE, "sens.npz"), allow_pickle=True)
    L = []

    # ============== exp 1: candidate-set sensitivity ==================
    L += ["# Exp 1: candidate-set sensitivity (heur-3 vs grid-8 vs grid-16)",
          "",
          "heur = paper's 3 heuristic directions (compare.npz cfc control, "
          "budget 14 rollouts/cycle); grid8/grid16 = uniform probe-guarded "
          "grids, budget scaled to 34/66. d = variant - heur (paired).", "",
          "| cond | base | heur | grid8 | grid16 | d(g8-heur) [t_sd, p] | "
          "d(g16-heur) [t_sd, p] | rollouts/ep h/g8/g16 | "
          "ms/frame h/g8/g16 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (e, n) in CONDS:
        b = g(comp, key(e, n, "base"), "resets_total")
        c = g(comp, key(e, n, "cfc"), "resets_total")
        g8 = g(sens, f"{e}_n{n}_grid8", "resets_total")
        g16 = g(sens, f"{e}_n{n}_grid16", "resets_total")
        d8, _, t8, p8 = ts(g8, c)
        d16, _, t16, p16 = ts(g16, c)
        rh = arm_row(comp, key(e, n, "cfc"))
        r8 = arm_row(sens, f"{e}_n{n}_grid8")
        r16 = arm_row(sens, f"{e}_n{n}_grid16")
        L.append(
            f"| {e} n{n} | {b.mean():.1f} | {c.mean():.1f} | {g8.mean():.1f}"
            f" | {g16.mean():.1f} | {d8:+.2f} [{t8:+.1f}, p={p8:.3g}] | "
            f"{d16:+.2f} [{t16:+.1f}, p={p16:.3g}] | "
            f"{rh['rollouts']:.0f}/{r8['rollouts']:.0f}/"
            f"{r16['rollouts']:.0f} | "
            f"{rh['ms']:.2f}/{r8['ms']:.2f}/{r16['ms']:.2f} |")
    L += ["", "Gain retention (B = base - arm) and intervention mix:", "",
          "| cond | B_heur | B_g8 | B_g16 | proact/ep h/g8/g16 | "
          "slow/ep h/g8/g16 |", "|---|---|---|---|---|---|"]
    for (e, n) in CONDS:
        b = g(comp, key(e, n, "base"), "resets_total").mean()
        rh = arm_row(comp, key(e, n, "cfc"))
        r8 = arm_row(sens, f"{e}_n{n}_grid8")
        r16 = arm_row(sens, f"{e}_n{n}_grid16")
        L.append(
            f"| {e} n{n} | {b - rh['tot']:+.1f} | {b - r8['tot']:+.1f} | "
            f"{b - r16['tot']:+.1f} | {rh['proact']:.1f}/{r8['proact']:.1f}/"
            f"{r16['proact']:.1f} | {rh['slow']:.1f}/{r8['slow']:.1f}/"
            f"{r16['slow']:.1f} |")
    # is the variant still significantly better than base? (load-bearing chk)
    L += ["", "Each variant vs base (does the gain itself survive?):", ""]
    for (e, n) in CONDS:
        b = g(comp, key(e, n, "base"), "resets_total")
        for tag, src in [("heur", comp), ("grid8", sens), ("grid16", sens)]:
            k = key(e, n, "cfc") if tag == "heur" else f"{e}_n{n}_{tag}"
            a = g(src, k, "resets_total")
            d, _, t, p = ts(b, a)
            L.append(f"- {e} n{n} {tag}: B={d:+.1f} (t_seed {t:+.1f}, "
                     f"p={p:.3g})")
    L.append("")

    # ============== exp 2: horizon sensitivity ========================
    L += ["# Exp 2: horizon sensitivity (H = 2 / 3 / 4 s, act = H/2)", "",
          "| cond | base | H2 | H3 (paper) | H4 | d(H2-H3) [t_sd, p] | "
          "d(H4-H3) [t_sd, p] |",
          "|---|---|---|---|---|---|---|"]
    for (e, n) in CONDS:
        b = g(comp, key(e, n, "base"), "resets_total")
        c = g(comp, key(e, n, "cfc"), "resets_total")
        h2 = g(sens, f"{e}_n{n}_H2", "resets_total")
        h4 = g(sens, f"{e}_n{n}_H4", "resets_total")
        d2, _, t2, p2 = ts(h2, c)
        d4, _, t4, p4 = ts(h4, c)
        L.append(
            f"| {e} n{n} | {b.mean():.1f} | {h2.mean():.1f} | {c.mean():.1f}"
            f" | {h4.mean():.1f} | {d2:+.2f} [{t2:+.1f}, p={p2:.3g}] | "
            f"{d4:+.2f} [{t4:+.1f}, p={p4:.3g}] |")
    L += ["", "Each H vs base + intervention mix:", "",
          "| cond | B_H2 | B_H3 | B_H4 | proact/ep 2/3/4 | slow/ep 2/3/4 | "
          "rollouts/ep 2/3/4 |", "|---|---|---|---|---|---|---|"]
    for (e, n) in CONDS:
        b = g(comp, key(e, n, "base"), "resets_total")
        rows = {}
        for tag, src in [("H2", sens), ("H3", comp), ("H4", sens)]:
            k = key(e, n, "cfc") if tag == "H3" else f"{e}_n{n}_{tag}"
            rows[tag] = (arm_row(src, k), *ts(b, g(src, k, "resets_total")))
        L.append(
            f"| {e} n{n} | "
            + " | ".join(f"{rows[t][1]:+.1f} [t {rows[t][3]:+.1f}, "
                         f"p={rows[t][4]:.2g}]" for t in ("H2", "H3", "H4"))
            + " | " + "/".join(f"{rows[t][0]['proact']:.1f}"
                               for t in ("H2", "H3", "H4"))
            + " | " + "/".join(f"{rows[t][0]['slow']:.1f}"
                               for t in ("H2", "H3", "H4"))
            + " | " + "/".join(f"{rows[t][0]['rollouts']:.0f}"
                               for t in ("H2", "H3", "H4")) + " |")
    L.append("")

    # ============== exp 3: self-avoidance extension ===================
    ap = os.path.join(_HERE, "avoid_ext.npz")
    if os.path.exists(ap):
        av = np.load(ap, allow_pickle=True)
        L += ["# Exp 3: self-avoidance probe on low-coupling cells "
              "(e2 n3 / e5b n2)", "",
              "k = avoidance strength [rad/s] (0 = compare.npz reference). "
              "Pairing at episode-seed level for k > 0.", ""]
        for (e, n) in [("e2", 3), ("e5b", 2)]:
            L += [f"## {e} n{n}", "",
                  "| k | base tot (w/u) | pair ev | cfc tot (w/u/p) | "
                  "B_cfc [t_seed, p] | indep tot | B_indep [t_seed] | "
                  "d(cfc-indep) [t_seed, p] |",
                  "|---|---|---|---|---|---|---|---|"]
            for kk in [0.0, 1.0, 2.0]:
                if kk == 0.0:
                    kb, ki, kc = (key(e, n, a)
                                  for a in ("base", "indep", "cfc"))
                    src = comp
                else:
                    kb = f"{e}_n{n}_base_k{kk}"
                    ki = f"{e}_n{n}_indep_k{kk}"
                    kc = f"{e}_n{n}_cfc_k{kk}"
                    src = av
                b = g(src, kb, "resets_total")
                bw = g(src, kb, "resets_wall").mean()
                bu = g(src, kb, "resets_user").mean()
                pe = g(src, kb, "user_events").mean()
                c = g(src, kc, "resets_total")
                cw = g(src, kc, "resets_wall").mean()
                cu = g(src, kc, "resets_user").mean()
                cp = g(src, kc, "resets_proact").mean()
                i_ = g(src, ki, "resets_total")
                _, _, tbc, pbc = ts(b, c)
                _, _, tbi, _ = ts(b, i_)
                _, _, tci, pci = ts(c, i_)
                L.append(
                    f"| {kk} | {b.mean():.1f} ({bw:.0f}/{bu:.1f}) | "
                    f"{pe:.1f} | {c.mean():.1f} ({cw:.0f}/{cu:.1f}/"
                    f"{cp:.1f}) | {b.mean()-c.mean():+.1f} [{tbc:+.1f}, "
                    f"p={pbc:.3g}] | {i_.mean():.1f} | "
                    f"{b.mean()-i_.mean():+.1f} [{tbi:+.1f}] | "
                    f"{c.mean()-i_.mean():+.1f} [{tci:+.1f}, "
                    f"p={pci:.3g}] |")
            L.append("")
        L += ["## Erosion summary (incl. phase5 e3 cells for context)", ""]
        av5p = os.path.join(ROOT, "phase5_robustness", "avoid.npz")
        av5 = np.load(av5p, allow_pickle=True) if os.path.exists(av5p) \
            else None
        cells = [("e2", 3, av), ("e5b", 2, av)]
        if av5 is not None:
            cells += [("e3", 4, av5), ("e3", 8, av5)]
        for (e, n, src) in cells:
            b0u = g(comp, key(e, n, "base"), "resets_user").mean()
            b0 = g(comp, key(e, n, "base"), "resets_total").mean()
            c0 = g(comp, key(e, n, "cfc"), "resets_total").mean()
            i0 = g(comp, key(e, n, "indep"), "resets_total").mean()
            for kk in [1.0, 2.0]:
                kb = f"{e}_n{n}_base_k{kk}"
                if kb not in src:
                    continue
                bu = g(src, kb, "resets_user").mean()
                b = g(src, kb, "resets_total").mean()
                c = g(src, f"{e}_n{n}_cfc_k{kk}", "resets_total").mean()
                i_ = g(src, f"{e}_n{n}_indep_k{kk}", "resets_total").mean()
                L.append(
                    f"- {e} n{n} k={kk}: pair channel {b0u:.1f} -> {bu:.1f} "
                    f"({100*(1-bu/max(b0u,1e-9)):.0f}% shrink); base "
                    f"{b0:.1f} -> {b:.1f}; B_cfc {b0-c0:+.1f} -> {b-c:+.1f} "
                    f"({100*(b-c)/max(b0-c0,1e-9):.0f}% retained); B_indep "
                    f"{b0-i0:+.1f} -> {b-i_:+.1f}; coord increment "
                    f"{i0-c0:+.1f} -> {i_-c:+.1f}")
        L.append("")

    out = os.path.join(_HERE, "tables6.md")
    with open(out, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
