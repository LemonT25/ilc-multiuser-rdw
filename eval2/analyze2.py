"""Phase-2 analysis: comparison tables, paired tests, ablations, criteria.

Reads eval2/compare.npz, eval2/ablations.npz, eval/baselines.npz (Phase-1
cross-check). Writes eval2/compare_table.md and prints the criteria verdicts.
Run: nice -n 10 python eval2/analyze2.py
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from run_compare import ENV_N, BEST, FIELDS, key  # noqa: E402

F = {f: i for i, f in enumerate(FIELDS)}
T_SIG = 2.6   # ~p<0.01, dof=249


def paired_t(a, b):
    d = a - b
    return d.mean() / max(d.std(ddof=1) / np.sqrt(len(d)), 1e-12)


def col(data, k, field):
    return data[k][:, :, F[field]].ravel()


def seed_stat(data, k, field):
    arr = data[k][:, :, F[field]]
    return arr.mean(), arr.mean(axis=1).std()


def main():
    comp = np.load(os.path.join(_HERE, "compare.npz"), allow_pickle=True)
    abl_path = os.path.join(_HERE, "ablations.npz")
    abl = np.load(abl_path, allow_pickle=True) if os.path.exists(abl_path) \
        else None
    p1 = np.load(os.path.join(_HERE, "..", "eval", "baselines.npz"),
                 allow_pickle=True)
    p1_fields = list(p1["fields"])
    lines = []

    # ---------------- Phase-1 cross-check: base arm must reproduce Phase 1
    print("=== Phase-1 cross-check (base arm vs eval/baselines.npz) ===")
    ok_all = True
    for (e, n) in ENV_N:
        st, rs = BEST[(e, n)]
        ours = comp[key(e, n, "base")][:, :, F["resets_total"]]
        theirs = p1[f"{e}_n{n}_{rs}_{st}"][:, :,
                                           p1_fields.index("resets_total")]
        same = np.array_equal(ours, theirs)
        ok_all &= same
        if not same:
            print(f"  MISMATCH {e} n{n}: {ours.mean():.2f} vs "
                  f"{theirs.mean():.2f}")
    print(f"[{'ok' if ok_all else 'FAIL'}] base arm bit-matches Phase 1 "
          "for all 10 conditions")

    # ---------------- main table
    lines += ["# Phase 2 comparison (resets/ep, all users; paired, "
              "5 seeds x 50 eps)", "",
              "| env | N | base (w/u) | indep (w/u/p) | cfc (w/u/p) | "
              "d(cfc-base) t | d(cfc-indep) t | d(indep-base) t |",
              "|---|---|---|---|---|---|---|---|"]
    crit_i = []
    for (e, n) in ENV_N:
        row = [e, str(n)]
        vals = {}
        for arm in ["base", "indep", "cfc"]:
            k = key(e, n, arm)
            m, sd = seed_stat(comp, k, "resets_total")
            w = comp[k][:, :, F["resets_wall"]].mean()
            u = comp[k][:, :, F["resets_user"]].mean()
            pr = comp[k][:, :, F["resets_proact"]].mean()
            vals[arm] = col(comp, k, "resets_total")
            if arm == "base":
                row.append(f"{m:.1f}±{sd:.1f} ({w:.0f}/{u:.0f})")
            else:
                row.append(f"{m:.1f}±{sd:.1f} ({w:.0f}/{u:.0f}/{pr:.0f})")
        t_cb = paired_t(vals["cfc"], vals["base"])
        t_ci = paired_t(vals["cfc"], vals["indep"])
        t_ib = paired_t(vals["indep"], vals["base"])
        row += [f"{vals['cfc'].mean()-vals['base'].mean():+.1f} ({t_cb:.1f})",
                f"{vals['cfc'].mean()-vals['indep'].mean():+.1f} ({t_ci:.1f})",
                f"{vals['indep'].mean()-vals['base'].mean():+.1f} "
                f"({t_ib:.1f})"]
        lines.append("| " + " | ".join(row) + " |")
        crit_i.append((e, n, t_cb, t_ci,
                       vals["cfc"].mean() - vals["base"].mean()))

    # ---------------- secondary metrics
    lines += ["", "## MDbR [m] | pair-dist p5 [m] | Gini(resets)", "",
              "| env | N | base | indep | cfc | t_mdbr(cfc-base) |",
              "|---|---|---|---|---|---|"]
    for (e, n) in ENV_N:
        row = [e, str(n)]
        for arm in ["base", "indep", "cfc"]:
            k = key(e, n, arm)
            md = comp[k][:, :, F["mdbr"]].mean()
            p5 = np.nanmean(comp[k][:, :, F["pair_dist_p5"]])
            g = comp[k][:, :, F["gini_resets"]].mean()
            row.append(f"{md:.2f} / {p5:.2f} / {g:.3f}")
        t_md = paired_t(col(comp, key(e, n, "cfc"), "mdbr"),
                        col(comp, key(e, n, "base"), "mdbr"))
        row.append(f"{t_md:+.1f}")
        lines.append("| " + " | ".join(row) + " |")

    # ---------------- coordinator cost + intervention mix
    lines += ["", "## Coordinator cost / intervention mix (cfc)", "",
              "| env | N | ms/frame | fear ms/fr | rollouts/ep | now/at/slow "
              "per ep |", "|---|---|---|---|---|---|"]
    for (e, n) in ENV_N:
        k = key(e, n, "cfc")
        lines.append(
            f"| {e} | {n} | {comp[k][:, :, F['coord_ms_per_frame']].mean():.2f}"
            f" | {comp[k][:, :, F['coord_fear_ms']].mean():.2f}"
            f" | {comp[k][:, :, F['coord_rollouts']].mean():.0f}"
            f" | {comp[k][:, :, F['coord_interv_now']].mean():.1f}/"
            f"{comp[k][:, :, F['coord_interv_at']].mean():.1f}/"
            f"{comp[k][:, :, F['coord_interv_slow']].mean():.1f} |")

    # ---------------- fairness cost: Gini paired deltas
    lines += ["", "## Gini(resets) paired delta cfc-base (fairness cost of "
              "coordination)", ""]
    for (e, n) in ENV_N:
        g_c = col(comp, key(e, n, "cfc"), "gini_resets")
        g_b = col(comp, key(e, n, "base"), "gini_resets")
        lines.append(f"- {e} n{n}: {g_b.mean():.3f} -> {g_c.mean():.3f} "
                     f"(d={g_c.mean()-g_b.mean():+.3f}, "
                     f"t={paired_t(g_c, g_b):+.1f})")

    # ---------------- debt-burden alignment (cfc arm)
    lines += ["", "## Responsibility alignment (cfc): corr(debt_u, resets_u) "
              "per condition (pooled episodes, n>2 only)", ""]
    for (e, n) in ENV_N:
        if n <= 2:
            continue
        pu = comp["pu_" + key(e, n, "cfc")]     # [S,E,n,2]
        r = pu[..., 0].reshape(-1, n)
        d = pu[..., 1].reshape(-1, n)
        cs = []
        for i in range(r.shape[0]):
            if r[i].std() > 0 and d[i].std() > 0:
                cs.append(np.corrcoef(r[i], d[i])[0, 1])
        lines.append(f"- {e} n{n}: mean within-episode corr = "
                     f"{np.mean(cs):.3f} ({len(cs)} eps)")

    # ---------------- ablations
    crit_ii = {}
    if abl is not None:
        lines += ["", "# Ablations (resets/ep; paired deltas vs cfc; "
                  "+ = worse than cfc)", "",
                  "| env | N | cfc | (a) no_fear | (b) local | (c) no_timing"
                  " | (d) naive |", "|---|---|---|---|---|---|---|"]
        for (e, n) in [("e2", 3), ("e3", 6), ("e5", 2)]:
            cfc = col(comp, key(e, n, "cfc"), "resets_total")
            row = [e, str(n), f"{cfc.mean():.1f}"]
            for mode in ["no_fear", "local", "no_timing", "naive"]:
                k = f"{e}_n{n}_{mode}"
                v = abl[k][:, :, F["resets_total"]].ravel()
                t = paired_t(v, cfc)
                row.append(f"{v.mean():.1f} ({v.mean()-cfc.mean():+.1f}, "
                           f"t={t:.1f})")
                crit_ii.setdefault(mode, []).append(t)
            lines.append("| " + " | ".join(row) + " |")
        # gini for the fear ablation
        lines += ["", "## Gini(resets): cfc vs no_fear", ""]
        for (e, n) in [("e2", 3), ("e3", 6), ("e5", 2)]:
            g_c = comp[key(e, n, "cfc")][:, :, F["gini_resets"]].mean()
            g_a = abl[f"{e}_n{n}_no_fear"][:, :, F["gini_resets"]].mean()
            t = paired_t(abl[f"{e}_n{n}_no_fear"][:, :,
                                                  F["gini_resets"]].ravel(),
                         col(comp, key(e, n, "cfc"), "gini_resets"))
            lines.append(f"- {e} n{n}: cfc {g_c:.3f} vs no_fear {g_a:.3f} "
                         f"(t={t:+.1f})")

    # ---------------- criteria verdicts
    print("\n=== criteria ===")
    sig_better = [(e, n) for (e, n, t, _, d) in crit_i
                  if t <= -T_SIG and d < 0]
    print(f"(i) cfc < base significantly (paired t<=-{T_SIG}): "
          f"{len(sig_better)}/10 -> "
          f"{'PASS' if len(sig_better) > 5 else 'FAIL'} {sig_better}")
    coord_sig = [(e, n) for (e, n, _, t, d) in crit_i if t <= -T_SIG]
    print(f"    coordination increment (cfc < indep): {len(coord_sig)}/10 "
          f"{coord_sig}")
    if crit_ii:
        for mode, ts in crit_ii.items():
            sig = sum(1 for t in ts if t >= T_SIG)
            print(f"(ii) ablation {mode}: significantly worse than cfc in "
                  f"{sig}/{len(ts)} envs (t={['%.1f' % t for t in ts]})")
    ood = [(e, n) for (e, n, t, _, d) in crit_i
           if e in ("e3", "e4", "e5", "e5b") and t <= -T_SIG]
    ood_all = [(e, n) for (e, n) in ENV_N if e in ("e3", "e4", "e5", "e5b")]
    print(f"(iii) zero-retune generalization: cfc sig. better on "
          f"{len(ood)}/{len(ood_all)} OOD conditions {ood}")

    with open(os.path.join(_HERE, "compare_table.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\ntable -> eval2/compare_table.md")


if __name__ == "__main__":
    main()
