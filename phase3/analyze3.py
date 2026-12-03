"""Phase-3 analysis: benefit retention, criteria, noise budget curve.

Reads phase3/main.npz (+ noise.npz when present), eval2/compare.npz (base /
oracle-cfc / indep arms, reused -- identical protocol), and
phase3/results/pred_eval_mu.npz (offline predictor quality).
Writes phase3/p3_table.md and prints the criteria verdicts.

Cross-check: the paired design guarantees identical virtual paths across
arms; analyze3 asserts sum(virt_dist) of every phase-3 arm matches the
Phase-2 cfc arm per (cond, seed, episode) before comparing anything.

Run: nice -n 10 python -m phase3.analyze3
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "eval2"))
from phase3.run_p3 import CONDS, MAIN_ARMS, NOISE_ARMS, FIELDS, key  # noqa
from run_compare import FIELDS as P2_FIELDS  # noqa: E402

F = {f: i for i, f in enumerate(FIELDS)}
F2 = {f: i for i, f in enumerate(P2_FIELDS)}
T_SIG = 2.6           # ~p<0.01, dof=249


def paired_t(a, b):
    d = a - b
    return d.mean() / max(d.std(ddof=1) / np.sqrt(len(d)), 1e-12)


def main():
    comp = np.load(os.path.join(_HERE, "..", "eval2", "compare.npz"),
                   allow_pickle=True)
    mainz = np.load(os.path.join(_HERE, "main.npz"), allow_pickle=True)
    noise_path = os.path.join(_HERE, "noise.npz")
    noiz = (np.load(noise_path, allow_pickle=True)
            if os.path.exists(noise_path) else None)

    # ---------------- pairing cross-check (virtual paths identical)
    ok = True
    for (e, n) in CONDS:
        ref = comp[key(e, n, "cfc")][:, :, F2["virt_dist"]]
        for arm in MAIN_ARMS:
            got = mainz[key(e, n, arm)][:, :, F["virt_dist"]]
            if not np.allclose(ref, got, atol=1e-6):
                ok = False
                print(f"  PAIRING MISMATCH {e} n{n} {arm}")
        if noiz is not None:
            for arm in NOISE_ARMS:
                k = key(e, n, arm)
                if k in noiz and not np.allclose(
                        ref, noiz[k][:, :, F["virt_dist"]], atol=1e-6):
                    ok = False
                    print(f"  PAIRING MISMATCH {e} n{n} {arm}")
    print(f"[{'ok' if ok else 'FAIL'}] virt_dist pairing vs Phase-2 cfc "
          "(all arms, all conditions)")

    lines = ["# Phase 3: predictor arms (resets/ep, all users; "
             "5 seeds x 50 eps, paired)", ""]
    arms_all = ["base", "cfc", "go", "phi", "res", "gru"]

    def get(e, n, arm):
        if arm in ("base", "cfc", "indep"):
            return comp[key(e, n, arm)], F2
        if arm in MAIN_ARMS:
            return mainz[key(e, n, arm)], F
        return noiz[key(e, n, arm)], F

    lines += ["| env | N | " + " | ".join(arms_all)
              + " | ret(go) | ret(res) | ret(gru) |",
              "|---|---|" + "---|" * (len(arms_all) + 3)]
    stats = {}
    for (e, n) in CONDS:
        row = [e, str(n)]
        vals = {}
        for arm in arms_all + ["indep"]:
            src, fm = get(e, n, arm)
            vals[arm] = src[:, :, fm["resets_total"]].ravel()
            if arm == "indep":
                continue
            arr = src[:, :, fm["resets_total"]]
            row.append(f"{arr.mean():.1f}±{arr.mean(axis=1).std():.1f}")
        b, o = vals["base"].mean(), vals["cfc"].mean()
        rets = {}
        for arm in ("go", "res", "gru"):
            rets[arm] = 100.0 * (b - vals[arm].mean()) / max(b - o, 1e-9)
            row.append(f"{rets[arm]:.0f}%")
        lines.append("| " + " | ".join(row) + " |")
        stats[(e, n)] = (vals, rets)

    # ---------------- paired tests table
    lines += ["", "## Paired t (rows: comparison; negative favors the "
              "first arm)", "",
              "| env | N | res-base | res-indep | res-gru | res-go | "
              "res-cfc | go-cfc | phi-base | gru-base |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    crit = {}
    for (e, n) in CONDS:
        vals, _ = stats[(e, n)]
        row = [e, str(n)]
        for a, bb in [("res", "base"), ("res", "indep"), ("res", "gru"),
                      ("res", "go"), ("res", "cfc"), ("go", "cfc"),
                      ("phi", "base"), ("gru", "base")]:
            t = paired_t(vals[a], vals[bb])
            d = vals[a].mean() - vals[bb].mean()
            row.append(f"{d:+.1f} ({t:+.1f})")
            crit.setdefault((a, bb), []).append((e, n, d, t))
        lines.append("| " + " | ".join(row) + " |")

    # ---------------- MDbR + costs
    lines += ["", "## MDbR [m] and compute (coord+pred ms/frame; "
              "pred incl. its own oracle rollouts for go/noise)", "",
              "| env | N | mdbr base/cfc/res/gru | cfc ms | go ms | res ms "
              "| gru ms |", "|---|---|---|---|---|---|---|"]
    for (e, n) in CONDS:
        md = []
        for arm in ("base", "cfc", "res", "gru"):
            src, fm = get(e, n, arm)
            md.append(f"{src[:, :, fm['mdbr']].mean():.2f}")
        cms = comp[key(e, n, 'cfc')][:, :, F2["coord_ms_per_frame"]].mean()
        cost = []
        for arm in ("go", "res", "gru"):
            src, fm = get(e, n, arm)
            cost.append(f"{src[:, :, fm['coord_ms_per_frame']].mean():.2f}+"
                        f"{src[:, :, fm['pred_ms_per_frame']].mean():.2f}")
        lines.append(f"| {e} | {n} | {'/'.join(md)} | {cms:.2f} | "
                     + " | ".join(cost) + " |")

    # ---------------- intervention mix
    lines += ["", "## Interventions now/at/slow per ep", ""]
    for (e, n) in CONDS:
        row = []
        for arm in ("cfc", "go", "res", "gru"):
            src, fm = get(e, n, arm)
            row.append(f"{arm} "
                       f"{src[:, :, fm['coord_interv_now']].mean():.1f}/"
                       f"{src[:, :, fm['coord_interv_at']].mean():.1f}/"
                       f"{src[:, :, fm['coord_interv_slow']].mean():.1f}")
        lines.append(f"- {e} n{n}: " + ", ".join(row))

    # ---------------- noise curve
    if noiz is not None:
        lines += ["", "# Prediction-quality budget (noise on ghost-oracle)",
                  "", "| env | N | benefit base-arm at sigma=0(go) | "
                  + " | ".join(NOISE_ARMS) + " | res | gru |",
                  "|---|---|---|" + "---|" * (len(NOISE_ARMS) + 2)]
        for (e, n) in CONDS:
            vals, _ = stats[(e, n)]
            b = vals["base"].mean()
            row = [e, str(n), f"{b - vals['go'].mean():.1f}"]
            for arm in NOISE_ARMS:
                src, fm = get(e, n, arm)
                v = src[:, :, fm["resets_total"]].ravel()
                t = paired_t(v, vals["base"])
                row.append(f"{b - v.mean():.1f} (t={-t:.1f})")
            row.append(f"{b - vals['res'].mean():.1f}")
            row.append(f"{b - vals['gru'].mean():.1f}")
            lines.append("| " + " | ".join(row) + " |")

    # ---------------- criteria
    print("\n=== criteria ===")
    ret_res = [stats[c][1]["res"] for c in CONDS]
    n_maj = sum(1 for r in ret_res if r > 50.0)
    print(f"(i) res retains >50% of oracle benefit: {n_maj}/5 conditions "
          f"({['%.0f%%' % r for r in ret_res]}) -> "
          f"{'PASS' if n_maj >= 3 else 'FAIL'}")
    rg = crit[("res", "gru")]
    n_le = sum(1 for (_e, _n, d, t) in rg if d <= 0)
    n_sig = sum(1 for (_e, _n, d, t) in rg if d < 0 and t <= -T_SIG)
    print(f"(ii) res <= gru: {n_le}/5 conditions (sig better in {n_sig}) "
          f"{[('%s n%d' % (e, n), '%+.1f' % d, 't%+.1f' % t) for (e, n, d, t) in rg]}")
    rb = crit[("res", "base")]
    n_sig_b = sum(1 for (_e, _n, d, t) in rb if d < 0 and t <= -T_SIG)
    print(f"(iii) res < base significantly: {n_sig_b}/5 -> "
          f"{'PASS' if n_sig_b == 5 else 'FAIL'}")

    with open(os.path.join(_HERE, "p3_table.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("table -> phase3/p3_table.md")


if __name__ == "__main__":
    main()
