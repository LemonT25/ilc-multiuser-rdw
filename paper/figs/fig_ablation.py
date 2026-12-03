"""Ablation figure: remove one coordinator component at a time.

Grouped bars (resets/ep, across-seed std) for the full ILC and
its four ablations in the three ablation conditions; the dashed line in
each group is the reactive baseline of that condition. Key readings:
counterfactual scoring is the largest single component -- the naive
single-rollout trigger (Ri et al. style) is not just worse than the full
coordinator, it is worse than not intervening at all (bar above the
dashed baseline in all three conditions).

Data: eval2/compare.npz + eval2/ablations.npz.
Run: nice -n 10 python paper/figs/fig_ablation.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import figstyle as fs
from figstyle import plt

fs.setup()
cmp = fs.compare()
abl = fs.ablations()

CONDS = [("e2", 3), ("e3", 6), ("e5", 2)]
CLAB = ["E2 $\\cdot$ 3 users", "E3 $\\cdot$ 6 users", "E5 $\\cdot$ 2 users"]
ARMS = ["cfc", "no_fear", "no_timing", "local", "naive"]
ALAB = {"cfc": "full", "no_fear": "$-$responsibility",
        "no_timing": "$-$early resets", "local": "$-$user choice",
        "naive": "naive trigger"}
HATCH = {"cfc": None, "no_fear": None, "no_timing": "///", "local": "xxx",
         "naive": None}

fig, ax = plt.subplots(figsize=(fs.COLW, 2.0))
gw = len(ARMS) + 1.2
for g, (env, n) in enumerate(CONDS):
    for k, arm in enumerate(ARMS):
        src = cmp if arm == "cfc" else abl
        m, s = fs.seed_mean_std(src.col(env, n, arm, "resets_total"))
        x = g * gw + k
        ax.bar(x, m, 0.8, yerr=s, color=fs.C[arm], hatch=HATCH[arm],
               edgecolor="white", linewidth=0.4, error_kw=dict(lw=0.7),
               label=ALAB[arm] if g == 0 else None)
    bm = fs.seed_mean_std(cmp.col(env, n, "base", "resets_total"))[0]
    ax.plot([g * gw - 0.6, g * gw + len(ARMS) - 0.4], [bm, bm],
            color="#333333", lw=0.9, ls="--",
            label="reactive baseline" if g == 0 else None)
    # annotate naive vs baseline
    nm = fs.seed_mean_std(abl.col(env, n, "naive", "resets_total"))[0]
    ax.annotate("", xy=(g * gw + 4, nm), xytext=(g * gw + 4, bm),
                arrowprops=dict(arrowstyle="->", color="#B00000", lw=0.8))

ax.set_xticks([g * gw + (len(ARMS) - 1) / 2 for g in range(len(CONDS))])
ax.set_xticklabels(CLAB)
ax.set_ylabel("resets/ep")
ax.set_ylim(0, 60)
ax.legend(frameon=False, ncol=3, fontsize=6, loc="lower center",
          bbox_to_anchor=(0.5, 1.0), handlelength=1.2, borderaxespad=0.0,
          columnspacing=1.0)
fs.save(fig, "ablation.pdf")

for env, n in CONDS:
    c = cmp.col(env, n, "cfc", "resets_total")
    b = cmp.col(env, n, "base", "resets_total")
    print(env, n, "cfc", c.mean().round(1), "base", b.mean().round(1))
    for arm in ARMS[1:]:
        a = abl.col(env, n, arm, "resets_total")
        print("   ", arm, a.mean().round(1),
              f"d_vs_cfc={np.mean(a - c):+.1f} t={fs.paired_t(a, c):.1f}",
              f"d_vs_base={np.mean(a - b):+.1f} t={fs.paired_t(a, b):.1f}")
