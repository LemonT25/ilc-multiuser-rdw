"""Motivation figure: which resetter wins flips with environment, steering,
and density (R2C vs R2G paired deltas across the Phase-1 baseline grid).

For every condition and steering algorithm the marker shows the paired
per-episode difference resets(R2C) - resets(R2G): positive = R2G better,
negative = R2C better. Error bars: across-seed std of the paired delta.
A fixed reset rule is on the wrong side of zero somewhere for every
steering algorithm -- the motivation for deciding resets by counterfactual
query instead of by rule.

Data: eval/baselines.npz.
Run: nice -n 10 python paper/figs/fig_flip.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import figstyle as fs
from figstyle import plt

fs.setup()
base = fs.baselines()

STEER = [("apf", "APF", "o"), ("s2c", "S2C", "s"), ("ns", "NS", "^")]
SCOL = {"apf": "#0072B2", "s2c": "#D55E00", "ns": "#009E73"}

fig, ax = plt.subplots(figsize=(fs.COLW, 1.9))
xs = np.arange(len(fs.ENV_N))

for k, (st, lab, mk) in enumerate(STEER):
    dm, ds = [], []
    for env, n in fs.ENV_N:
        d = (base.col(env, n, "r2c", st, "resets_total")
             - base.col(env, n, "r2g", st, "resets_total"))
        g = d.reshape(-1, fs.N_EPS).mean(axis=1)
        dm.append(g.mean())
        ds.append(g.std(ddof=1))
    off = (k - 1) * 0.22
    ax.errorbar(xs + off, dm, yerr=ds, fmt=mk, ms=3.2, lw=0.8,
                color=SCOL[st], label=lab, capsize=1.5,
                markeredgewidth=0.6, elinewidth=0.7, ls="none")

ax.axhline(0.0, color="#333333", lw=0.7)
ax.text(0.02, 0.96, "R2G better $\\uparrow$", transform=ax.transAxes,
        fontsize=6.5, va="top", color="#555555")
ax.text(0.02, 0.05, "R2C better $\\downarrow$", transform=ax.transAxes,
        fontsize=6.5, va="bottom", color="#555555")
ax.set_xticks(xs)
ax.set_xticklabels([fs.COND_LABEL[c].split("\n")[0] + "$\\,\\cdot\\,$"
                    + fs.COND_LABEL[c].split("\n")[1]
                    for c in fs.ENV_N], rotation=45, ha="right", fontsize=6)
ax.set_ylabel("resets/ep: R2C $-$ R2G")
# legend above the axes (upper right inside collides with the E3-8 points)
ax.legend(frameon=False, ncol=3, loc="lower right", handletextpad=0.2,
          columnspacing=0.8, borderaxespad=0.0, bbox_to_anchor=(1.0, 0.99))
fs.save(fig, "flip.pdf")

# caption verification numbers
for st, _, _ in STEER:
    row = []
    for env, n in fs.ENV_N:
        d = (base.col(env, n, "r2c", st, "resets_total")
             - base.col(env, n, "r2g", st, "resets_total"))
        row.append(f"{env}n{n}:{d.mean():+.1f}(t={fs.paired_t(d, 0 * d):.1f})")
    print(st, " ".join(row))
