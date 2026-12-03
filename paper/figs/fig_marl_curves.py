"""Supplemental figure: MARL resetter training curves (3 final seeds).

(a) validation score (resets/ep on 50 held-out episodes, deterministic
policy, normalized by the Phase-1 fixed-resetter best; <1 = better than
base) vs. cumulative user-frames, log x; MARR's reported 1.5e7-step
budget and the ILC reference level are marked. (b) mean event reward
per iteration (sampling policy).

Data: phase4_marl/runs/final_s{0,1,2}/curve.npz; the ILC reference is
computed from eval2/compare.npz (cfc/base reset ratio averaged over the
two validation conditions e2n3, e3n4).
Run: nice -n 10 python paper/figs/fig_marl_curves.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import figstyle as fs
from figstyle import plt

fs.setup()
cmp = fs.compare()

# cfc reference on the validation mixture (same normalization as val_score)
ratios = []
for env, n in [("e2", 3), ("e3", 4)]:
    ratios.append(cmp.col(env, n, "cfc", "resets_total").mean()
                  / cmp.col(env, n, "base", "resets_total").mean())
cfc_ref = float(np.mean(ratios))
print(f"cfc reference (val mixture) = {cfc_ref:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(fs.COLW, 1.75))
COLS = ["#0072B2", "#E69F00", "#009E73"]
MARR_UF = 1.5e7

ax = axes[0]
for s, col in enumerate(COLS):
    d = np.load(os.path.join(fs.REPO, "phase4_marl", "runs",
                             f"final_s{s}", "curve.npz"))
    uf = d["user_frames"][d["val_iter"] - 1]
    ax.plot(uf, d["val_score"], color=col, lw=0.9)
    print(f"seed {s}: best val {d['val_score'].min():.3f} "
          f"final {d['val_score'][-1]:.3f}")
ax.axhline(1.0, color="#333333", lw=0.7, ls="--")
ax.axhline(cfc_ref, color="#CC3311", lw=0.7, ls=":")
ax.axvline(MARR_UF, color="#888888", lw=0.7)
ax.text(MARR_UF * 1.25, 0.80, "MARR budget", fontsize=6, color="#666666",
        rotation=90, va="bottom")
ax.text(1.05e7, 0.992, "base", fontsize=6, color="#333333", va="top")
ax.text(2.0e8, cfc_ref + 0.012, "ILC", fontsize=6, color="#CC3311",
        va="bottom")
ax.set_xscale("log")
ax.set_xlabel("user-frames")
ax.set_ylabel("val resets / base")
ax.set_ylim(0.72, 1.22)
ax.set_title("(a) validation score", fontsize=7)

ax = axes[1]
for s, col in enumerate(COLS):
    d = np.load(os.path.join(fs.REPO, "phase4_marl", "runs",
                             f"final_s{s}", "curve.npz"))
    ax.plot(d["iter"], d["mean_rew"], color=col, lw=0.7, alpha=0.85)
ax.set_xlabel("iteration")
ax.set_ylabel("mean event reward")
ax.set_title("(b) training reward", fontsize=7)

fig.tight_layout(pad=0.3)
fs.save(fig, "marl_curves.pdf")
