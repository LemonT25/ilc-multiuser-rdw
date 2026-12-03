"""FeAR-RDW metric validation scenarios (Phase 1, 11/11 direction checks).

(a) Head-on corridor approach: mutual FeAR is symmetric and rises
    monotonically as separation shrinks.
(b) One static, one moving user: under the freeze counterfactual the
    static user's FeAR on the mover is exactly zero (staying put cannot
    be responsible); the remove counterfactual ranks the same way.
(c) Corner convergence vs the same convergence point placed at a wall
    corner: static constraints absorb responsibility (FeAR = 0 when the
    wall already forbids every conflicting action) -- the reason the
    coordinator cannot rank interventions on FeAR alone.

Data: eval/fear_scenarios.npz.
Run: nice -n 10 python paper/figs/fig_fear.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import figstyle as fs
from figstyle import plt

fs.setup()
f = fs.fear_scenarios()

fig, axes = plt.subplots(1, 3, figsize=(fs.COLW * 1.0, 1.55),
                         gridspec_kw={"width_ratios": [1.5, 1.0, 1.0],
                                      "wspace": 0.55})

# (a) corridor approach
ax = axes[0]
sep = f["s1_sep"]
ax.plot(sep, f["s1_fear01"], "o-", ms=3, color="#0072B2",
        label="FeAR$(1\\to 2)$")
ax.plot(sep, f["s1_fear10"], "s--", ms=3, color="#D55E00",
        label="FeAR$(2\\to 1)$", markerfacecolor="none")
ax.invert_xaxis()
ax.set_xlabel("separation [m]")
ax.set_ylabel("FeAR")
ax.set_ylim(0, 1.0)
ax.legend(frameon=False, fontsize=5.5, loc="lower right",
          handlelength=1.4, borderaxespad=0.0)
ax.set_title("(a) corridor, head-on", fontsize=7.5)

# (b) static vs moving
ax = axes[1]
fr = f["s3_fear"]          # [j][i] freeze counterfactual
rm = f["s3_fear_remove"]
labels = ["mover$\\to$static", "static$\\to$mover"]
frv = [fr[1][0], fr[0][1]]
rmv = [rm[1][0], rm[0][1]]
xs = np.arange(2)
ax.bar(xs - 0.17, frv, 0.34, color="#0072B2", label="freeze")
ax.bar(xs + 0.17, rmv, 0.34, color="#999999", hatch="///",
       edgecolor="white", linewidth=0.4, label="remove")
ax.text(1 - 0.17, 0.004, "0", ha="center", va="bottom", fontsize=6)
ax.set_xticks(xs)
ax.set_xticklabels(["mover\n$\\to$static", "static\n$\\to$mover"],
                   fontsize=6)
ax.set_ylabel("FeAR")
ax.set_ylim(0, 0.16)
ax.legend(frameon=False, fontsize=5.5, loc="upper right",
          handlelength=1.2, borderaxespad=0.0)
ax.set_title("(b) static is exempt", fontsize=7.5)

# (c) wall absorption
ax = axes[2]
open_fear = f["s2_fear"][0][1]
wall_fear = f["s2w_fear"][0][1]
ax.bar([0, 1], [open_fear, wall_fear], 0.5,
       color=["#0072B2", "#555555"])
ax.text(1, 0.0015, "0", ha="center", va="bottom", fontsize=6)
ax.set_xticks([0, 1])
ax.set_xticklabels(["open\ncorner", "wall\ncorner"], fontsize=6)
ax.set_ylabel("mutual FeAR")
ax.set_ylim(0, 0.045)
ax.set_title("(c) wall absorption", fontsize=7.5)

fs.save(fig, "fear_scenarios.pdf")
print("s1", np.round(f["s1_fear01"], 3))
print("s3 freeze", frv, "remove", rmv)
print("s2 open", open_fear, "wall", wall_fear,
      "V joint", f["s2_V"], "V solo", f["s2_Vsolo"])
