"""Core figure: what coordination adds over independent predictive resets.

(a) E3 (20x20 m) density sweep n=2..8: paired per-episode reset reduction
    vs the reactive baseline, split into the independent-prediction share
    (base - indep) and the coordination increment (indep - cfc).
(b) Coordination share of the total reduction across all ten conditions
    (honest boundary: low-coupling conditions are dominated by independent
    prediction; the share climbs to ~50% at high density).
(c) Reset composition (wall / user-pair / commanded) for the three arms at
    E3 n=8: coordination clears the user-pair channel and replaces it with
    fewer commanded resets.

Data: eval2/compare.npz.
Run: nice -n 10 python paper/figs/fig_coord_density.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import figstyle as fs
from figstyle import plt

fs.setup()
cmp = fs.compare()

E3_NS = [2, 4, 6, 8]


def mean_tot(env, n, arm):
    return fs.seed_mean_std(cmp.col(env, n, arm, "resets_total"))[0]


def deltas(env, n):
    b = cmp.col(env, n, "base", "resets_total")
    i = cmp.col(env, n, "indep", "resets_total")
    c = cmp.col(env, n, "cfc", "resets_total")
    d_ind = (b - i).mean()          # independent-prediction share
    d_crd = (i - c).mean()          # coordination increment
    t_crd = fs.paired_t(i, c)
    return d_ind, d_crd, t_crd


fig, axes = plt.subplots(1, 3, figsize=(fs.TEXTW, 1.95),
                         gridspec_kw={"width_ratios": [1.0, 1.35, 0.85],
                                      "wspace": 0.42})

# ---------------------------------------------------------------- (a) sweep
ax = axes[0]
xs = np.arange(len(E3_NS))
di = [deltas("e3", n)[0] for n in E3_NS]
dc = [deltas("e3", n)[1] for n in E3_NS]
ax.bar(xs, di, 0.62, color=fs.C["indep"], label="independent prediction")
ax.bar(xs, dc, 0.62, bottom=di, color=fs.C["cfc"], hatch="///",
       edgecolor="white", linewidth=0.4, label="+ coordination")
for x, (a, b) in zip(xs, zip(di, dc)):
    ax.text(x, a + b + 0.5, f"{100 * b / (a + b):.0f}\\%" if False
            else f"{100 * b / (a + b):.0f}%", ha="center", va="bottom",
            fontsize=6.5, color=fs.C["cfc"])
ax.set_xticks(xs)
ax.set_xticklabels([str(n) for n in E3_NS])
ax.set_xlabel("users in E3 (20$\\times$20 m)")
ax.set_ylabel("resets/ep saved vs baseline")
ax.set_ylim(0, 30)
ax.legend(frameon=False, loc="upper left", handlelength=1.2,
          borderaxespad=0.0)
ax.set_title("(a) reduction decomposition", fontsize=8)

# ------------------------------------------------------- (b) share, all conds
ax = axes[1]
conds = fs.ENV_N
share, tstat = [], []
for env, n in conds:
    a, b, t = deltas(env, n)
    share.append(100.0 * b / (a + b))
    tstat.append(t)
order = np.argsort(share)
xs = np.arange(len(conds))
for k, o in enumerate(order):
    env, n = conds[o]
    sig = tstat[o] >= 2.6           # p<0.01 paired
    ax.bar(k, share[o], 0.62, color=fs.C["cfc"] if sig else "#bbbbbb",
           hatch="///" if sig else None, edgecolor="white", linewidth=0.4)
ax.axhline(50, color="#999999", lw=0.6, ls=":")
ax.set_xticks(xs)
ax.set_xticklabels(
    [fs.COND_LABEL[conds[o]].replace("\n", " $\\cdot$ ") for o in order],
    rotation=45, ha="right", fontsize=6)
ax.set_ylabel("coordination share [%]")
ax.set_ylim(0, 60)
ax.set_title("(b) coordination share per condition", fontsize=8)

# --------------------------------------------------------- (c) composition
ax = axes[2]
arms = ["base", "indep", "cfc"]
kinds = [("resets_wall", "#888888", None, "wall"),
         ("resets_user", "#D55E00", "xxx", "user pair"),
         ("resets_proact", "#009E73", "...", "commanded")]
xs = np.arange(len(arms))
bottom = np.zeros(len(arms))
for key, col, hat, lab in kinds:
    vals = np.array([fs.seed_mean_std(cmp.col("e3", 8, a, key))[0]
                     for a in arms])
    ax.bar(xs, vals, 0.6, bottom=bottom, color=col, hatch=hat,
           edgecolor="white", linewidth=0.4, label=lab)
    bottom += vals
for x, tot in zip(xs, bottom):
    ax.text(x, tot + 1.2, f"{tot:.0f}", ha="center", va="bottom",
            fontsize=6.5)
ax.set_xticks(xs)
ax.set_xticklabels(["base", "indep.", "ILC"])
ax.set_ylabel("resets/ep (E3, $n=8$)")
ax.set_ylim(0, 95)
ax.legend(frameon=False, loc="upper right", fontsize=6,
          handlelength=1.1, borderaxespad=0.0)
ax.set_title("(c) reset composition", fontsize=8)

fs.save(fig, "coord_density.pdf")

# ---- caption numbers (printed for verification) ----
for n in E3_NS:
    a, b, t = deltas("e3", n)
    print(f"e3 n{n}: indep {a:.1f} + coord {b:.1f} "
          f"(share {100 * b / (a + b):.0f}%, t={t:.1f})")
for env, n in conds:
    a, b, t = deltas(env, n)
    print(f"{env} n{n}: share {100 * b / (a + b):.1f}% t={t:.1f}")
for a in arms:
    w = fs.seed_mean_std(cmp.col("e3", 8, a, "resets_wall"))[0]
    u = fs.seed_mean_std(cmp.col("e3", 8, a, "resets_user"))[0]
    p = fs.seed_mean_std(cmp.col("e3", 8, a, "resets_proact"))[0]
    print(f"comp {a}: wall {w:.1f} user {u:.1f} proact {p:.1f}")
