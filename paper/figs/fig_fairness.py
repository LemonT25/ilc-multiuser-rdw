"""Discussion figure: efficiency-fairness trade-off of coordination.

Scatter of paired per-condition deltas (ILC - reactive
baseline): x = relative reset reduction, y = change in the per-user reset
Gini coefficient. Coordination reduces total interruptions everywhere but
concentrates them on badly-placed users (Gini up significantly in 7/10
conditions); the two conditions where fairness does not degrade are the
low-coupling obstacle rooms where coordination has little to do. Open
grey markers: the MARR-style MARL resetter arm (phase4_marl, mean over 3
policy seeds) -- it clusters near the origin's right side, as fair as
the reactive baseline but with more resets.

Data: eval2/compare.npz + phase4_marl/marl_v2.npz.
Run: nice -n 10 python paper/figs/fig_fairness.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import figstyle as fs
from figstyle import plt
import matplotlib.patheffects as pe

HALO = [pe.withStroke(linewidth=1.3, foreground="white")]

fs.setup()
cmp = fs.compare()

fig, ax = plt.subplots(figsize=(fs.COLW, 2.0))
ax.axhline(0, color="#333333", lw=0.7)
ax.axvline(0, color="#333333", lw=0.7)
ax.fill_betweenx([0, 0.05], -32, 0, color="#f4e4e4", zorder=0)
ax.text(-31, 0.046, "fewer resets, less fair", fontsize=6.5,
        color="#8a4a4a", va="top")

ENV_FAM = {"e1": ("#0072B2", "o"), "e2": ("#E69F00", "s"),
           "e3": ("#009E73", "^"), "e4": ("#CC79A7", "D"),
           "e5": ("#555555", "v"), "e5b": ("#555555", "P")}

for env, n in fs.ENV_N:
    b = cmp.col(env, n, "base", "resets_total")
    c = cmp.col(env, n, "cfc", "resets_total")
    gb = cmp.col(env, n, "base", "gini_resets")
    gc = cmp.col(env, n, "cfc", "gini_resets")
    dx = 100.0 * (c - b).mean() / b.mean()
    dy = (gc - gb).mean()
    tg = fs.paired_t(gc, gb)
    col, mk = ENV_FAM[env]
    ax.scatter(dx, dy, s=14 + 4 * n, color=col, marker=mk, zorder=3,
               edgecolor="white", linewidth=0.4)
    lab = f"{env.upper().replace('E5B', 'E5b')}$\\cdot${n}"
    off, ha = (4, 3), "left"
    if env in ("e5", "e5b"):
        off = (4, -7)
    if (env, n) == ("e3", 2):
        off = (-14, 5)
    if (env, n) == ("e2", 2):
        off = (4, -8)
    if (env, n) == ("e3", 8):   # label left of marker, clear of E3-6
        off, ha = (-4, 1), "right"
    if (env, n) == ("e3", 6):   # nudge up so the halo clears the marker
        off = (5, 5)
    ax.annotate(lab + ("*" if abs(tg) >= 2.6 else ""), (dx, dy),
                textcoords="offset points", xytext=off, fontsize=6,
                ha=ha, zorder=6, path_effects=HALO)
    print(f"{env} n{n}: d_resets {dx:+.1f}% d_gini {dy:+.4f} t={tg:+.1f}")

marl = np.load(os.path.join(fs.REPO, "phase4_marl", "marl_v2.npz"),
               allow_pickle=True)
MF = list(marl["fields"])
for env, n in fs.ENV_N:
    b = cmp.col(env, n, "base", "resets_total")
    gb = cmp.col(env, n, "base", "gini_resets")
    mr = np.mean([marl[f"{env}_n{n}_marl{s}"][:, :, MF.index(
        "resets_total")].mean() for s in range(3)])
    mg = np.mean([marl[f"{env}_n{n}_marl{s}"][:, :, MF.index(
        "gini_resets")].mean() for s in range(3)])
    dx = 100.0 * (mr - b.mean()) / b.mean()
    dy = mg - gb.mean()
    col, mk = ENV_FAM[env]
    ax.scatter(dx, dy, s=14 + 4 * n, facecolor="none", edgecolor="#888888",
               marker=mk, zorder=2, linewidth=0.8)
    print(f"marl {env} n{n}: d_resets {dx:+.1f}% d_gini {dy:+.4f}")
ax.text(8.6, -0.0115, "MARL resetter\n(open markers)", fontsize=6,
        color="#666666", ha="center", va="bottom", zorder=6,
        path_effects=HALO)

ax.set_xlabel("reset change vs baseline [%]")
ax.set_ylabel("$\\Delta$ Gini(per-user resets)")
ax.set_xlim(-32, 13)
ax.set_ylim(-0.012, 0.05)
fs.save(fig, "fairness.pdf")
