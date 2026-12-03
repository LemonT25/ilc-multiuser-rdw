"""Qualitative paired-episode figure: user-pair resets vs coordinated,
staggered commanded resets.

Both panels replay the SAME episode (E2, 10x10 m, 3 users, seed "0-24",
identical virtual paths) deterministically through SteppableSim:
  (a) reactive baseline (APF + R2C): the users collide into each other,
      each pair event interrupting both walkers at once;
  (b) ILC: the user-pair channel is empty; a smaller number of
      single-user commanded resets, issued before the predicted conflicts,
      replaces it.
A time window around the densest pair-collision cluster of the baseline
episode is shown (same window in both panels); trails fade with time.
The replayed counters are asserted bit-identical to the frozen rows in
eval2/compare.npz before drawing.

Run: nice -n 10 python paper/figs/fig_traj.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import figstyle as fs
from figstyle import plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, fs.REPO)
from murdw_sim import make_env, make_controller, TreasureHuntWalker
from cf_coord import SteppableSim, CFCoordinator

ENV, N, SEED = "e2", 3, "0-24"
STEER, RESETTER = "apf", "r2c"          # BEST[("e2", 3)] in run_compare.py
HALF = 5.0


def replay(arm):
    env = make_env(ENV)
    walkers = [TreasureHuntWalker(n_waypoints=30) for _ in range(N)]
    sim = SteppableSim(env, walkers,
                       [make_controller(STEER) for _ in range(N)],
                       resetter=RESETTER, record=True)
    if arm == "base":
        out = sim.run_episode(seed=SEED)
    else:
        with open(os.path.join(fs.EVAL2, "tuned_params.json")) as fh:
            params = json.load(fh)
        coord = CFCoordinator(sim, mode="full", **params)
        out = coord.run_episode(seed=SEED)
    return out


def check(out, arm):
    cmp = fs.compare()
    s, ep = (int(x) for x in SEED.split("-"))
    row = cmp.d[f"{ENV}_n{N}_{arm}"][s, ep]
    F = cmp.fields
    got = dict(resets_wall=float(np.sum(out["resets_wall"])),
               resets_user=float(np.sum(out["resets_user"])),
               resets_proact=float(np.sum(out["resets_proact"])),
               user_events=float(out["user_events"]),
               steps=float(out["steps"]))
    for k, v in got.items():
        ref = row[F.index(k)]
        assert v == ref, (arm, k, v, ref)
    print(f"replay check ok [{arm}]:", got)


def draw(ax, out, f0, f1, title):
    ax.add_patch(Rectangle((-HALF, -HALF), 2 * HALF, 2 * HALF, fill=False,
                           ec="#333333", lw=1.0, zorder=1))
    traj = np.asarray(out["traj"])            # (steps, n, 2)
    for u in range(N):
        pts = traj[f0:f1, u].reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        alph = np.linspace(0.15, 1.0, len(segs))
        col = np.array(plt.matplotlib.colors.to_rgba(fs.C[f"u{u}"]))
        cols = np.tile(col, (len(segs), 1))
        cols[:, 3] = alph
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=1.0,
                                         zorder=3, capstyle="round"))
    for (frame, u, kind) in out["events"]:
        if not (f0 <= frame < f1):
            continue
        x, y = np.asarray(out["traj"])[min(frame, len(out["traj"]) - 1), u]
        if kind == "wall":
            ax.plot(x, y, "x", color="#000000", ms=4, mew=1.0, zorder=4)
        elif kind == "user":
            ax.plot(x, y, "*", color="#B00000", ms=7, mec="white",
                    mew=0.3, zorder=5)
        else:
            ax.plot(x, y, "o", color="#009E73", ms=4.5, mec="white",
                    mew=0.5, zorder=5)
    ax.set_xlim(-HALF - 0.3, HALF + 0.3)
    ax.set_ylim(-HALF - 0.3, HALF + 0.3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=7.5)


base = replay("base")
check(base, "base")
cfc = replay("cfc")
check(cfc, "cfc")

# densest 30 s window of base pair events
uev = sorted(set(fr for (fr, u, k) in base["events"] if k == "user"))
W = 1500                                      # 30 s at 50 Hz
best_f0, best_cnt = 0, -1
for fr in uev:
    cnt = sum(1 for g in uev if fr <= g < fr + W)
    if cnt > best_cnt:
        best_f0, best_cnt = fr, cnt
f0 = max(0, best_f0 - 250)
f1 = min(len(base["traj"]), f0 + W)

nb = dict(w=0, u=0, p=0)
nc = dict(w=0, u=0, p=0)
for (fr, u, k) in base["events"]:
    if f0 <= fr < f1:
        nb[k[0]] += 1
for (fr, u, k) in cfc["events"]:
    if f0 <= fr < f1:
        nc[k[0]] += 1
print(f"window frames {f0}-{f1} ({(f1-f0)/50:.0f} s): "
      f"base wall/user/proact {nb} cfc {nc}")
print("episode totals: base",
      sum(base["resets_wall"]), sum(base["resets_user"]), "cfc",
      sum(cfc["resets_wall"]), sum(cfc["resets_user"]),
      sum(cfc["resets_proact"]))

fig, axes = plt.subplots(1, 2, figsize=(fs.COLW, 2.15),
                         gridspec_kw={"wspace": 0.06})
fig.subplots_adjust(bottom=0.20)
draw(axes[0], base, f0, f1, "(a) reactive baseline")
draw(axes[1], cfc, f0, f1, "(b) ILC")

handles = [Line2D([], [], color=fs.C[f"u{u}"], lw=1.2,
                  label=f"user {u + 1}") for u in range(N)]
handles += [
    Line2D([], [], ls="none", marker="*", color="#B00000", ms=7,
           label="pair reset (both)"),
    Line2D([], [], ls="none", marker="x", color="#000000", ms=4,
           label="wall reset"),
    Line2D([], [], ls="none", marker="o", color="#009E73", ms=4.5,
           label="commanded reset"),
]
fig.legend(handles=handles, frameon=False, ncol=2, fontsize=6,
           loc="lower center", bbox_to_anchor=(0.5, 0.0),
           handletextpad=0.3, columnspacing=1.2)
fs.save(fig, "traj.pdf")
