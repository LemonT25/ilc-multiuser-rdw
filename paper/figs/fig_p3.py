"""Phase-3 figure: what survives when a learned predictor replaces the
oracle rollout model (Sec. 5.7).

Two panels, one column wide:
  (a) Retention ladder -- share of the oracle coordinator's gain
      (base - cfc) retained per condition by the pure structural prior
      (Phi), the structural-prior + residual predictor (Phi+res, deployed
      arm; GRU black box as open markers alongside), and the ghost-oracle
      arm (zero-error predictor through the same one-shot seam).
  (b) Prediction-quality budget -- benefit (base - arm) under random-walk
      prediction noise of horizon RMS sigma, normalized per condition to
      the sigma=0 (ghost-oracle) benefit; the deployed Phi+res arm is
      placed at its measured FDE@3s.

Data: phase3/main.npz, phase3/noise.npz, eval2/compare.npz,
phase3/results/pred_eval_mu.npz. All numbers computed here; the printed
check values are the source for caption/text numbers.
Run: nice -n 10 python paper/figs/fig_p3.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import figstyle as fs
from figstyle import plt

fs.setup()
cmp = fs.compare()
P3 = os.path.join(fs.REPO, "phase3")
main3 = fs.Rows(os.path.join(P3, "main.npz"))
noise3 = fs.Rows(os.path.join(P3, "noise.npz"))
pred_eval = np.load(os.path.join(P3, "results", "pred_eval_mu.npz"),
                    allow_pickle=True)

CONDS = [("e2", 2), ("e2", 3), ("e3", 4), ("e3", 8), ("e5b", 2)]
CLAB = {("e2", 2): "E2$\\cdot$2", ("e2", 3): "E2$\\cdot$3",
        ("e3", 4): "E3$\\cdot$4", ("e3", 8): "E3$\\cdot$8",
        ("e5b", 2): "E5b$\\cdot$2"}
# condition identities: Okabe-Ito colours + distinct markers
CC = {("e2", 2): "#0072B2", ("e2", 3): "#56B4E9", ("e3", 4): "#E69F00",
      ("e3", 8): "#D55E00", ("e5b", 2): "#009E73"}
CM = {("e2", 2): "o", ("e2", 3): "s", ("e3", 4): "^", ("e3", 8): "D",
      ("e5b", 2): "v"}

KEY = "resets_total"
SIGMAS = [0.1, 0.25, 0.5, 1.0]


def mean(src, env, n, arm):
    return src.col(env, n, arm, KEY).mean()


fig, (ax, bx) = plt.subplots(1, 2, figsize=(fs.COLW, 1.85))

# ---- (a) retention ladder: % of oracle gain (base - cfc) ----
STAGES = ["phi", "res", "go"]
SLAB = ["$\\Phi$ only", "$\\Phi$+res", "ghost-\noracle"]
print("== (a) retention of oracle gain, % of (base - cfc) ==")
for env, n in CONDS:
    b = mean(cmp, env, n, "base")
    c = mean(cmp, env, n, "cfc")
    ret = [100.0 * (b - mean(main3, env, n, a)) / (b - c) for a in STAGES]
    rg = 100.0 * (b - mean(main3, env, n, "gru")) / (b - c)
    ax.plot(range(3), ret, marker=CM[(env, n)], ms=3.2, color=CC[(env, n)],
            label=CLAB[(env, n)], zorder=3)
    ax.plot([1.12], [rg], marker=CM[(env, n)], ms=3.2, mfc="none",
            mec=CC[(env, n)], ls="none", zorder=3)
    print(f"  {env} n{n}: phi/res/go = "
          f"{ret[0]:.0f}/{ret[1]:.0f}/{ret[2]:.0f}%  gru={rg:.0f}%")
ax.axhline(100, color="#555555", lw=0.7, ls=":")
ax.axhline(50, color="#999999", lw=0.6, ls="--")
ax.text(2.12, 101, "oracle", fontsize=6, color="#555555", va="bottom",
        ha="right")
ax.set_xticks(range(3))
ax.set_xticklabels(SLAB)
ax.set_ylabel("% of oracle gain retained")
ax.set_ylim(40, 108)
ax.set_xlim(-0.25, 2.25)
ax.set_title("(a) retention ladder", fontsize=7)

# ---- (b) noise budget: % of sigma=0 benefit ----
print("== (b) noise budget, % of sigma=0 (go) benefit ==")
fde = {}
for e in ("e2", "e3", "e5b"):
    fde[e] = float(pred_eval[f"{e}_all"][7])   # res FDE@3s
print("  res FDE@3s per env:", {k: round(v, 2) for k, v in fde.items()})
for env, n in CONDS:
    b = mean(cmp, env, n, "base")
    g0 = b - mean(main3, env, n, "go")
    xs = [0.0] + SIGMAS
    ys = [100.0] + [100.0 * (b - mean(noise3, env, n, f"n{s}")) / g0
                    for s in SIGMAS]
    bx.plot(xs, ys, marker=CM[(env, n)], ms=2.8, color=CC[(env, n)],
            zorder=3)
    rr = 100.0 * (b - mean(main3, env, n, "res")) / g0
    bx.plot([fde[env]], [rr], marker=CM[(env, n)], ms=3.4, mfc="none",
            mec=CC[(env, n)], ls="none", zorder=4)
    print(f"  {env} n{n}: " + " ".join(
        f"s{s}={y:.0f}%" for s, y in zip(xs, ys)) + f"  res@FDE={rr:.0f}%")
bx.axhline(50, color="#999999", lw=0.6, ls="--")
bx.axvline(np.mean(list(fde.values())), color="#bbbbbb", lw=5, alpha=0.5,
           zorder=1)
bx.text(np.mean(list(fde.values())), 103, "learned\nFDE@3s", fontsize=6,
        color="#777777", ha="center", va="bottom")
bx.set_xlabel("prediction noise $\\sigma$ [m, 3 s RMS]")
bx.set_ylabel("% of $\\sigma{=}0$ benefit")
bx.set_xlim(-0.06, 1.45)
bx.set_ylim(40, 118)
bx.set_title("(b) noise budget", fontsize=7)

handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, ncol=5, fontsize=6,
           loc="lower center", bbox_to_anchor=(0.5, -0.10),
           handlelength=1.1, columnspacing=0.8, handletextpad=0.4)
fig.tight_layout(w_pad=1.2)
fs.save(fig, "p3_retention.pdf")
