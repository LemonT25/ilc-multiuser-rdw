"""Training curves figure for RESULT.md (phase4_marl/curves.png).

Left: mean event reward per iteration (sampling policy). Right: validation
resets/ep (deterministic policy, e2n3 + e3n4 val seeds) vs user-frames, with
the Phase-1 fixed-resetter best and Phase-2 cfc as horizontal references,
and the MARR 1.5e7-step budget marked.

Run: nice -n 10 python -m phase4_marl.plot_curves \
       --runs final_s0 final_s1 final_s2
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# references (resets/ep): Phase-1 apf+best fixed resetter, Phase-2 cfc
REF = {"e2n3": {"base": 38.7, "cfc": 30.3},
       "e3n4": {"base": 29.9, "cfc": 23.1}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="curves.png")
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for run in args.runs:
        c = np.load(os.path.join(HERE, "runs", run, "curve.npz"))
        uf = c["user_frames"] / 1e6
        axes[0].plot(uf, c["mean_rew"], lw=0.9, label=run)
        vuf = np.interp(c["val_iter"], c["iter"], uf)
        axes[1].plot(vuf, c["val_e2n3"], lw=1.2, label=run)
        axes[2].plot(vuf, c["val_e3n4"], lw=1.2, label=run)
    axes[0].set_ylabel("mean event reward")
    for ax, key, title in [(axes[1], "e2n3", "val e2 n3"),
                           (axes[2], "e3n4", "val e3 n4")]:
        ax.axhline(REF[key]["base"], color="gray", ls="--", lw=1,
                   label="fixed best (base)")
        ax.axhline(REF[key]["cfc"], color="green", ls=":", lw=1.2,
                   label="cfc")
        ax.set_ylabel("resets/ep")
        ax.set_title(title)
    for ax in axes:
        ax.axvline(15.0, color="red", ls="-", lw=0.6, alpha=0.5)
        ax.set_xlabel("user-frames (M)  [red: 1.5e7 MARR budget]")
        ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(HERE, args.out)
    fig.savefig(out, dpi=140)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
