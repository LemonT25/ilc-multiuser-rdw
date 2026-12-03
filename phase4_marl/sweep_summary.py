"""Summarize sweep runs: final/best val score + val resets per condition.

Run: python -m phase4_marl.sweep_summary
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    rows = []
    runs_dir = os.path.join(HERE, "runs")
    for run in sorted(os.listdir(runs_dir)):
        cpath = os.path.join(runs_dir, run, "curve.npz")
        jpath = os.path.join(runs_dir, run, "config.json")
        if not os.path.exists(cpath):
            continue
        c = np.load(cpath)
        with open(jpath) as fh:
            cfg = json.load(fh)["cfg"]
        vs = c["val_score"]
        if len(vs) == 0:
            continue
        tail = vs[-2:] if len(vs) >= 2 else vs
        rows.append((run, float(vs.min()), float(np.mean(tail)),
                     float(c["val_e2n3"][-1]), float(c["val_e3n4"][-1]),
                     float(c["entropy"][-1]),
                     {k: cfg[k] for k in ("lr", "ent_coef", "w_d", "w_v")}))
    rows.sort(key=lambda r: r[2])
    print(f"{'run':14s} {'bestval':>7s} {'tailval':>7s} {'e2n3':>6s} "
          f"{'e3n4':>6s} {'ent':>5s}  cfg")
    for r in rows:
        print(f"{r[0]:14s} {r[1]:7.3f} {r[2]:7.3f} {r[3]:6.1f} {r[4]:6.1f} "
              f"{r[5]:5.2f}  {r[6]}")


if __name__ == "__main__":
    main()
