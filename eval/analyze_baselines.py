"""Post-hoc analysis of eval/baselines.npz:
- per-USER reset monotonicity in N (total monotonicity is trivially true),
- R2C vs R2G paired comparison per condition,
- resets per 100 virtual meters (scale-free MARR comparison),
- storm check: p99/median ratio of wall resets (reset-storm detector).
Run: nice -n 10 python eval/analyze_baselines.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from eval.run_baselines import FIELDS, ENV_N, RESETTERS, STEERERS, key  # noqa

d = np.load(os.path.join(HERE, "baselines.npz"))
fi = {f: i for i, f in enumerate(FIELDS)}


def arr(k, f):
    return d[k][:, :, fi[f]]


def paired_t(a, b):
    x = a.ravel() - b.ravel()
    return x.mean() / max(x.std(ddof=1) / np.sqrt(len(x)), 1e-12)


print("=== per-user resets monotone in N ===")
for r in RESETTERS:
    for s in STEERERS:
        for env_name, ns in [("e2", [2, 3]), ("e3", [2, 4, 6, 8])]:
            m = [arr(key(env_name, n, r, s), "resets_total").mean() / n
                 for n in ns]
            mono = all(m[i] < m[i + 1] for i in range(len(m) - 1))
            print(f"[{'ok' if mono else 'FAIL'}] {env_name} {s}+{r} "
                  f"per-user resets: "
                  + " , ".join(f"{v:.1f}" for v in m))

print("\n=== R2C vs R2G (paired t over 250 episodes; + = r2c worse) ===")
for e, n in ENV_N:
    for s in STEERERS:
        a = arr(key(e, n, "r2c", s), "resets_total")
        b = arr(key(e, n, "r2g", s), "resets_total")
        t = paired_t(a, b)
        print(f"  {e} n{n} {s}: r2c {a.mean():.1f} vs r2g {b.mean():.1f} "
              f"(t={t:+.1f})")

print("\n=== resets per 100 virtual meters ===")
for e, n in ENV_N:
    row = []
    for r in RESETTERS:
        for s in STEERERS:
            k = key(e, n, r, s)
            rate = (arr(k, "resets_total") / arr(k, "virt_dist")).mean() * 100
            row.append(f"{s}+{r} {rate:.1f}")
    print(f"  {e} n{n}: " + " | ".join(row))

print("\n=== storm check: wall-reset p99/median ===")
worst = []
for e, n in ENV_N:
    for r in RESETTERS:
        for s in STEERERS:
            a = arr(key(e, n, r, s), "resets_wall")
            med = max(np.median(a), 1.0)
            ratio = np.percentile(a, 99) / med
            worst.append((ratio, f"{e} n{n} {s}+{r}", np.percentile(a, 99),
                          med))
worst.sort(reverse=True)
for ratio, name, p99, med in worst[:8]:
    print(f"  {name}: p99/med = {ratio:.1f} (p99={p99:.0f}, med={med:.0f})")

print("\n=== user-triggered reset share ===")
for e, n in ENV_N:
    row = []
    for r in RESETTERS:
        for s in STEERERS:
            k = key(e, n, r, s)
            share = (arr(k, "resets_user").mean()
                     / max(arr(k, "resets_total").mean(), 1e-9))
            row.append(f"{s}+{r} {share:.2f}")
    print(f"  {e} n{n}: " + " | ".join(row))
