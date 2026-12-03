"""MARR-protocol baseline sweep: {r2c,r2g} x {apf,s2c,ns} x environments.

Conditions (MARR arXiv 2306.11433 protocol, our episode = 30 treasure targets
4-8 m at 1.4 m/s per user):
  e1 (5x5 empty)        N=2
  e2 (10x10 empty)      N=2,3
  e3 (20x20 4-squares)  N=2,4,6,8
  e4 (10x10 simple rect) N=2      \\  obstacle-variant sanity vs MARR
  e5 (10x10 center circle) N=2    /  Table 2/3 orderings
5 seeds x 50 episodes per condition; episode seed = f"{seed}-{ep}" is shared
across all conditions -> paired virtual paths.

Output: eval/baselines.npz (per-episode arrays), eval/baseline_table.md,
stdout sanity checks. Shared-box discipline: nice inherited from launcher,
8 workers, single-threaded each.

Run: nice -n 10 python eval/run_baselines.py
"""
import itertools
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from murdw_sim import (make_env, make_controller, MultiUserSimulator,
                       TreasureHuntWalker)

SEEDS = 5
EPISODES = 50
N_TARGETS = 30
ENV_N = [("e1", 2), ("e2", 2), ("e2", 3), ("e3", 2), ("e3", 4), ("e3", 6),
         ("e3", 8), ("e4", 2), ("e5", 2), ("e5b", 2)]
RESETTERS = ["r2c", "r2g"]
STEERERS = ["apf", "s2c", "ns"]

# per-episode record fields
FIELDS = ["resets_wall", "resets_user", "user_events", "resets_total",
          "phys_dist", "virt_dist", "mdbr", "min_pair_dist",
          "pair_dist_p5", "pair_dist_p50", "steps", "truncated"]


def run_block(args):
    env_name, n, resetter, steerer, seed = args
    env = make_env(env_name)
    rows = np.zeros((EPISODES, len(FIELDS)))
    for ep in range(EPISODES):
        walkers = [TreasureHuntWalker(n_waypoints=N_TARGETS)
                   for _ in range(n)]
        ctrls = [make_controller(steerer) for _ in range(n)]
        sim = MultiUserSimulator(env, walkers, ctrls, resetter=resetter)
        out = sim.run_episode(seed=f"{seed}-{ep}")
        rw = float(np.sum(out["resets_wall"]))
        ru = float(np.sum(out["resets_user"]))
        rows[ep] = [rw, ru, out["user_events"], rw + ru,
                    float(np.sum(out["phys_dist"])),
                    float(np.sum(out["virt_dist"])),
                    float(np.mean(out["mdbr"])),
                    out.get("min_pair_dist", np.nan),
                    out.get("pair_dist_p5", np.nan),
                    out.get("pair_dist_p50", np.nan),
                    out["steps"], out["truncated"]]
    return args, rows


def key(env_name, n, resetter, steerer):
    return f"{env_name}_n{n}_{resetter}_{steerer}"


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    tasks = [(e, n, r, s, sd)
             for (e, n) in ENV_N
             for r in RESETTERS for s in STEERERS
             for sd in range(SEEDS)]
    print(f"{len(tasks)} blocks x {EPISODES} episodes")
    t0 = time.time()
    results = {}
    with Pool(8) as pool:
        for i, (args, rows) in enumerate(
                pool.imap_unordered(run_block, tasks, chunksize=1)):
            e, n, r, s, sd = args
            results.setdefault(key(e, n, r, s), {})[sd] = rows
            if (i + 1) % 30 == 0:
                print(f"  {i+1}/{len(tasks)} blocks  {time.time()-t0:.0f}s",
                      flush=True)
    data = {}
    for k, per_seed in results.items():
        data[k] = np.stack([per_seed[sd] for sd in range(SEEDS)])  # [S,E,F]
    np.savez_compressed(os.path.join(os.path.dirname(__file__),
                                     "baselines.npz"),
                        fields=np.array(FIELDS), **data)
    print(f"done in {time.time()-t0:.0f}s -> eval/baselines.npz")
    write_table(data)
    sanity(data)


def stat(data, k, field, per_seed=False):
    f = FIELDS.index(field)
    arr = data[k][:, :, f]
    if per_seed:
        return arr.mean(axis=1)  # [S]
    return arr.mean(), arr.mean(axis=1).std()


def write_table(data):
    lines = ["# Multi-user baseline table (MARR protocol)",
             "", f"{SEEDS} seeds x {EPISODES} episodes; episode = "
             f"{N_TARGETS} treasure targets (4-8 m) per user, 1.4 m/s; "
             "resets/ep = summed over users (wall+user); "
             "MDbR averaged over users.", ""]
    combos = [(r, s) for r in RESETTERS for s in STEERERS]
    hdr = "| env | N | " + " | ".join(f"{s}+{r}" for r, s in combos) + " |"
    lines += [hdr, "|" + "---|" * (2 + len(combos))]
    for e, n in ENV_N:
        row = [e, str(n)]
        for r, s in combos:
            k = key(e, n, r, s)
            m, sd = stat(data, k, "resets_total")
            mw, _ = stat(data, k, "resets_wall")
            mu_, _ = stat(data, k, "resets_user")
            row.append(f"{m:.1f}±{sd:.1f} (w{mw:.0f}/u{mu_:.0f})")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## MDbR [m] / min-pair-dist p5 [m]", "", hdr,
              "|" + "---|" * (2 + len(combos))]
    for e, n in ENV_N:
        row = [e, str(n)]
        for r, s in combos:
            k = key(e, n, r, s)
            f_m = FIELDS.index("mdbr")
            f_p = FIELDS.index("pair_dist_p5")
            row.append(f"{data[k][:,:,f_m].mean():.2f} / "
                       f"{np.nanmean(data[k][:,:,f_p]):.2f}")
        lines.append("| " + " | ".join(row) + " |")
    path = os.path.join(os.path.dirname(__file__), "baseline_table.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"table -> {path}")


def paired_t(a, b):
    """Paired t over episodes (flattened seeds x episodes)."""
    d = a - b
    return d.mean() / max(d.std(ddof=1) / np.sqrt(len(d)), 1e-12)


def sanity(data):
    f_tot = FIELDS.index("resets_total")
    print("\n=== sanity checks ===")
    # (a) more users -> more resets (monotone in N), per combo
    for r in RESETTERS:
        for s in STEERERS:
            for env_name, ns in [("e2", [2, 3]), ("e3", [2, 4, 6, 8])]:
                m = [data[key(env_name, n, r, s)][:, :, f_tot].mean()
                     for n in ns]
                mono = all(m[i] < m[i + 1] for i in range(len(m) - 1))
                print(f"[{'ok' if mono else 'FAIL'}] (a) {env_name} {s}+{r} "
                      f"resets monotone in N: "
                      + " < ".join(f"{v:.1f}" for v in m))
    # (b) APF (with user repulsion) beats NS, same resetter
    for e, n in ENV_N:
        for r in RESETTERS:
            a = data[key(e, n, r, "apf")][:, :, f_tot].ravel()
            b = data[key(e, n, r, "ns")][:, :, f_tot].ravel()
            t = paired_t(a, b)
            ok = a.mean() < b.mean()
            print(f"[{'ok' if ok else 'FAIL'}] (b) {e} n{n} {r}: "
                  f"apf {a.mean():.1f} < ns {b.mean():.1f} (paired t={t:.1f})")
    # (c) MARR-style orderings (Tab. 2/3 columns: APF+R2G, S2C+R2C, NS+R2C)
    print("--- (c) MARR column ordering: APF+R2G vs S2C+R2C vs NS+R2C ---")
    for e, n in ENV_N:
        a = data[key(e, n, "r2g", "apf")][:, :, f_tot].mean()
        b = data[key(e, n, "r2c", "s2c")][:, :, f_tot].mean()
        c = data[key(e, n, "r2c", "ns")][:, :, f_tot].mean()
        print(f"    {e} n{n}: APF+R2G {a:.1f} | S2C+R2C {b:.1f} | "
              f"NS+R2C {c:.1f}")


if __name__ == "__main__":
    main()
