"""Extract explainable decision examples from CF-Coordinator episodes.

Runs one logged episode per environment and prints the most instructive
decision records (an ordering decision with FeAR debt, a direction-choice at
a predicted forced reset, and a rejected intervention), formatted for
PHASE2_RESULT.md.
Run: nice -n 10 python eval2/examples.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from murdw_sim import make_env, make_controller, TreasureHuntWalker
from cf_coord import SteppableSim, CFCoordinator
from run_compare import BEST, tuned_params

N_TARGETS = 30


def run_logged(env_name, n, seed):
    st, rs = BEST[(env_name, n)]
    env = make_env(env_name)
    walkers = [TreasureHuntWalker(n_waypoints=N_TARGETS) for _ in range(n)]
    sim = SteppableSim(env, walkers,
                       [make_controller(st) for _ in range(n)], resetter=rs)
    coord = CFCoordinator(sim, mode="full", log_decisions=True,
                          **tuned_params())
    out = coord.run_episode(seed=seed)
    return out


def fmt(rec):
    return json.dumps(rec, indent=1, default=str)


def main():
    for env_name, n, seed in [("e2", 3, "0-3"), ("e3", 6, "1-7"),
                              ("e5", 2, "0-11")]:
        out = run_logged(env_name, n, seed)
        decs = out["decisions"]
        applied = [d for d in decs if d.get("chosen")]
        rejected = [d for d in decs if d["cands"] and not d.get("chosen")]
        multi = [d for d in applied if len(d["chosen"]) > 1]
        print(f"\n===== {env_name} n{n} seed {seed}: "
              f"{len(decs)} decision records, {len(applied)} applied, "
              f"{len(rejected)} evaluated-but-maintained =====")
        picks = []
        if multi:
            picks.append(("multi-intervention (ordering)", multi[0]))
        if applied:
            picks.append(("applied", applied[len(applied) // 2]))
        if rejected:
            picks.append(("rejected (margin not met)",
                          rejected[len(rejected) // 2]))
        for tag, rec in picks[:3]:
            print(f"--- {tag} ---")
            print(fmt(rec))


if __name__ == "__main__":
    main()
