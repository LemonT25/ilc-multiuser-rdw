"""Root-cause probe for the null FeAR-term ablation: how often does the
responsibility bonus (J_eff = J - w_fear*debt_share) actually flip which
candidate wins, and how large is the bonus vs the J gaps between candidates?
Run: nice -n 10 python eval2/fear_flip_probe.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from murdw_sim import make_env, make_controller, TreasureHuntWalker
from cf_coord import SteppableSim, CFCoordinator
from run_compare import BEST, tuned_params


def main():
    n_dec = n_applied = n_flip = n_multiuser = 0
    gaps = []
    bonuses = []
    for env_name, n in [("e2", 3), ("e3", 6)]:
        st, rs = BEST[(env_name, n)]
        for sd in range(3):
            env = make_env(env_name)
            walkers = [TreasureHuntWalker(n_waypoints=30) for _ in range(n)]
            sim = SteppableSim(env, walkers,
                               [make_controller(st) for _ in range(n)],
                               resetter=rs)
            coord = CFCoordinator(sim, mode="full", log_decisions=True,
                                  **tuned_params())
            out = coord.run_episode(seed=f"probe-{sd}")
            for d in out["decisions"]:
                cands = d["cands"]
                if not cands:
                    continue
                n_dec += 1
                users = {c["user"] for c in cands}
                if len(users) > 1:
                    n_multiuser += 1
                best_J = min(cands, key=lambda c: c["J"])
                best_E = min(cands, key=lambda c: c["J_eff"])
                if d["chosen"]:
                    n_applied += 1
                    if (best_E["user"], best_E["type"]) != \
                            (best_J["user"], best_J["type"]):
                        n_flip += 1
                js = sorted(c["J"] for c in cands)
                if len(js) > 1:
                    gaps.append(js[1] - js[0])
                bonuses.extend(c["J"] - c["J_eff"] for c in cands)
    print(f"decisions with candidates: {n_dec}, multi-user candidate sets: "
          f"{n_multiuser} ({100*n_multiuser/max(n_dec,1):.0f}%)")
    print(f"applied: {n_applied}, selection flipped by fear bonus: {n_flip}")
    print(f"J gap top-2 candidates: median {np.median(gaps):.3f}, "
          f"p25 {np.percentile(gaps, 25):.3f}")
    print(f"fear bonus size: median {np.median(bonuses):.3f}, "
          f"max {np.max(bonuses):.3f}")


if __name__ == "__main__":
    main()
