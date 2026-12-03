"""Phase-2 smoke: cost + first signal on a few conditions, few episodes.
Run: nice -n 10 python eval2/smoke.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from murdw_sim import make_env, make_controller, TreasureHuntWalker
from cf_coord import SteppableSim, CFCoordinator

N_TARGETS = 30


def build(env_name, n, steerer, resetter):
    env = make_env(env_name)
    walkers = [TreasureHuntWalker(n_waypoints=N_TARGETS) for _ in range(n)]
    ctrls = [make_controller(steerer) for _ in range(n)]
    return SteppableSim(env, walkers, ctrls, resetter=resetter)


def run(env_name, n, steerer, resetter, arm, seeds):
    tot, wall, user, proact, tms, per_frame = [], [], [], [], [], []
    rollouts = []
    for sd in seeds:
        sim = build(env_name, n, steerer, resetter)
        t0 = time.perf_counter()
        if arm == "base":
            out = sim.run_episode(seed=sd)
        else:
            out = CFCoordinator(sim, mode=arm).run_episode(seed=sd)
        tms.append(time.perf_counter() - t0)
        tot.append(sum(out["resets_total"]))
        wall.append(sum(out["resets_wall"]))
        user.append(sum(out["resets_user"]))
        proact.append(sum(out.get("resets_proact", [0])))
        if arm != "base":
            per_frame.append(out["coord_time_per_frame"] * 1000)
            rollouts.append(out["coord_rollouts"])
    msg = (f"{env_name} n{n} {arm:11s}: resets {np.mean(tot):6.1f} "
           f"(w{np.mean(wall):.0f}/u{np.mean(user):.0f}/p{np.mean(proact):.0f})"
           f"  ep_time {np.mean(tms):5.1f}s")
    if per_frame:
        msg += (f"  coord {np.mean(per_frame):.2f} ms/frame, "
                f"{np.mean(rollouts):.0f} rollouts/ep")
    print(msg, flush=True)
    return np.mean(tot)


def main():
    seeds = [f"0-{e}" for e in range(4)]
    for env_name, n, st, rs in [("e1", 2, "apf", "r2c"),
                                ("e2", 3, "apf", "r2c"),
                                ("e3", 8, "apf", "r2g")]:
        for arm in ["base", "independent", "full", "naive"]:
            run(env_name, n, st, rs, arm, seeds)


if __name__ == "__main__":
    main()
