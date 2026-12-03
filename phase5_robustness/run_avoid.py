"""Phase-5 experiment 4: self-avoiding-walker external-validity probe.

Adds a simple passive self-avoidance term to the users (stepsim avoid_k/
avoid_r): heading repulsion away from neighbours closer than 1.5 m (front
half-plane only), strength avoid_k in {0.5, 1.0, 2.0} rad/s, linear falloff.
The do()-rollouts of the coordinator include the avoidance (oracle setting),
so cfc competes against avoidance-aware users on fair terms.

Questions (reported honestly either way):
  (a) how much does the pair-collision (user-user reset) channel shrink once
      users avoid each other on their own?
  (b) how much of cfc's net benefit survives?

Protocol: e3 n4 / e3 n8 (the high-coupling cells where the pair channel and
the coordination increment are largest), arms base/indep/cfc, 5 seeds x
50 eps, episode seeds identical to eval2. NOTE: with avoid_k > 0 the virtual
paths are no longer bit-identical across arms (avoidance couples physical
state into the virtual heading); pairing is at the episode-seed level.

Output: phase5_robustness/avoid.npz
Run: nice -n 10 python phase5_robustness/run_avoid.py
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval2"))
from run_compare import (BEST, FIELDS, N_TARGETS, EPISODES,  # noqa: E402
                         arm_mode, tuned_params)
from murdw_sim import make_env, make_controller, TreasureHuntWalker  # noqa
from cf_coord import SteppableSim, CFCoordinator, gini  # noqa: E402

CONDS = [("e3", 4), ("e3", 8)]
ARMS = ["base", "indep", "cfc"]
AVOID_KS = [0.5, 1.0, 2.0]
AVOID_R = 1.5
SEEDS = 5


def run_block(args):
    env_name, n, arm, ak, seed, params = args
    st, rs = BEST[(env_name, n)]
    rows = np.zeros((EPISODES, len(FIELDS)))
    for ep in range(EPISODES):
        sd = f"{seed}-{ep}"
        env = make_env(env_name)
        walkers = [TreasureHuntWalker(n_waypoints=N_TARGETS)
                   for _ in range(n)]
        sim = SteppableSim(env, walkers,
                           [make_controller(st) for _ in range(n)],
                           resetter=rs, avoid_k=ak, avoid_r=AVOID_R)
        if arm == "base":
            out = sim.run_episode(seed=sd)
            out["gini_resets"] = gini(out["resets_total"])
        else:
            coord = CFCoordinator(sim, mode=arm_mode(arm), **params)
            out = coord.run_episode(seed=sd)
        rw = float(np.sum(out["resets_wall"]))
        ru = float(np.sum(out["resets_user"]))
        rp = float(np.sum(out.get("resets_proact", [0] * n)))
        rows[ep] = [
            rw, ru, rp, rw + ru + rp, out["user_events"],
            float(np.sum(out["phys_dist"])), float(np.sum(out["virt_dist"])),
            float(np.mean(out["mdbr"])), out.get("min_pair_dist", np.nan),
            out.get("pair_dist_p5", np.nan), out.get("pair_dist_p50", np.nan),
            out["gini_resets"], out["steps"], out["truncated"],
            out.get("coord_time_per_frame", 0.0) * 1000,
            out.get("coord_rollouts", 0), out.get("coord_interv_now", 0),
            out.get("coord_interv_at", 0), out.get("coord_interv_slow", 0),
            (out.get("coord_fear_time", 0.0) / max(out["steps"], 1)) * 1000,
        ]
    return args[:5], rows


def key(env_name, n, arm, ak):
    return f"{env_name}_n{n}_{arm}_k{ak}"


BLOCKS = os.path.join(_HERE, "blocks_avoid")


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.makedirs(BLOCKS, exist_ok=True)
    params = tuned_params()
    tasks = [(e, n, arm, ak, sd, params)
             for (e, n) in CONDS for arm in ARMS for ak in AVOID_KS
             for sd in range(SEEDS)]
    # heavy blocks first (n8 coordinator arms)
    tasks.sort(key=lambda t: -(t[1] ** 2) * (1 if t[2] == "base" else 8))
    total = len(tasks)
    # resume support: skip already-checkpointed blocks
    todo = [t for t in tasks if not os.path.exists(
        os.path.join(BLOCKS, f"{key(t[0], t[1], t[2], t[3])}_s{t[4]}.npy"))]
    print(f"{total} blocks x {EPISODES} eps "
          f"({total - len(todo)} checkpointed, resuming)", flush=True)
    t0 = time.time()
    if todo:
        with Pool(8) as pool:
            for i, (args, rows) in enumerate(
                    pool.imap_unordered(run_block, todo, chunksize=1)):
                e, n, arm, ak, sd = args
                np.save(os.path.join(
                    BLOCKS, f"{key(e, n, arm, ak)}_s{sd}.npy"), rows)
                print(f"  {i+1}/{len(todo)} {key(e, n, arm, ak)} s{sd}  "
                      f"{time.time()-t0:.0f}s", flush=True)
    data = {}
    for (e, n) in CONDS:
        for arm in ARMS:
            for ak in AVOID_KS:
                k = key(e, n, arm, ak)
                data[k] = np.stack([
                    np.load(os.path.join(BLOCKS, f"{k}_s{sd}.npy"))
                    for sd in range(SEEDS)])
    np.savez_compressed(os.path.join(_HERE, "avoid.npz"),
                        fields=np.array(FIELDS), **data)
    print(f"done in {time.time()-t0:.0f}s -> phase5_robustness/avoid.npz")


if __name__ == "__main__":
    main()
