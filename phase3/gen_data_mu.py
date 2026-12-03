"""Phase-3 training data: multi-user trajectories from murdw_sim.

The Phase-2a checkpoints are NOT usable here: they assume the S2CAlpha
controller (steer-to-center, scalar alpha), the empty 10x10 room and the
StyleWalker; the multi-user sim uses APF steering (others as mobile
repulsors), different rooms with obstacles, and the TreasureHuntWalker. Per
the Phase-3 contingency we therefore retrain the SAME architectures on
murdw_sim data (single-variable control: identical data, epochs, parameter
count for blackbox vs Phi+residual; only the Phi input differs).

Episodes use each condition's deployment configuration (BEST steering +
resetter from Phase 1) and include RANDOM coordinator-style interventions
(slow g_T caps and commanded resets at rates matching Phase-2 coordinator
usage), so BOTH learned predictors see gain interventions and post-reset
histories in-support -- the fair version of the do()-query test: any
remaining structural advantage is about query-conditional reliability, not
an engineered data gap.

One model group per environment (e2 pools n2+n3, e3 pools n4+n8, e5b n2):
ctx normalization and obstacle geometry are env-specific.

Windows: past 2 s @10 Hz + future 3 s; anchors on a 1 s stride per user.
Deviation from phase2a, documented: windows with resets in the PAST are
kept (deployment queries them constantly, e.g. right after a reset);
futures must be reset-free (regression target; predictions past the first
event are never consumed -- the ghost machinery switches to the known
resetter + CV there).

Output: phase3/data/{group}_{split}.npz. Seeds are disjoint from the
evaluation protocol (namespace "gen").
Run: nice -n 10 python -m phase3.gen_data_mu
"""
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from murdw_sim import make_env, make_controller, TreasureHuntWalker
from phase3.ghost_sim import GhostSim
from phase3.features import episode_windows
from phase3.phi_mu import EnvSegs

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "eval2"))
from run_compare import BEST, N_TARGETS  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# (env, n): episodes. Sized for ~25-35k fut-clean train windows per group.
EPS = {("e2", 2): 60, ("e2", 3): 60, ("e3", 4): 40, ("e3", 8): 20,
       ("e5b", 2): 150}
GROUPS = {"e2": [("e2", 2), ("e2", 3)], "e3": [("e3", 4), ("e3", 8)],
          "e5b": [("e5b", 2)]}
VAL_EVERY = 8            # every 8th episode -> val split
P_RESET = 0.01           # per user per 0.5 s cycle: random commanded reset
P_SLOW = 0.01            # per user per cycle: random slow (one cycle long)
CYCLE = 25               # frames


def gen_episode(env_name, n, ep):
    st, rs = BEST[(env_name, n)]
    env = make_env(env_name)
    sim = GhostSim(env, [TreasureHuntWalker(n_waypoints=N_TARGETS)
                         for _ in range(n)],
                   [make_controller(st) for _ in range(n)], resetter=rs,
                   record=True)
    seed = f"gen-{env_name}-{n}-{ep}"
    irng = random.Random(f"{seed}:interv")
    sim.init_episode(seed)
    rows = []
    while True:
        if sim.steps % CYCLE == 0 and not sim.finished:
            for i in range(n):
                if sim.done[i]:
                    continue
                if irng.random() < P_RESET:
                    sim.schedule_reset(i, sim.steps + 1,
                                       irng.uniform(-np.pi, np.pi))
                if irng.random() < P_SLOW:
                    sim.set_slow(i, sim.steps + CYCLE)
        fin = sim.step_frame()
        rows.append([(sim.pos[i][0], sim.pos[i][1], sim.heads[i],
                      sim.mlog[-1][i][0], sim.mlog[-1][i][1], 0.0,
                      max(0, sim.slow_until[i] - sim.steps))
                     for i in range(n)])
        if fin:
            break
    log = np.asarray(rows)
    for (f, u, kind) in sim.events:
        log[f - 1, u, 5] = 1.0
    win = episode_windows(log, env, EnvSegs(env))
    n_resets = len(sim.events)
    return env_name, n, ep, win, log.shape[0], n_resets


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    t0 = time.time()
    tasks = [(e, n, ep) for (e, n), cnt in EPS.items() for ep in range(cnt)]

    def _init():
        try:
            os.nice(10)
        except OSError:
            pass

    acc = {}
    with ProcessPoolExecutor(max_workers=8, initializer=_init) as ex:
        futs = [ex.submit(gen_episode, *t) for t in tasks]
        for i, fut in enumerate(as_completed(futs)):
            env_name, n, ep, win, frames, n_resets = fut.result()
            if win is None:
                continue
            group = env_name
            split = "val" if ep % VAL_EVERY == VAL_EVERY - 1 else "train"
            win["n_users"] = np.full(len(win["k"]), n, np.int32)
            import zlib
            win["ep_id"] = np.full(len(win["k"]),
                                   zlib.crc32(f"{env_name}-{n}-{ep}".encode()),
                                   np.int64)
            acc.setdefault((group, split), []).append(win)
            if (i + 1) % 25 == 0:
                print(f"[{i+1}/{len(tasks)}] {time.time()-t0:.0f}s",
                      flush=True)

    for (group, split), wins in sorted(acc.items()):
        out = {k: np.concatenate([w[k] for w in wins])
               for k in wins[0].keys()}
        path = os.path.join(DATA_DIR, f"{group}_{split}.npz")
        np.savez_compressed(path, **out)
        m = out["fut_clean"]
        print(f"{group}_{split}: {len(m)} windows ({m.mean():.2f} fut_clean, "
              f"{out['hist_clean'].mean():.2f} hist_clean, "
              f"slow>0 {(out['ctx'][:, 4] > 0).mean():.3f})", flush=True)
    print(f"done in {time.time()-t0:.0f}s -> {DATA_DIR}")


if __name__ == "__main__":
    main()
