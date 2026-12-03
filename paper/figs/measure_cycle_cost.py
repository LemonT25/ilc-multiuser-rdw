"""Per-decision-cycle wall-time distribution of the ILC.

The frozen evaluation (eval2/compare.npz) only stores decide_time
*amortized* per 50 Hz frame; this script measures the worst-case per-cycle cost.
This script re-runs the coordinator (mode "full", tuned params, same
episode seeds as eval2) and records the wall time of every decision
cycle, including skipped ones (clean-prediction cycle skipping).

Sequential, single-threaded, single process -- peak latencies must not
be polluted by multiprocessing contention on the shared box.

Run: nice -n 10 python paper/figs/measure_cycle_cost.py
Output: paper/figs/cycle_cost.npz + printed p50/p95/max per condition.
"""
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from murdw_sim import make_env, make_controller, TreasureHuntWalker  # noqa: E402
from cf_coord import SteppableSim, CFCoordinator  # noqa: E402

# strongest Phase-1 combo per (env, N) -- must match eval2/run_compare.py
BEST = {
    ("e1", 2): ("apf", "r2c"), ("e2", 2): ("apf", "r2g"),
    ("e2", 3): ("apf", "r2c"), ("e3", 2): ("apf", "r2c"),
    ("e3", 4): ("apf", "r2c"), ("e3", 6): ("apf", "r2g"),
    ("e3", 8): ("apf", "r2g"), ("e4", 2): ("apf", "r2g"),
    ("e5", 2): ("apf", "r2g"), ("e5b", 2): ("apf", "r2c"),
}
EPISODES = 10          # per condition, seeds "0-0".."0-9" (same as eval2 seed 0)
N_TARGETS = 30


class TimedCoordinator(CFCoordinator):
    """run_episode with a per-cycle wall-time trace (mirrors parent loop)."""

    def run_episode(self, seed):
        sim = self.sim
        sim.init_episode(seed)
        n = sim.n
        self.debt = [0.0] * n
        self.decisions = None
        self.clean_until = -1
        self.cycle_times = []
        st = self.stats = dict(cycles=0, skipped=0, rollouts=0, interv_now=0,
                               interv_at=0, interv_slow=0, decide_time=0.0,
                               fear_time=0.0, fear_evals=0)
        while not sim.finished and sim.steps < sim.max_steps:
            if sim.steps % self.Cf == 0:
                t0 = time.perf_counter()
                self._decide()
                dt = time.perf_counter() - t0
                st["decide_time"] += dt
                self.cycle_times.append(dt)
            sim.step_frame()
        out = sim.result()
        out["cycle_times"] = self.cycle_times
        return out


def tuned_params():
    with open(os.path.join(ROOT, "eval2", "tuned_params.json")) as fh:
        return json.load(fh)


def main():
    params = tuned_params()
    print(f"tuned params: {params}")
    data = {}
    t_start = time.time()
    for (env_name, n), (st_name, rs) in BEST.items():
        times = []
        dec = fear = 0.0
        frames = 0
        for ep in range(EPISODES):
            sd = f"0-{ep}"
            env = make_env(env_name)
            walkers = [TreasureHuntWalker(n_waypoints=N_TARGETS)
                       for _ in range(n)]
            sim = SteppableSim(env, walkers,
                               [make_controller(st_name) for _ in range(n)],
                               resetter=rs)
            coord = TimedCoordinator(sim, mode="full", **params)
            out = coord.run_episode(seed=sd)
            times.extend(out["cycle_times"])
            dec += coord.stats["decide_time"]; fear += coord.stats["fear_time"]; frames += sim.steps
        ms = np.array(times) * 1000.0
        data[f"{env_name}_n{n}"] = ms
        data[f"{env_name}_n{n}_perframe"] = np.array([1000*dec/frames, 1000*fear/frames])
        print(f"   per-frame mean {1000*dec/frames:.3f} ms, FeAR {1000*fear/frames:.3f} ms", flush=True)
        print(f"{env_name} n={n}: {len(ms)} cycles | "
              f"p50={np.percentile(ms, 50):.2f} p95={np.percentile(ms, 95):.2f} "
              f"p99={np.percentile(ms, 99):.2f} max={ms.max():.2f} ms | "
              f"mean={ms.mean():.2f} | elapsed {time.time()-t_start:.0f}s",
              flush=True)
    here = os.path.dirname(os.path.abspath(__file__))
    np.savez_compressed(os.path.join(here, "cycle_cost.npz"), **data)
    print(f"done in {time.time()-t_start:.0f}s -> paper/figs/cycle_cost.npz")


if __name__ == "__main__":
    main()
