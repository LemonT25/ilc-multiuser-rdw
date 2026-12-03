"""Phase-4 evaluation: MARL resetter under the exact Phase-2 protocol.

Same 10 (env, N) conditions, 5 seeds x 50 episodes, episode seed
f"{seed}-{ep}" -- identical to eval2/run_compare.py, so every episode is
paired with the base/indep/cfc arms in eval2/compare.npz (virtual paths are
bit-identical; verified by test_marl_sim.py check 7).

Arm: APF steering (fixed, MARR pairing) + MARL resetter (deterministic
argmax policy). One arm per trained policy seed (marl0/marl1/marl2).

Run: nice -n 10 python -m phase4_marl.eval_marl \
       --runs final_s0 final_s1 final_s2 --ckpt actor_best.pt
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch  # noqa: E402
torch.set_num_threads(1)

from murdw_sim import make_env, make_controller, TreasureHuntWalker  # noqa
from cf_coord import gini  # noqa: E402
from phase4_marl.marl_sim import PolicyResetSim  # noqa: E402
from phase4_marl.mappo import RecordingPolicy, actor_from_bytes, DEFAULT_CFG  # noqa

SEEDS = 5
EPISODES = 50
N_TARGETS = 30

ENV_N = [("e1", 2), ("e2", 2), ("e2", 3), ("e3", 2), ("e3", 4), ("e3", 6),
         ("e3", 8), ("e4", 2), ("e5", 2), ("e5b", 2)]

FIELDS = ["resets_wall", "resets_user", "resets_total", "user_events",
          "phys_dist", "virt_dist", "mdbr", "min_pair_dist", "pair_dist_p5",
          "pair_dist_p50", "gini_resets", "steps", "truncated",
          "n_decisions", "guard_overrides"]


class EvalPolicy(RecordingPolicy):
    """Deterministic policy without decision recording (fast eval)."""

    def applied(self, sim, i, final_heading):
        self._pending = None


def run_block(args):
    env_name, n, pk, actor_bytes, seed = args
    actor = actor_from_bytes(actor_bytes)
    rows = np.zeros((EPISODES, len(FIELDS)))
    per_user = np.zeros((EPISODES, n))
    for ep in range(EPISODES):
        env = make_env(env_name)
        walkers = [TreasureHuntWalker(n_waypoints=N_TARGETS)
                   for _ in range(n)]
        pol = EvalPolicy(actor, DEFAULT_CFG, stochastic=False, gen_seed=0)
        sim = PolicyResetSim(env, walkers,
                             [make_controller("apf") for _ in range(n)],
                             resetter="r2g", policy=pol)
        out = sim.run_episode(seed=f"{seed}-{ep}")
        rows[ep] = [
            float(np.sum(out["resets_wall"])),
            float(np.sum(out["resets_user"])),
            float(np.sum(out["resets_total"])),
            out["user_events"],
            float(np.sum(out["phys_dist"])),
            float(np.sum(out["virt_dist"])),
            float(np.mean(out["mdbr"])),
            out.get("min_pair_dist", np.nan),
            out.get("pair_dist_p5", np.nan),
            out.get("pair_dist_p50", np.nan),
            gini(out["resets_total"]),
            out["steps"], out["truncated"],
            out["n_decisions"], out["guard_overrides"],
        ]
        per_user[ep] = out["resets_total"]
    return (env_name, n, pk, seed), rows, per_user


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ckpt", default="actor_best.pt")
    ap.add_argument("--out", default="marl.npz")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    actors = []
    for run in args.runs:
        path = os.path.join(here, "runs", run, args.ckpt)
        sd = torch.load(path, map_location="cpu")
        import io
        buf = io.BytesIO()
        torch.save(sd, buf)
        actors.append(buf.getvalue())
        print(f"loaded {path}")

    tasks = [(e, n, pk, actors[pk], sd)
             for (e, n) in ENV_N for pk in range(len(actors))
             for sd in range(SEEDS)]
    tasks.sort(key=lambda t: -t[1])  # heavy (high-n) first
    print(f"{len(tasks)} blocks x {EPISODES} episodes")
    t0 = time.time()
    results, pu = {}, {}
    with Pool(args.workers) as pool:
        for i, (key, rows, per_user) in enumerate(
                pool.imap_unordered(run_block, tasks, chunksize=1)):
            e, n, pk, sd = key
            results.setdefault(f"{e}_n{n}_marl{pk}", {})[sd] = rows
            pu.setdefault(f"{e}_n{n}_marl{pk}", {})[sd] = per_user
            if (i + 1) % 15 == 0:
                print(f"  {i + 1}/{len(tasks)}  {time.time() - t0:.0f}s",
                      flush=True)
    data = {}
    for k, per_seed in results.items():
        data[k] = np.stack([per_seed[sd] for sd in range(SEEDS)])
    for k, per_seed in pu.items():
        data["pu_" + k] = np.stack([per_seed[sd] for sd in range(SEEDS)])
    np.savez_compressed(os.path.join(here, args.out),
                        fields=np.array(FIELDS),
                        runs=np.array(args.runs), ckpt=np.array(args.ckpt),
                        **data)
    print(f"done in {time.time() - t0:.0f}s -> phase4_marl/{args.out}")


if __name__ == "__main__":
    main()
