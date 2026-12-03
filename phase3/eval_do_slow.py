"""do(slow) counterfactual accuracy -- the Phase-3 analogue of phase2a's
do(gain) sweep (RoboCF payload figure).

Query: "how does user u's next 3 s change if the coordinator caps its
translation gain for the next D frames?" Ground truth = exact no-reset
replay with the cap applied (same walker rng, GhostOracle machinery).
Training data contains ONLY one-cycle caps (D = 25 frames, ctx slow_frac
<= 0.17): D in {50, 100, 150} leaves the blackbox's support while the cap
enters Phi in closed form. Deployment (run_p3) only ever queries D = 25;
this sweep is the controlled probe of query-support sensitivity for the
paper's do()-reliability argument.

Reported: ADE@3s of the slowed user's trajectory vs D, for Phi / bb / res
(seed 0, deployment checkpoints), across all three env groups.

Run: nice -n 10 python -m phase3.eval_do_slow
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "eval2"))
from run_compare import BEST, N_TARGETS  # noqa: E402
from murdw_sim import make_env, make_controller, TreasureHuntWalker
from phase3.ghost_sim import GhostSim
from phase3.predictors import GhostOracle, PhiPred, PhiResPred, GRUPred

_HERE = os.path.dirname(os.path.abspath(__file__))
DURS = (0, 25, 50, 100, 150)          # frames; training support: {0, <=25}
CONDS = [("e2", 3), ("e3", 4), ("e5b", 2)]
N_EP = 6
ANCHOR_EVERY = 400
FIRST_ANCHOR = 600


def main():
    import torch
    torch.set_num_threads(1)      # runs alongside the 8-worker pool
    res = {}
    for (e, n) in CONDS:
        st, rs = BEST[(e, n)]
        preds = {
            "phi": PhiPred(),
            "bb": GRUPred(os.path.join(_HERE, "results", f"bb_{e}_s0.pt")),
            "res": PhiResPred(os.path.join(_HERE, "results",
                                           f"res_{e}_s0.pt")),
        }
        oracle = GhostOracle()
        errs = {(name, d): [] for name in preds for d in DURS}
        for ep in range(N_EP):
            env = make_env(e)
            sim = GhostSim(env, [TreasureHuntWalker(n_waypoints=N_TARGETS)
                                 for _ in range(n)],
                           [make_controller(st) for _ in range(n)],
                           resetter=rs, record=True)
            seed = f"doslow-{e}-{ep}"
            sim.init_episode(seed)
            oracle.begin_episode(sim, seed)
            for p in preds.values():
                p.begin_episode(sim, seed)
            next_anchor = FIRST_ANCHOR
            while not sim.step_frame():
                if sim.steps < next_anchor:
                    continue
                next_anchor += ANCHOR_EVERY
                u = (sim.steps // ANCHOR_EVERY) % n
                if sim.done[u]:
                    continue
                for d in DURS:
                    keep = sim.slow_until[u]
                    sim.slow_until[u] = sim.steps + d
                    gt, _ = oracle.predict(sim)
                    outs = {name: p.predict(sim)[0]
                            for name, p in preds.items()}
                    sim.slow_until[u] = keep
                    if u not in gt:
                        continue
                    for name in preds:
                        de = np.hypot(
                            *(outs[name][u][1:] - gt[u][1:]).T)
                        errs[(name, d)].append(de.mean())
        row = {}
        for name in preds:
            row[name] = [float(np.mean(errs[(name, d)])) for d in DURS]
        res[f"{e}_n{n}"] = row
        print(f"{e} n{n} ({len(errs[('phi', 0)])} anchors) ADE@3s vs "
              f"slow duration {DURS}:")
        for name in ("phi", "bb", "res"):
            print("   " + name + "  " +
                  "  ".join(f"{v:.3f}" for v in row[name]))
        print(f"   bb/res ratio at D=150: "
              f"{row['bb'][-1]/row['res'][-1]:.2f}", flush=True)
    np.savez(os.path.join(_HERE, "results", "do_slow.npz"),
             durs=np.array(DURS),
             **{f"{k}_{nm}": np.array(v) for k, r in res.items()
                for nm, v in r.items()})
    print(f"-> {os.path.join(_HERE, 'results', 'do_slow.npz')}")


if __name__ == "__main__":
    main()
