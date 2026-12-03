"""Learned predictor on the five conditions NOT covered by
Phase 3 (e1 n2, e3 n2, e3 n6, e4 n2, e5 n2), same protocol as phase3.run_p3
(5 seeds x 50 eps, seeds f"{s}-{ep}", frozen tuned params, max_rollouts 15).

Predictors:
  e1 / e4 / e5 : new per-environment models, generated and trained exactly
                 as the Phase-3 e5b group (150 two-user episodes, random
                 interventions, 30 epochs, 3 seeds; seed-0 deployed).
  e3 n2 / n6   : the Phase-3 e3 checkpoints UNCHANGED (trained on e3 n4+n8),
                 i.e. user counts unseen in training.

Stages: gen -> train -> run. All resume-aware.
Usage: python -m phase7_extensions.run_pred5 {gen|train|run|all} [workers]
"""
import os, sys, time, zlib
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "eval2"))

DATA_DIR = os.path.join(_HERE, "data")
RES_DIR = os.path.join(_HERE, "results")
BLK_DIR = os.path.join(_HERE, "blocks_pred5")
NEW_GROUPS = {"e1": [("e1", 2)], "e4": [("e4", 2)], "e5": [("e5", 2)]}
EPS = {("e1", 2): 150, ("e4", 2): 150, ("e5", 2): 150}
CONDS = [("e1", 2), ("e3", 2), ("e3", 6), ("e4", 2), ("e5", 2)]
ARMS = ["go", "phi", "res", "gru"]
SEEDS, EPISODES = 5, 50


def _init():
    try:
        os.nice(10)
    except OSError:
        pass


def _gen(t):
    from phase3.gen_data_mu import gen_episode
    return gen_episode(*t)


def stage_gen(workers):
    from phase3.gen_data_mu import VAL_EVERY
    os.makedirs(DATA_DIR, exist_ok=True)
    if all(os.path.exists(os.path.join(DATA_DIR, f"{g}_{s}.npz"))
           for g in NEW_GROUPS for s in ("train", "val")):
        print("gen: data present, skip"); return
    t0 = time.time()
    tasks = [(e, n, ep) for (e, n), c in EPS.items() for ep in range(c)]
    acc = {}
    with Pool(workers, initializer=_init) as pool:
        for i, (env_name, n, ep, win, frames, nres) in enumerate(
                pool.imap_unordered(_gen, tasks, chunksize=1)):
            if win is None:
                continue
            split = "val" if ep % VAL_EVERY == VAL_EVERY - 1 else "train"
            win["n_users"] = np.full(len(win["k"]), n, np.int32)
            win["ep_id"] = np.full(len(win["k"]), zlib.crc32(
                f"{env_name}-{n}-{ep}".encode()), np.int64)
            acc.setdefault((env_name, split), []).append((ep, win))
            if (i + 1) % 50 == 0:
                print(f"gen [{i+1}/{len(tasks)}] {time.time()-t0:.0f}s",
                      flush=True)
    for (group, split), wins in sorted(acc.items()):
        wins = [w for _, w in sorted(wins, key=lambda x: x[0])]
        out = {k: np.concatenate([w[k] for w in wins]) for k in wins[0]}
        np.savez_compressed(os.path.join(DATA_DIR, f"{group}_{split}.npz"),
                            **out)
        print(f"{group}_{split}: {len(out['fut_clean'])} windows "
              f"({out['fut_clean'].mean():.2f} fut_clean)", flush=True)
    print(f"gen done {time.time()-t0:.0f}s")


def stage_train():
    import torch
    import phase3.train_mu as T
    from phase3.models import Normalizer
    os.makedirs(RES_DIR, exist_ok=True)
    T.DATA_DIR, T.RES_DIR = DATA_DIR, RES_DIR
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("train device", device)
    for group in NEW_GROUPS:
        if all(os.path.exists(os.path.join(RES_DIR, f"{k}_{group}_s{s}.pt"))
               for k in ("bb", "res") for s in T.SEEDS):
            print(f"train: {group} present, skip"); continue
        tr, va = T.load(group, "train"), T.load(group, "val")
        print(f"{group}: train {len(tr['hist'])}, val {len(va['hist'])}")
        norm = Normalizer(tr["hist"], tr["ctx"], tr["phi"])
        for kind in ("bb", "res"):
            for seed in T.SEEDS:
                T.train_one(group, kind, seed, tr, va, norm, device)


def ckpt(kind, env_name):
    d = RES_DIR if env_name in NEW_GROUPS else os.path.join(
        _ROOT, "phase3", "results")
    return os.path.join(d, f"{kind}_{env_name}_s0.pt")


def run_block(args):
    import phase3.run_p3 as R
    from phase3 import predictors as P
    env_name, n, arm, seed, params = args

    def mk(arm_, env_):
        if arm_ == "res":
            return P.PhiResPred(ckpt("res", env_))
        if arm_ == "gru":
            return P.GRUPred(ckpt("bb", env_))
        return _orig(arm_, env_)
    _orig = R.make_predictor
    R.make_predictor = mk
    try:
        return R.run_block(args)
    finally:
        R.make_predictor = _orig


def stage_run(workers):
    import phase3.run_p3 as R
    os.makedirs(BLK_DIR, exist_ok=True)
    params = R.tuned_params()
    bp = lambda e, n, a, s: os.path.join(BLK_DIR, f"{R.key(e, n, a)}_{s}.npz")
    tasks = [(e, n, a, s, params) for (e, n) in CONDS for a in ARMS
             for s in range(SEEDS) if not os.path.exists(bp(e, n, a, s))]
    cost = {"e3": 4, "e1": 3}
    tasks.sort(key=lambda t: -(t[1] ** 2) * cost.get(t[0], 1))
    print(f"run: {len(tasks)} blocks", flush=True)
    t0 = time.time()
    if tasks:
        with Pool(workers, initializer=_init) as pool:
            for i, (a, rows, pu) in enumerate(
                    pool.imap_unordered(run_block, tasks, chunksize=1)):
                np.savez(bp(*a), rows=rows, pu=pu)
                print(f"  [{i+1}/{len(tasks)}] {R.key(*a[:3])} s{a[3]} "
                      f"{time.time()-t0:.0f}s", flush=True)
    data = {}
    for (e, n) in CONDS:
        for a in ARMS:
            ds = [np.load(bp(e, n, a, s)) for s in range(SEEDS)]
            data[R.key(e, n, a)] = np.stack([d["rows"] for d in ds])
            data["pu_" + R.key(e, n, a)] = np.stack([d["pu"] for d in ds])
    np.savez_compressed(os.path.join(_HERE, "pred5.npz"),
                        fields=np.array(R.FIELDS), **data)
    print(f"run done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if which in ("gen", "all"):
        stage_gen(workers)
    if which in ("train", "all"):
        stage_train()
    if which in ("run", "all"):
        stage_run(workers)
