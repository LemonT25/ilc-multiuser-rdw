"""MAPPO training loop for the MARR-style resetter (Phase 4).

Training distribution (aligned with MARR: E2/E3, 2-4 users mixed):
  (e2, 2), (e2, 3), (e3, 2), (e3, 3), (e3, 4)  -- uniform per episode.
Steering fixed to APF (MARR's pairing); the policy only picks reset
directions. Training episode seeds ("tr{seed}-...") are disjoint from the
evaluation protocol seeds ("{s}-{ep}", s in 0..4).

Budget bookkeeping: "steps" reported as user-frames (per-agent env steps, the
ML-Agents convention MARR trains ~1.5e7 of). A checkpoint is saved when the
1.5e7 user-frame mark is crossed; training continues to the requested
iteration count and the curve shows the plateau (RESULT.md reports both).

Shared-box discipline: nice -n 10, Pool(7) workers + 1 learner process,
OMP/MKL/torch threads = 1.

Run:  nice -n 10 python -m phase4_marl.train \
        --tag s0 --seed 0
"""
import argparse
import json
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
from phase4_marl.marl_sim import PolicyResetSim  # noqa: E402
from phase4_marl.mappo import (Actor, Critic, RecordingPolicy, DEFAULT_CFG,  # noqa
                               compute_gae, ppo_update, actor_to_bytes,
                               actor_from_bytes)

TRAIN_CONDS = [("e2", 2), ("e2", 3), ("e3", 2), ("e3", 3), ("e3", 4)]
VAL_CONDS = [("e2", 3), ("e3", 4)]
VAL_EPS = 10
# Phase-1 strongest fixed-resetter baselines on the val conditions (resets/ep,
# apf steering; eval/baseline_table.md) -- used only to normalize the val score
VAL_BASE = {("e2", 3): 38.7, ("e3", 4): 29.9}
N_TARGETS = 30


def _run_episode(actor, cfg, env_name, n, seed, gen_seed, stochastic,
                 collect):
    env = make_env(env_name)
    walkers = [TreasureHuntWalker(n_waypoints=N_TARGETS) for _ in range(n)]
    policy = RecordingPolicy(actor, cfg, stochastic=stochastic,
                             gen_seed=gen_seed)
    sim = PolicyResetSim(env, walkers,
                         [make_controller("apf") for _ in range(n)],
                         resetter="r2g", policy=policy)
    out = sim.run_episode(seed=seed)
    seqs = policy.finalize(sim) if collect else []
    stat = {
        "env": env_name, "n": n,
        "resets": float(sum(out["resets_total"])),
        "resets_wall": float(sum(out["resets_wall"])),
        "resets_user": float(sum(out["resets_user"])),
        "decisions": out["n_decisions"],
        "guard": out["guard_overrides"],
        "frames": out["steps"],
        "user_frames": out["steps"] * n,
        "mdbr": float(np.mean(out["mdbr"])),
    }
    if collect and seqs:
        stat["mean_rew"] = float(np.mean(
            np.concatenate([s["rew"] for s in seqs])))
    return seqs, stat


def worker(task):
    actor_bytes, cfg, episodes, stochastic, collect = task
    actor = actor_from_bytes(actor_bytes, cfg["hidden"])
    all_seqs, all_stats = [], []
    for (env_name, n, seed, gen_seed) in episodes:
        seqs, stat = _run_episode(actor, cfg, env_name, n, seed, gen_seed,
                                  stochastic, collect)
        all_seqs.extend(seqs)
        all_stats.append(stat)
    return all_seqs, all_stats


def chunk(lst, k):
    out = [[] for _ in range(k)]
    for i, x in enumerate(lst):
        out[i % k].append(x)
    return [c for c in out if c]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--eps-per-iter", type=int, default=48)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--val-eps", type=int, default=VAL_EPS)
    ap.add_argument("--cfg", type=str, default="{}",
                    help="JSON overrides of DEFAULT_CFG")
    args = ap.parse_args()

    cfg = dict(DEFAULT_CFG)
    cfg.update(json.loads(args.cfg))
    here = os.path.dirname(os.path.abspath(__file__))
    run_dir = os.path.join(here, "runs", args.tag)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as fh:
        json.dump({"cfg": cfg, "args": vars(args)}, fh, indent=1)
    log = open(os.path.join(run_dir, "log.txt"), "w")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    actor = Actor(cfg["hidden"])
    critic = Critic(cfg["hidden"])
    opt = torch.optim.Adam(list(actor.parameters())
                           + list(critic.parameters()), lr=cfg["lr"])
    cond_rng = np.random.default_rng(args.seed + 1000)

    curve = {"iter": [], "user_frames": [], "decisions": [], "mean_rew": [],
             "train_resets_per_ep": [], "entropy": [], "clipfrac": [],
             "val_iter": [], "val_score": [], "val_e2n3": [], "val_e3n4": []}
    total_uf = 0
    total_dec = 0
    best_val = float("inf")
    ckpt_15m_saved = False
    t0 = time.time()

    with Pool(args.workers) as pool:
        for it in range(args.iters):
            # ---------------- sample -------------------------------------
            eps = []
            for k in range(args.eps_per_iter):
                env_name, n = TRAIN_CONDS[cond_rng.integers(
                    len(TRAIN_CONDS))]
                eps.append((env_name, n, f"tr{args.seed}-{it}-{k}",
                            args.seed * 10 ** 6 + it * 1000 + k))
            ab = actor_to_bytes(actor)
            tasks = [(ab, cfg, c, True, True)
                     for c in chunk(eps, args.workers)]
            seqs, stats = [], []
            for s, st in pool.imap_unordered(worker, tasks):
                seqs.extend(s)
                stats.extend(st)
            uf = sum(s["user_frames"] for s in stats)
            dec = sum(s["decisions"] for s in stats)
            total_uf += uf
            total_dec += dec
            # ---------------- update -------------------------------------
            compute_gae(seqs, critic, cfg["gamma"], cfg["lam"])
            up = ppo_update(actor, critic, opt, seqs, cfg)
            mean_rew = float(np.mean(
                np.concatenate([s["rew"] for s in seqs])))
            resets_ep = float(np.mean([s["resets"] for s in stats]))
            curve["iter"].append(it)
            curve["user_frames"].append(total_uf)
            curve["decisions"].append(total_dec)
            curve["mean_rew"].append(mean_rew)
            curve["train_resets_per_ep"].append(resets_ep)
            curve["entropy"].append(up["entropy"])
            curve["clipfrac"].append(up["clipfrac"])
            say(f"it {it:3d}  uf {total_uf / 1e6:6.1f}M  dec {total_dec:7d}  "
                f"rew {mean_rew:+.3f}  resets/ep {resets_ep:6.1f}  "
                f"ent {up['entropy']:.3f}  clip {up['clipfrac']:.2f}  "
                f"{time.time() - t0:5.0f}s")
            if total_uf >= 1.5e7 and not ckpt_15m_saved:
                torch.save(actor.state_dict(),
                           os.path.join(run_dir, "actor_15M.pt"))
                ckpt_15m_saved = True
                say(f"  [ckpt] 1.5e7 user-frames crossed at iter {it}")
            # ---------------- validation ---------------------------------
            if it % args.val_every == args.val_every - 1 \
                    or it == args.iters - 1:
                ab = actor_to_bytes(actor)
                veps = [(e, n, f"val-{k}", 0)
                        for (e, n) in VAL_CONDS for k in range(args.val_eps)]
                vtasks = [(ab, cfg, c, False, False)
                          for c in chunk(veps, args.workers)]
                vstats = []
                for _s, st in pool.imap_unordered(worker, vtasks):
                    vstats.extend(st)
                per = {c: np.mean([s["resets"] for s in vstats
                                   if (s["env"], s["n"]) == c])
                       for c in VAL_CONDS}
                score = float(np.mean([per[c] / VAL_BASE[c]
                                       for c in VAL_CONDS]))
                curve["val_iter"].append(it)
                curve["val_score"].append(score)
                curve["val_e2n3"].append(float(per[("e2", 3)]))
                curve["val_e3n4"].append(float(per[("e3", 4)]))
                say(f"  [val] score {score:.3f}  e2n3 {per[('e2', 3)]:.1f}  "
                    f"e3n4 {per[('e3', 4)]:.1f}")
                if score < best_val:
                    best_val = score
                    torch.save(actor.state_dict(),
                               os.path.join(run_dir, "actor_best.pt"))
            np.savez(os.path.join(run_dir, "curve.npz"),
                     **{k: np.array(v) for k, v in curve.items()})

    torch.save(actor.state_dict(), os.path.join(run_dir, "actor_final.pt"))
    say(f"done: {total_uf / 1e6:.1f}M user-frames, {total_dec} decisions, "
        f"best val {best_val:.3f}, {time.time() - t0:.0f}s")
    log.close()


if __name__ == "__main__":
    main()
