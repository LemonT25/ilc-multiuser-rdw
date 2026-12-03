"""Phase-5 experiment 5 (bonus): action-set-aligned MAPPO.

Question: is the CF-coordinator's advantage due to counterfactual
planning, or merely due to its richer action set (proactive commanded resets +
slow) that the Phase-4 MARL resetter does not have? Here the RL policy gets
the SAME action set as cfc and we ask whether coordination can be *learned*
model-free at matched actuation.

Extension over phase4_marl (everything else -- sim, steering, resetter guard,
MAPPO machinery, training distribution E2/E3 2-4 users, seeds protocol --
identical):

  Decision points:
    reactive  -- at each forced reset (wall/user), as in Phase 4:
                 16 direction bins (unchanged semantics).
    cycle     -- every 0.5 s (25 frames, cfc's decision period) each active
                 user takes one action:
                   noop | proactive commanded reset (8 full-circle direction
                   bins, applied next frame via SteppableSim.schedule_reset,
                   same accounting as cfc's reset_now) | slow (one cycle of
                   G_T_MAX translation compression via set_slow).
  One shared actor with 26 logits, masked per decision type (0-15 reactive,
  16 noop, 17-24 proact dirs, 25 slow). obs = phase4 build_obs with
  kind="cycle" (both trigger flags 0). Critic/state unchanged (CTDE).

  Reward (interval semi-MDP, uniform across decision types): when a user's
  next decision arrives, the previous decision receives
      r = -(own resets since then: wall + user + proact each cost 1)
          + w_d * min(distance walked since then, d_cap).
  A forced reset therefore lands on the *preceding* decision -- usually the
  cycle decision that could have prevented it with a proactive action: exactly
  the 2-for-1 trade cfc exploits. The Phase-4 visibility term is dropped
  (its sweep showed w_v=0 within noise, tail-val best); w_d kept at 0.1.
  gamma=0.95 per decision (~10 s horizon at 0.5 s cycles).

Determinism: policy consumes torch generators only; commanded resets/slow do
not touch walker rng streams -> episode seeds remain paired with all arms.

Run (training):  nice -n 10 python \
    phase5_robustness/pmarl.py train --tag p0 --seed 0
Run (eval):      ... pmarl.py eval --runs p0 p1 p2 --out pmarl.npz
"""
import argparse
import io
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
torch.set_num_threads(1)

from murdw_sim import make_env, make_controller, TreasureHuntWalker  # noqa
from murdw_sim.geometry import wrap_angle  # noqa: E402
from cf_coord import gini  # noqa: E402
from phase4_marl.marl_sim import (PolicyResetSim, K_ACTIONS, OBS_DIM,  # noqa
                                  STATE_DIM, action_heading, build_obs,
                                  build_state)
from phase4_marl.mappo import Critic, _mlp, compute_gae  # noqa: E402

CYCLE_F = 25                      # frames per cycle decision (0.5 s), = cfc
K_PROACT = 8
N_ACT = K_ACTIONS + 1 + K_PROACT + 1        # 26
A_NOOP = K_ACTIONS                          # 16
A_PROACT0 = K_ACTIONS + 1                   # 17..24
A_SLOW = N_ACT - 1                          # 25

MASK_REACT = np.zeros(N_ACT, dtype=bool)
MASK_REACT[:K_ACTIONS] = True
MASK_CYCLE = np.zeros(N_ACT, dtype=bool)
MASK_CYCLE[K_ACTIONS:] = True

CFG = {
    "lr": 5e-4, "gamma": 0.95, "lam": 0.95, "clip": 0.2, "epochs": 4,
    "minibatches": 4, "ent_coef": 0.01, "vf_coef": 0.5, "max_grad_norm": 0.5,
    "hidden": 128, "w_d": 0.1, "d_cap": 30.0,
}

TRAIN_CONDS = [("e2", 2), ("e2", 3), ("e3", 2), ("e3", 3), ("e3", 4)]
VAL_CONDS = [("e2", 3), ("e3", 4)]
VAL_BASE = {("e2", 3): 38.7, ("e3", 4): 29.9}
N_TARGETS = 30
NEG_INF = -1e9


def proact_heading(cur_heading, k):
    """Full-circle direction bin k in [0, K_PROACT) relative to heading."""
    off = -math.pi + 2.0 * math.pi * (k + 0.5) / K_PROACT
    return wrap_angle(cur_heading + off)


class PActor(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = _mlp(OBS_DIM, N_ACT, hidden, 0.01)

    def forward(self, obs):
        return self.net(obs)


def actor_to_bytes(actor):
    buf = io.BytesIO()
    torch.save(actor.state_dict(), buf)
    return buf.getvalue()


def actor_from_bytes(b, hidden=128):
    a = PActor(hidden)
    a.load_state_dict(torch.load(io.BytesIO(b), map_location="cpu"))
    a.eval()
    return a


class PPolicy:
    """Recording policy over both decision types with interval rewards."""

    def __init__(self, actor, cfg, stochastic=True, gen_seed=0,
                 collect=True):
        self.actor = actor
        self.cfg = cfg
        self.stochastic = stochastic
        self.collect = collect
        self.gen = torch.Generator().manual_seed(gen_seed)
        self.seqs = {}
        self.mark = {}          # user -> (resets_total, phys_dist)
        self._pending = None
        self.n_proact = 0
        self.n_slow = 0
        self.n_noop = 0

    # ---- shared
    def _act(self, obs, mask):
        t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(t)[0]
        logits = logits.masked_fill(
            ~torch.tensor(mask, dtype=torch.bool), NEG_INF)
        if self.stochastic:
            probs = torch.softmax(logits, dim=-1)
            a = int(torch.multinomial(probs, 1, generator=self.gen).item())
            logp = float(torch.log_softmax(logits, dim=-1)[a].item())
        else:
            a = int(torch.argmax(logits).item())
            logp = 0.0
        return a, logp

    def _totals(self, sim, i):
        rt = (sim.resets_wall[i] + sim.resets_user[i]
              + sim.resets_proact[i])
        return rt, sim.phys_dist[i]

    def _record(self, sim, i, obs, state, a, logp, mask):
        if not self.collect:
            return
        seq = self.seqs.setdefault(i, [])
        rt, pd = self._totals(sim, i)
        if seq:
            prt, ppd = self.mark[i]
            seq[-1]["rew"] = (-(rt - prt) + self.cfg["w_d"]
                              * min(pd - ppd, self.cfg["d_cap"]))
        self.mark[i] = (rt, pd)
        seq.append({"obs": obs, "state": state, "a": a, "logp": logp,
                    "mask": mask})

    # ---- reactive (PolicyResetSim protocol)
    def choose(self, sim, i, kind):
        obs, others = build_obs(sim, i, kind)
        state = build_state(sim, obs, others)
        a, logp = self._act(obs, MASK_REACT)
        self._pending = (i, obs, state, a, logp)
        return action_heading(sim.heads[i], a)

    def applied(self, sim, i, final_heading):
        pi, obs, state, a, logp = self._pending
        assert pi == i
        self._pending = None
        self._record(sim, i, obs, state, a, logp, MASK_REACT)

    # ---- cycle decisions
    def cycle_choose(self, sim, i):
        obs, others = build_obs(sim, i, "cycle")
        state = build_state(sim, obs, others)
        a, logp = self._act(obs, MASK_CYCLE)
        if a == A_NOOP:
            self.n_noop += 1
        elif a == A_SLOW:
            sim.set_slow(i, sim.steps + CYCLE_F)
            self.n_slow += 1
        else:
            sim.schedule_reset(i, sim.steps + 1,
                               proact_heading(sim.heads[i], a - A_PROACT0))
            self.n_proact += 1
        self._record(sim, i, obs, state, a, logp, MASK_CYCLE)

    def finalize(self, sim):
        out = []
        for i, seq in self.seqs.items():
            if not seq:
                continue
            if "rew" not in seq[-1]:
                rt, pd = self._totals(sim, i)
                prt, ppd = self.mark[i]
                seq[-1]["rew"] = (-(rt - prt) + self.cfg["w_d"]
                                  * min(pd - ppd, self.cfg["d_cap"]))
            out.append({
                "obs": np.array([d["obs"] for d in seq], dtype=np.float32),
                "state": np.array([d["state"] for d in seq],
                                  dtype=np.float32),
                "act": np.array([d["a"] for d in seq], dtype=np.int64),
                "logp": np.array([d["logp"] for d in seq], dtype=np.float32),
                "mask": np.array([d["mask"] for d in seq], dtype=bool),
                "rew": np.array([d["rew"] for d in seq], dtype=np.float32),
            })
        return out


def run_episode(sim, policy, seed):
    """Drive an episode with cycle decisions every CYCLE_F frames."""
    sim.init_episode(seed)
    while not sim.finished and sim.steps < sim.max_steps:
        if sim.steps % CYCLE_F == 0:
            for i in range(sim.n):
                if not sim.done[i] and i not in sim.pending:
                    policy.cycle_choose(sim, i)
        sim.step_frame()
    return sim.result()


def ppo_update_masked(actor, critic, opt, seqs, cfg):
    """PPO update with per-decision action masks (else = mappo.ppo_update)."""
    cat = lambda f: np.concatenate([s[f] for s in seqs])  # noqa: E731
    obs = torch.tensor(cat("obs"))
    state = torch.tensor(cat("state"))
    act = torch.tensor(cat("act"))
    logp_old = torch.tensor(cat("logp"))
    mask = torch.tensor(cat("mask"))
    adv = torch.tensor(cat("adv"))
    ret = torch.tensor(cat("ret"))
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    idx = np.arange(len(obs))
    stats = {"entropy": 0.0, "clipfrac": 0.0}
    steps = 0
    rng = np.random.default_rng(0)
    for _ in range(cfg["epochs"]):
        rng.shuffle(idx)
        for mb in np.array_split(idx, cfg["minibatches"]):
            mb_t = torch.tensor(mb)
            logits = actor(obs[mb_t]).masked_fill(~mask[mb_t], NEG_INF)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(act[mb_t])
            ratio = torch.exp(logp - logp_old[mb_t])
            a = adv[mb_t]
            l1 = ratio * a
            l2 = torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * a
            pi_loss = -torch.min(l1, l2).mean()
            v = critic(state[mb_t])
            v_loss = 0.5 * ((v - ret[mb_t]) ** 2).mean()
            ent = dist.entropy().mean()
            loss = pi_loss + cfg["vf_coef"] * v_loss - cfg["ent_coef"] * ent
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(actor.parameters()) + list(critic.parameters()),
                cfg["max_grad_norm"])
            opt.step()
            stats["entropy"] += float(ent.item())
            stats["clipfrac"] += float(
                ((ratio - 1.0).abs() > cfg["clip"]).float().mean().item())
            steps += 1
    for k in stats:
        stats[k] /= max(steps, 1)
    return stats


# ---------------------------------------------------------------- episodes
def _run_one(actor, cfg, env_name, n, seed, gen_seed, stochastic, collect):
    env = make_env(env_name)
    walkers = [TreasureHuntWalker(n_waypoints=N_TARGETS) for _ in range(n)]
    pol = PPolicy(actor, cfg, stochastic=stochastic, gen_seed=gen_seed,
                  collect=collect)
    sim = PolicyResetSim(env, walkers,
                         [make_controller("apf") for _ in range(n)],
                         resetter="r2g", policy=pol)
    out = run_episode(sim, pol, seed)
    seqs = pol.finalize(sim) if collect else []
    stat = {"env": env_name, "n": n,
            "resets": float(sum(out["resets_total"])),
            "proact": float(sum(out["resets_proact"])),
            "n_slow": pol.n_slow, "user_frames": out["steps"] * n}
    return seqs, stat, out


def worker(task):
    actor_bytes, cfg, episodes, stochastic, collect = task
    actor = actor_from_bytes(actor_bytes, cfg["hidden"])
    all_seqs, all_stats = [], []
    for (env_name, n, seed, gen_seed) in episodes:
        seqs, stat, _ = _run_one(actor, cfg, env_name, n, seed, gen_seed,
                                 stochastic, collect)
        all_seqs.extend(seqs)
        all_stats.append(stat)
    return all_seqs, all_stats


def chunk(lst, k):
    out = [[] for _ in range(k)]
    for i, x in enumerate(lst):
        out[i % k].append(x)
    return [c for c in out if c]


# ---------------------------------------------------------------- train
def train(args):
    cfg = dict(CFG)
    cfg.update(json.loads(args.cfg))
    run_dir = os.path.join(_HERE, "runs", args.tag)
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
    actor = PActor(cfg["hidden"])
    critic = Critic(cfg["hidden"])
    opt = torch.optim.Adam(list(actor.parameters())
                           + list(critic.parameters()), lr=cfg["lr"])
    cond_rng = np.random.default_rng(args.seed + 1000)
    curve = {"iter": [], "user_frames": [], "mean_rew": [],
             "train_resets_per_ep": [], "proact_per_ep": [], "entropy": [],
             "val_iter": [], "val_score": [], "val_e2n3": [], "val_e3n4": []}
    total_uf = 0
    best_val = float("inf")
    t0 = time.time()
    with Pool(args.workers) as pool:
        for it in range(args.iters):
            eps = []
            for k in range(args.eps_per_iter):
                env_name, n = TRAIN_CONDS[cond_rng.integers(
                    len(TRAIN_CONDS))]
                eps.append((env_name, n, f"ptr{args.seed}-{it}-{k}",
                            args.seed * 10 ** 6 + it * 1000 + k))
            ab = actor_to_bytes(actor)
            tasks = [(ab, cfg, c, True, True)
                     for c in chunk(eps, args.workers)]
            seqs, stats = [], []
            for s, st in pool.imap_unordered(worker, tasks):
                seqs.extend(s)
                stats.extend(st)
            total_uf += sum(s["user_frames"] for s in stats)
            compute_gae(seqs, critic, cfg["gamma"], cfg["lam"])
            up = ppo_update_masked(actor, critic, opt, seqs, cfg)
            mean_rew = float(np.mean(np.concatenate(
                [s["rew"] for s in seqs])))
            resets_ep = float(np.mean([s["resets"] for s in stats]))
            proact_ep = float(np.mean([s["proact"] for s in stats]))
            curve["iter"].append(it)
            curve["user_frames"].append(total_uf)
            curve["mean_rew"].append(mean_rew)
            curve["train_resets_per_ep"].append(resets_ep)
            curve["proact_per_ep"].append(proact_ep)
            curve["entropy"].append(up["entropy"])
            say(f"it {it:3d}  uf {total_uf / 1e6:6.1f}M  rew {mean_rew:+.3f}"
                f"  resets/ep {resets_ep:6.1f}  proact/ep {proact_ep:5.1f}"
                f"  ent {up['entropy']:.3f}  {time.time() - t0:5.0f}s")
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
    say(f"done: {total_uf / 1e6:.1f}M uf, best val {best_val:.3f}, "
        f"{time.time() - t0:.0f}s")
    log.close()


# ---------------------------------------------------------------- eval
EVAL_CONDS = [("e2", 2), ("e2", 3), ("e3", 2), ("e3", 4), ("e3", 6),
              ("e3", 8)]
EVAL_FIELDS = ["resets_wall", "resets_user", "resets_proact", "resets_total",
               "user_events", "phys_dist", "virt_dist", "mdbr",
               "min_pair_dist", "pair_dist_p5", "pair_dist_p50",
               "gini_resets", "steps", "truncated", "n_slow"]


def eval_block(task):
    env_name, n, pk, actor_bytes, seed = task
    actor = actor_from_bytes(actor_bytes)
    rows = np.zeros((50, len(EVAL_FIELDS)))
    for ep in range(50):
        _, stat, out = _run_one(actor, CFG, env_name, n, f"{seed}-{ep}", 0,
                                stochastic=False, collect=False)
        rows[ep] = [
            float(np.sum(out["resets_wall"])),
            float(np.sum(out["resets_user"])),
            float(np.sum(out["resets_proact"])),
            float(np.sum(out["resets_total"])),
            out["user_events"],
            float(np.sum(out["phys_dist"])),
            float(np.sum(out["virt_dist"])),
            float(np.mean(out["mdbr"])),
            out.get("min_pair_dist", np.nan),
            out.get("pair_dist_p5", np.nan),
            out.get("pair_dist_p50", np.nan),
            gini(out["resets_total"]),
            out["steps"], out["truncated"], stat["n_slow"],
        ]
    return (env_name, n, pk, seed), rows


def evaluate(args):
    tasks = []
    for pk, run in enumerate(args.runs):
        path = os.path.join(_HERE, "runs", run, args.ckpt)
        sd = torch.load(path, map_location="cpu")
        actor = PActor(CFG["hidden"])
        actor.load_state_dict(sd)
        ab = actor_to_bytes(actor)
        for (e, n) in EVAL_CONDS:
            for s in range(5):
                tasks.append((e, n, pk, ab, s))
    tasks.sort(key=lambda t: -t[1])
    print(f"{len(tasks)} blocks")
    t0 = time.time()
    res = {}
    with Pool(8) as pool:
        for i, (key, rows) in enumerate(
                pool.imap_unordered(eval_block, tasks, chunksize=1)):
            e, n, pk, s = key
            res.setdefault(f"{e}_n{n}_pmarl{pk}", {})[s] = rows
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(tasks)}  {time.time()-t0:.0f}s",
                      flush=True)
    data = {k: np.stack([v[s] for s in range(5)]) for k, v in res.items()}
    np.savez_compressed(os.path.join(_HERE, args.out),
                        fields=np.array(EVAL_FIELDS),
                        runs=np.array(args.runs), **data)
    print(f"done {time.time()-t0:.0f}s -> phase5_robustness/{args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--tag", required=True)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--iters", type=int, default=150)
    tr.add_argument("--eps-per-iter", type=int, default=48)
    tr.add_argument("--workers", type=int, default=7)
    tr.add_argument("--val-every", type=int, default=5)
    tr.add_argument("--val-eps", type=int, default=10)
    tr.add_argument("--cfg", type=str, default="{}")
    ev = sub.add_parser("eval")
    ev.add_argument("--runs", nargs="+", required=True)
    ev.add_argument("--ckpt", default="actor_best.pt")
    ev.add_argument("--out", default="pmarl.npz")
    args = ap.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
