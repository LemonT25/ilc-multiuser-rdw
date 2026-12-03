"""MAPPO for the MARR-style learned resetter (Phase 4).

CTDE: decentralized actor over per-agent observations, centralized critic
over obs + pooled global features (marl_sim.build_state). Decisions are
event-driven (one per reset), so trajectories are per-(episode, user)
decision sequences; GAE runs over those sequences with a per-decision
discount (documented protocol difference vs per-frame discounting).

Hyperparameters follow standard MAPPO practice (Yu et al. 2022): orthogonal
init, tanh MLPs, Adam, clip 0.2, GAE lambda 0.95, entropy bonus, grad-norm
clip 0.5, advantage normalization. lr / entropy / reward weights are swept
(sweep.py) and the sweep is logged -- honesty discipline: no de-tuning.
"""
import math

import numpy as np
import torch
import torch.nn as nn

from phase4_marl.marl_sim import (OBS_DIM, STATE_DIM, K_ACTIONS,
                                  action_heading, build_obs, build_state,
                                  forward_visible_fraction)

DEFAULT_CFG = {
    "lr": 5e-4,
    "gamma": 0.95,          # per decision (event-level semi-MDP)
    "lam": 0.95,
    "clip": 0.2,
    "epochs": 4,
    "minibatches": 2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "hidden": 128,
    "w_d": 0.1,             # reward weight: meters walked before next reset
    "w_v": 0.5,             # reward weight: forward visible-area fraction
    "d_cap": 30.0,          # cap on the distance term (rare outliers)
}


def _mlp(inp, out, hidden, out_gain):
    def init(layer, gain):
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0.0)
        return layer
    return nn.Sequential(
        init(nn.Linear(inp, hidden), math.sqrt(2)), nn.Tanh(),
        init(nn.Linear(hidden, hidden), math.sqrt(2)), nn.Tanh(),
        init(nn.Linear(hidden, out), out_gain))


class Actor(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = _mlp(OBS_DIM, K_ACTIONS, hidden, 0.01)

    def forward(self, obs):
        return self.net(obs)


class Critic(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = _mlp(STATE_DIM, 1, hidden, 1.0)

    def forward(self, state):
        return self.net(state).squeeze(-1)


class RecordingPolicy:
    """Policy object for PolicyResetSim: runs the actor, assembles the
    event-driven reward, and records per-user decision sequences.

    Consumes no python random state (torch.Generator only) -> virtual paths
    stay paired across arms.
    """

    def __init__(self, actor, cfg, stochastic=True, gen_seed=0):
        self.actor = actor
        self.cfg = cfg
        self.stochastic = stochastic
        self.gen = torch.Generator().manual_seed(gen_seed)
        self.reset_episode()

    def reset_episode(self):
        self.seqs = {}        # user -> list of decision dicts
        self.mark = {}        # user -> phys_dist at last decision
        self._pending = None

    def choose(self, sim, i, kind):
        obs, others = build_obs(sim, i, kind)
        state = build_state(sim, obs, others)
        t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(t)[0]
        if self.stochastic:
            probs = torch.softmax(logits, dim=-1)
            a = int(torch.multinomial(probs, 1, generator=self.gen).item())
            logp = float(torch.log_softmax(logits, dim=-1)[a].item())
        else:
            a = int(torch.argmax(logits).item())
            logp = 0.0
        self._pending = (i, obs, state, a, logp)
        return action_heading(sim.heads[i], a)

    def applied(self, sim, i, final_heading):
        pi, obs, state, a, logp = self._pending
        assert pi == i
        self._pending = None
        x, y = sim.pos[i]
        others_pos = [sim.pos[j] for j in range(sim.n) if j != i]
        vis = forward_visible_fraction(sim.env, x, y, final_heading,
                                       others_pos)
        # close the user's previous open decision with the walked distance
        seq = self.seqs.setdefault(i, [])
        if seq and "d_walk" not in seq[-1]:
            seq[-1]["d_walk"] = sim.phys_dist[i] - self.mark[i]
        self.mark[i] = sim.phys_dist[i]
        seq.append({"obs": obs, "state": state, "a": a, "logp": logp,
                    "vis": vis})

    def finalize(self, sim):
        """Close open decisions at episode end; returns per-user sequences
        as numpy arrays with assembled rewards."""
        cfg = self.cfg
        out = []
        for i, seq in self.seqs.items():
            if seq and "d_walk" not in seq[-1]:
                seq[-1]["d_walk"] = sim.phys_dist[i] - self.mark[i]
            n = len(seq)
            if n == 0:
                continue
            obs = np.array([d["obs"] for d in seq], dtype=np.float32)
            state = np.array([d["state"] for d in seq], dtype=np.float32)
            act = np.array([d["a"] for d in seq], dtype=np.int64)
            logp = np.array([d["logp"] for d in seq], dtype=np.float32)
            rew = np.array([-1.0
                            + cfg["w_d"] * min(d["d_walk"], cfg["d_cap"])
                            + cfg["w_v"] * d["vis"] for d in seq],
                           dtype=np.float32)
            out.append({"obs": obs, "state": state, "act": act,
                        "logp": logp, "rew": rew})
        return out


def compute_gae(seqs, critic, gamma, lam, device="cpu"):
    """GAE over per-user decision sequences (terminal: user's task ends)."""
    if not seqs:
        return None
    all_state = torch.tensor(np.concatenate([s["state"] for s in seqs]),
                             device=device)
    with torch.no_grad():
        values = critic(all_state).cpu().numpy()
    off = 0
    for s in seqs:
        n = len(s["rew"])
        v = values[off:off + n]
        off += n
        adv = np.zeros(n, dtype=np.float32)
        last = 0.0
        for t in reversed(range(n)):
            nv = v[t + 1] if t + 1 < n else 0.0   # terminal bootstrap 0
            delta = s["rew"][t] + gamma * nv - v[t]
            last = delta + gamma * lam * last
            adv[t] = last
        s["adv"] = adv
        s["ret"] = adv + v
    return seqs


def ppo_update(actor, critic, opt, seqs, cfg, device="cpu"):
    obs = torch.tensor(np.concatenate([s["obs"] for s in seqs]),
                       device=device)
    state = torch.tensor(np.concatenate([s["state"] for s in seqs]),
                         device=device)
    act = torch.tensor(np.concatenate([s["act"] for s in seqs]),
                       device=device)
    logp_old = torch.tensor(np.concatenate([s["logp"] for s in seqs]),
                            device=device)
    adv = torch.tensor(np.concatenate([s["adv"] for s in seqs]),
                       device=device)
    ret = torch.tensor(np.concatenate([s["ret"] for s in seqs]),
                       device=device)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    nb = len(obs)
    idx = np.arange(nb)
    stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "clipfrac": 0.0}
    steps = 0
    rng = np.random.default_rng(0)
    for _ in range(cfg["epochs"]):
        rng.shuffle(idx)
        for mb in np.array_split(idx, cfg["minibatches"]):
            mb_t = torch.tensor(mb, device=device)
            logits = actor(obs[mb_t])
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
            loss = (pi_loss + cfg["vf_coef"] * v_loss
                    - cfg["ent_coef"] * ent)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(actor.parameters()) + list(critic.parameters()),
                cfg["max_grad_norm"])
            opt.step()
            stats["pi_loss"] += float(pi_loss.item())
            stats["v_loss"] += float(v_loss.item())
            stats["entropy"] += float(ent.item())
            stats["clipfrac"] += float(
                ((ratio - 1.0).abs() > cfg["clip"]).float().mean().item())
            steps += 1
    for k in stats:
        stats[k] /= max(steps, 1)
    return stats


def actor_to_bytes(actor):
    import io
    buf = io.BytesIO()
    torch.save(actor.state_dict(), buf)
    return buf.getvalue()


def actor_from_bytes(b, hidden=128):
    import io
    actor = Actor(hidden)
    actor.load_state_dict(torch.load(io.BytesIO(b), map_location="cpu"))
    actor.eval()
    return actor
