"""Sanity checks for the Phase-4 MARL resetter machinery.

Run: nice -n 10 python -m phase4_marl.test_marl_sim
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
torch.set_num_threads(1)

from murdw_sim import make_env, make_controller, TreasureHuntWalker
from murdw_sim.geometry import wrap_angle
from cf_coord import SteppableSim
from phase4_marl.marl_sim import (PolicyResetSim, action_heading,
                                  forward_visible_fraction, build_obs,
                                  build_state, K_ACTIONS, OBS_DIM, STATE_DIM)
from phase4_marl.mappo import Actor, Critic, RecordingPolicy, DEFAULT_CFG

PASS = 0


def check(name, cond):
    global PASS
    assert cond, f"FAIL: {name}"
    PASS += 1
    print(f"  ok: {name}")


def make_pair(env_name, n, st, rs, policy=None):
    env = make_env(env_name)
    w = [TreasureHuntWalker(n_waypoints=10) for _ in range(n)]
    ref = SteppableSim(env, w, [make_controller(st) for _ in range(n)],
                       resetter=rs)
    env2 = make_env(env_name)
    w2 = [TreasureHuntWalker(n_waypoints=10) for _ in range(n)]
    tst = PolicyResetSim(env2, w2, [make_controller(st) for _ in range(n)],
                         resetter=rs, policy=policy)
    return ref, tst


def same_result(a, b, keys=("resets_wall", "resets_user", "user_events",
                            "phys_dist", "virt_dist", "steps")):
    return all(a[k] == b[k] for k in keys)


class MimicR2C:
    """Returns exactly the r2c primary direction (guard ladder then matches
    reset_heading bit for bit)."""

    def choose(self, sim, i, kind):
        x, y = sim.pos[i]
        if (x, y) == (0.0, 0.0):
            return wrap_angle(sim.heads[i] + math.pi)
        return math.atan2(-y, -x)


def main():
    print("== 1. policy=None bit-exact with SteppableSim ==")
    for env_name, n, st, rs in [("e2", 3, "apf", "r2c"),
                                ("e3", 4, "apf", "r2g"),
                                ("e5", 2, "apf", "r2g")]:
        ref, tst = make_pair(env_name, n, st, rs)
        ra = ref.run_episode(seed="eq-0", record=True)
        rb = tst.run_episode(seed="eq-0", record=True)
        check(f"{env_name} n{n} {st}+{rs} passthrough bit-exact",
              same_result(ra, rb) and ra["traj"] == rb["traj"]
              and ra["traj_heads"] == rb["traj_heads"])

    print("== 2. mimic-r2c policy bit-exact with fixed r2c ==")
    for env_name, n in [("e2", 3), ("e3", 4), ("e1", 2)]:
        ref, tst = make_pair(env_name, n, "apf", "r2c", policy=MimicR2C())
        ra = ref.run_episode(seed="eq-1", record=True)
        rb = tst.run_episode(seed="eq-1", record=True)
        check(f"{env_name} n{n} mimic-r2c bit-exact (policy path exercised, "
              f"{rb['n_decisions']} decisions)",
              same_result(ra, rb) and ra["traj"] == rb["traj"]
              and rb["n_decisions"] > 0)

    print("== 3. action space ==")
    for a in range(K_ACTIONS):
        h = action_heading(0.7, a)
        off = wrap_angle(h - wrap_angle(0.7 + math.pi))
        check(f"action {a} offset {math.degrees(off):+.1f} deg in (-90, 90)",
              -math.pi / 2 < off < math.pi / 2) if a in (0, K_ACTIONS - 1) \
            else None
        assert -math.pi / 2 < off < math.pi / 2
    check("all 16 actions within +-pi/2 of reference", True)

    print("== 4. visible fraction ==")
    env = make_env("e2")  # 10x10 empty
    v_center = forward_visible_fraction(env, 0.0, 0.0, 0.0, [])
    v_wall = forward_visible_fraction(env, 4.5, 0.0, 0.0, [])  # facing wall
    v_user = forward_visible_fraction(env, 0.0, 0.0, 0.0, [(1.0, 0.0)])
    check(f"open center ~1 ({v_center:.2f})", v_center > 0.95)
    check(f"facing wall low ({v_wall:.2f})", v_wall < 0.25)
    check(f"user ahead reduces vis ({v_user:.2f} < {v_center:.2f})",
          v_user < v_center - 0.05)

    print("== 5. obs/state ==")
    env = make_env("e3")
    w = [TreasureHuntWalker(n_waypoints=10) for _ in range(4)]
    sim = PolicyResetSim(env, w, [make_controller("apf") for _ in range(4)],
                         resetter="r2g", policy=None)
    sim.init_episode("obs-0")
    obs, others = build_obs(sim, 0, "wall")
    state = build_state(sim, obs, others)
    check(f"obs dim {len(obs)} == {OBS_DIM}", len(obs) == OBS_DIM)
    check(f"state dim {len(state)} == {STATE_DIM}", len(state) == STATE_DIM)
    check("obs finite", all(math.isfinite(v) for v in obs + state))
    dists = [o[0] for o in others]
    check("others distance-sorted", dists == sorted(dists))

    print("== 6. recording policy bookkeeping + determinism ==")
    torch.manual_seed(0)
    actor = Actor()
    cfg = dict(DEFAULT_CFG)

    def run(seed, gen_seed, stochastic=True):
        env = make_env("e2")
        w = [TreasureHuntWalker(n_waypoints=10) for _ in range(3)]
        pol = RecordingPolicy(actor, cfg, stochastic=stochastic,
                              gen_seed=gen_seed)
        sim = PolicyResetSim(env, w,
                             [make_controller("apf") for _ in range(3)],
                             resetter="r2g", policy=pol)
        out = sim.run_episode(seed=seed)
        return out, pol.finalize(sim)

    out1, seqs1 = run("rec-0", 7)
    out2, seqs2 = run("rec-0", 7)
    n_dec = sum(len(s["rew"]) for s in seqs1)
    check(f"decisions recorded == sim decisions ({n_dec})",
          n_dec == out1["n_decisions"] and n_dec > 0)
    check("episode deterministic given (seed, gen_seed)",
          out1["steps"] == out2["steps"]
          and out1["resets_total"] == out2["resets_total"]
          and all(np.array_equal(a["rew"], b["rew"])
                  for a, b in zip(seqs1, seqs2)))
    per_user_walk = {}
    for s in seqs1:
        pass  # d_walk folded into rew; check reward bounds instead
    rews = np.concatenate([s["rew"] for s in seqs1])
    rmax = -1.0 + cfg["w_d"] * cfg["d_cap"] + cfg["w_v"]
    check(f"rewards in [-1, {rmax:.1f}]",
          float(rews.min()) >= -1.0 - 1e-9
          and float(rews.max()) <= rmax + 1e-9)

    print("== 7. paired virtual paths (marl arm vs fixed arm, same seed) ==")
    env = make_env("e2")
    w = [TreasureHuntWalker(n_waypoints=10) for _ in range(3)]
    ref = SteppableSim(env, w, [make_controller("apf") for _ in range(3)],
                       resetter="r2c")
    ra = ref.run_episode(seed="pair-0")
    env2 = make_env("e2")
    w2 = [TreasureHuntWalker(n_waypoints=10) for _ in range(3)]
    pol = RecordingPolicy(actor, cfg, stochastic=False, gen_seed=0)
    tst = PolicyResetSim(env2, w2, [make_controller("apf") for _ in range(3)],
                         resetter="r2c", policy=pol)
    rb = tst.run_episode(seed="pair-0")
    check("virt_dist bit-identical marl vs fixed (paired design)",
          ra["virt_dist"] == rb["virt_dist"])

    print(f"\nall {PASS} checks passed")


if __name__ == "__main__":
    main()
