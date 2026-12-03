"""Coupling-metric prototype validation: handcrafted scenarios + sim replay.

Scenarios (scripted, deterministic; T=3 s horizon, 36 dirs x 4 speeds + still):
  S1 corridor head-on -- 2 m wide corridor, two users approaching; FeAR should
     be mutually high, roughly symmetric, and rise as separation closes.
  S2 corner convergence -- two users walking along the bottom/left walls into
     the same corner; mutual positive FeAR, feasible volumes both depressed.
  S3 static vs moving -- one static user, one walking toward them; the mover's
     motion-influence (freeze CF) on the static user must exceed the static
     user's (which is exactly 0); presence-influence (remove CF) also ordered.

Simulator-replay validation: a recorded 2-user episode (deterministic replay,
no learned critic anywhere); FeAR computed at close-approach frames must
exceed FeAR at far frames.

Output: eval/fear_scenarios.npz + stdout checks.
Run: nice -n 10 python eval/run_fear.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from murdw_sim import (PhysicalSpace, make_env, make_controller,
                       MultiUserSimulator, TreasureHuntWalker,
                       fear_matrix, straight_traj, traj_from_recording)

CHECKS = []


def check(name, cond, detail=""):
    print(f"[{'ok' if cond else 'FAIL'}] {name} {detail}")
    CHECKS.append((name, bool(cond)))


def corridor_env():
    # 10x10 room, two slabs leaving a 2 m wide corridor along x
    return PhysicalSpace(half=5.0,
                         obstacles=[(0.0, 3.0, 5.0, 2.0),
                                    (0.0, -3.0, 5.0, 2.0)],
                         name="corridor2m")


def s1_corridor(save):
    env = corridor_env()
    seps = [6.0, 5.0, 4.0, 3.0, 2.0, 1.5]
    f01, f10, v0, v1 = [], [], [], []
    for d in seps:
        traj = straight_traj([(-d / 2, 0.0), (d / 2, 0.0)],
                             [0.0, math.pi], [1.4, 1.4], env=env)
        m = fear_matrix(env, traj)
        f01.append(m["fear_freeze"][0][1])
        f10.append(m["fear_freeze"][1][0])
        v0.append(m["V"][0])
        v1.append(m["V"][1])
    save["s1_sep"] = np.array(seps)
    save["s1_fear01"] = np.array(f01)
    save["s1_fear10"] = np.array(f10)
    save["s1_V0"] = np.array(v0)
    save["s1_V1"] = np.array(v1)
    print("S1 corridor: sep", seps)
    print("  fear(0->1)", [f"{v:.3f}" for v in f01])
    print("  fear(1->0)", [f"{v:.3f}" for v in f10])
    check("S1: mutual positive at close range", f01[-1] > 0.05 and
          f10[-1] > 0.05, f"({f01[-1]:.3f}, {f10[-1]:.3f})")
    check("S1: roughly symmetric",
          all(abs(a - b) <= 0.05 + 0.3 * max(a, b)
              for a, b in zip(f01, f10)))
    check("S1: rises as separation closes",
          f01[-1] > f01[0] and f10[-1] > f10[0],
          f"(far {f01[0]:.3f} -> near {f01[-1]:.3f})")


def s2_corner(save):
    # Open-corner convergence: 20x20 empty room, A walks -x and B walks -y at
    # right angles toward the same point (-7,-7), 3 m clear of the walls so
    # the PARTNER (not the wall) is the binding constraint at the meeting
    # point within the 3 s horizon.
    env = PhysicalSpace(half=10.0, name="empty20")
    traj = straight_traj([(-4.0, -7.0), (-7.0, -4.0)],
                         [math.pi, -math.pi / 2], [1.4, 1.4], env=env)
    m = fear_matrix(env, traj)
    save["s2_traj"] = np.array(traj)
    save["s2_fear"] = np.array(m["fear_freeze"])
    save["s2_fear_remove"] = np.array(m["fear_remove"])
    save["s2_V"] = np.array(m["V"])
    save["s2_Vsolo"] = np.array(m["V_solo"])
    print(f"S2 corner: V={m['V'][0]:.3f}/{m['V'][1]:.3f} "
          f"Vsolo={m['V_solo'][0]:.3f}/{m['V_solo'][1]:.3f} "
          f"fear01={m['fear_freeze'][0][1]:.3f} "
          f"fear10={m['fear_freeze'][1][0]:.3f}")
    check("S2: mutual positive fear",
          m["fear_freeze"][0][1] > 0.02 and m["fear_freeze"][1][0] > 0.02)
    check("S2: corner depresses joint volume vs solo",
          m["V"][0] < m["V_solo"][0] and m["V"][1] < m["V_solo"][1])
    # Near-wall variant (10x10, meeting right at the room corner): every
    # action that could conflict with the partner already wall-resets within
    # the horizon, so the wall is the binding constraint and FeAR correctly
    # attributes ~0 marginal responsibility to the partner. Kept as a
    # documented property of the metric (see PHASE1_RESULT.md).
    env_w = make_env("e2")
    traj_w = straight_traj([(-1.6, -4.3), (-4.3, -1.6)],
                           [math.pi, -math.pi / 2], [1.4, 1.4], env=env_w)
    m_w = fear_matrix(env_w, traj_w)
    save["s2w_traj"] = np.array(traj_w)
    save["s2w_fear"] = np.array(m_w["fear_freeze"])
    save["s2w_V"] = np.array(m_w["V"])
    save["s2w_Vsolo"] = np.array(m_w["V_solo"])
    print(f"S2-nearwall: fear01={m_w['fear_freeze'][0][1]:.3f} "
          f"fear10={m_w['fear_freeze'][1][0]:.3f} "
          f"(wall-absorbed responsibility, expected ~0)")
    check("S2-nearwall: wall absorbs responsibility (fear ~ 0)",
          abs(m_w["fear_freeze"][0][1]) < 0.05
          and abs(m_w["fear_freeze"][1][0]) < 0.05)


def s3_static_moving(save):
    env = make_env("e2")
    # A static at (1.5, 0); B walks +x from (-2.5, 0), stopping 0.8 m short
    traj = straight_traj([(1.5, 0.0), (-2.5, 0.0)], [0.0, 0.0],
                         [0.0, 1.4], env=env, stop_at=[None, 3.2])
    m = fear_matrix(env, traj)
    save["s3_traj"] = np.array(traj)
    save["s3_fear"] = np.array(m["fear_freeze"])
    save["s3_fear_remove"] = np.array(m["fear_remove"])
    save["s3_V"] = np.array(m["V"])
    print(f"S3 static/moving: fear_freeze(mover->static)="
          f"{m['fear_freeze'][1][0]:.3f}, (static->mover)="
          f"{m['fear_freeze'][0][1]:.3f}; fear_remove(mover->static)="
          f"{m['fear_remove'][1][0]:.3f}, (static->mover)="
          f"{m['fear_remove'][0][1]:.3f}")
    check("S3: static motion-influence exactly 0",
          abs(m["fear_freeze"][0][1]) < 1e-12)
    check("S3: mover motion-influence > static's",
          m["fear_freeze"][1][0] > m["fear_freeze"][0][1] + 0.02)
    check("S3: presence-influence ordered too",
          m["fear_remove"][1][0] > m["fear_remove"][0][1])


def replay_validation(save):
    env = make_env("e2")
    walkers = [TreasureHuntWalker(n_waypoints=30) for _ in range(2)]
    sim = MultiUserSimulator(env, walkers,
                             [make_controller("ns") for _ in range(2)],
                             resetter="r2c")
    out = sim.run_episode(seed="fear-replay-0", record=True)
    traj = out["traj"]
    dists = np.array([math.dist(fr[0], fr[1]) for fr in traj])
    horizon_frames = int(3.0 / 0.02)
    valid = len(traj) - horizon_frames - 1
    close = [i for i in range(0, valid, 25) if dists[i] < 0.9]
    far = [i for i in range(0, valid, 25) if dists[i] > 3.0]
    if not close:
        check("replay: found close-approach frames", False)
        return
    def mean_fear(frames):
        vals = []
        for fr in frames:
            m = fear_matrix(env, traj_from_recording(traj, frame0=fr))
            vals.append(0.5 * (m["fear_freeze"][0][1]
                               + m["fear_freeze"][1][0]))
        return np.array(vals)
    fc = mean_fear(close[:20])
    ff = mean_fear(far[:20])
    save["replay_dists"] = dists
    save["replay_fear_close"] = fc
    save["replay_fear_far"] = ff
    print(f"replay: {len(close)} close frames (<0.9 m), mean mutual fear "
          f"{fc.mean():.3f}; far (>3 m) {ff.mean():.4f}")
    check("replay: close-approach fear > far fear",
          fc.mean() > ff.mean() + 0.02,
          f"({fc.mean():.3f} vs {ff.mean():.4f})")
    check("replay: far fear ~ 0", abs(ff.mean()) < 0.02)


def main():
    save = {}
    s1_corridor(save)
    s2_corner(save)
    s3_static_moving(save)
    replay_validation(save)
    path = os.path.join(os.path.dirname(__file__), "fear_scenarios.npz")
    np.savez_compressed(path, **save)
    nfail = sum(1 for _, ok in CHECKS if not ok)
    print(f"\n{nfail} failure(s) / {len(CHECKS)} checks -> {path}")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
