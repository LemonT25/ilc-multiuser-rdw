"""Unit tests for the multi-user simulator and coupling-metric prototype.
Run: nice -n 10 python -m tests.test_mu_sanity
"""
import math
import random
import sys

sys.path.insert(0, ".")
from murdw_sim import (make_env, make_controller, MultiUserSimulator,
                       TreasureHuntWalker, ScriptedWalker, apf_force,
                       reset_heading, USER_COLLISION_DIST, USER_RADIUS,
                       PhysicalSpace, feasible_mask, fear_matrix,
                       straight_traj, traj_from_recording)
from murdw_sim.geometry import wrap_angle

FAIL = []


def check(name, cond, detail=""):
    print(f"[{'ok' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAIL.append(name)


# ---------------------------------------------------------------- env
def test_circle_collision():
    env = make_env("e5")  # 10x10, circle r=1.25 at center
    check("circle: inside collides", env.collides(0.0, 1.0))
    check("circle: margin inflates", env.collides(0.0, 1.4, margin=0.2))
    check("circle: outside free", not env.collides(0.0, 1.5))
    check("circle: wall still collides", env.collides(4.9, 0.0, margin=0.2))
    ns = env.nearest_surface_point(0.0, 2.0)
    check("circle: nearest surface on the circle",
          abs(math.hypot(*ns) - 1.25) < 0.02, f"(|p|={math.hypot(*ns):.3f})")


def test_spawn_positions():
    env = make_env("e1")  # 5x5
    rng = random.Random(0)
    pts = env.spawn_positions(2, rng, margin=0.2, min_sep=1.0)
    d = math.dist(pts[0], pts[1])
    check("spawn: separation respected", d >= 1.0, f"(d={d:.2f})")
    env3 = make_env("e3")
    pts8 = env3.spawn_positions(8, random.Random(1), margin=0.2, min_sep=1.0)
    ok = all(not env3.collides(x, y, 0.2) for x, y in pts8)
    dmin = min(math.dist(a, b) for i, a in enumerate(pts8)
               for b in pts8[i + 1:])
    check("spawn: 8 users in e3 free + separated", ok and dmin >= 1.0,
          f"(dmin={dmin:.2f})")
    # determinism
    pts_b = env.spawn_positions(2, random.Random(0), margin=0.2, min_sep=1.0)
    check("spawn: deterministic given rng", pts == pts_b)


# ---------------------------------------------------------------- controllers
def test_apf_user_repulsion():
    env = make_env("e2")  # 10x10 empty
    ctrl = make_controller("apf")
    f_no = ctrl.steer_dir(0.0, 0.0, 0.0, env, others=[])
    check("apf: empty room center force ~0",
          f_no is None or math.hypot(*f_no) < 1e-6)
    f = ctrl.steer_dir(0.0, 0.0, 0.0, env, others=[(1.0, 0.0)])
    check("apf: other user pushes away (-x)", f[0] < 0 and abs(f[1]) < 1e-9,
          f"(f=({f[0]:.2f},{f[1]:.2f}))")
    # user at 0.5 m should dominate a wall at 2 m
    f2 = ctrl.steer_dir(3.0, 0.0, 0.0, env, others=[(2.5, 0.0)])
    check("apf: near user beats far wall", f2[0] > 0, f"(fx={f2[0]:.2f})")


def test_gain_bounds_multi():
    """Rotation gain ratio bounds must hold with others present."""
    ctrl = make_controller("apf")
    env = make_env("e2")
    rnd = random.Random(0)
    lo, hi = 1.0, 1.0
    for _ in range(2000):
        x, y = rnd.uniform(-4, 4), rnd.uniform(-4, 4)
        h = rnd.uniform(-math.pi, math.pi)
        dth_v = rnd.uniform(-0.05, 0.05)
        if abs(dth_v) < 1e-4:
            continue
        others = [(rnd.uniform(-4, 4), rnd.uniform(-4, 4))]
        _, dth_p = ctrl.redirect(x, y, h, 0.0, dth_v, env, others)
        r = dth_p / dth_v
        lo, hi = min(lo, r), max(hi, r)
    check("apf multi: rotation ratio in [0.806, 1.493]",
          lo >= 1 / 1.24 - 1e-9 and hi <= 1 / 0.67 + 1e-9,
          f"({lo:.3f}, {hi:.3f})")


# ---------------------------------------------------------------- resetters
def test_reset_headings():
    env = make_env("e2")
    h = reset_heading("r2c", env, 3.0, 0.0, 0.0, [])
    check("r2c: heading to center", abs(wrap_angle(h - math.pi)) < 1e-9,
          f"(h={h:.3f})")
    # r2g with another user just ahead: force should point away from them
    h = reset_heading("r2g", env, 0.0, 0.0, 0.0, [(0.4, 0.0)])
    check("r2g: heading away from close user",
          abs(wrap_angle(h - math.pi)) < 0.2, f"(h={h:.3f})")
    # r2g near a wall: away from wall
    h = reset_heading("r2g", env, 4.5, 0.0, 0.0, [])
    check("r2g: heading away from wall", abs(wrap_angle(h - math.pi)) < 0.6,
          f"(h={h:.3f})")


# ---------------------------------------------------------------- multi sim
def _collision_course_sim(resetter="r2c", n_extra=0):
    env = make_env("e2")
    # two scripted walkers walking toward each other along x
    walkers = [ScriptedWalker(heading=0.0, speed=1.4, max_dist=20.0),
               ScriptedWalker(heading=0.0, speed=1.4, max_dist=20.0)]
    ctrls = [make_controller("ns") for _ in walkers]
    sim = MultiUserSimulator(env, walkers, ctrls, resetter=resetter)
    return env, sim


class _FixedSpawnEnv(PhysicalSpace):
    """Env with deterministic spawn points for collision-course tests."""

    def __init__(self, spawns, **kw):
        super().__init__(**kw)
        self._spawns = spawns

    def spawn_positions(self, n, rng, margin=0.2, min_sep=1.0, tries=2000):
        assert n <= len(self._spawns)
        return list(self._spawns[:n])


def test_user_collision_reset():
    # NS + straight walkers facing each other: exactly one pairwise event,
    # both users reset, threshold never crossed.
    env = _FixedSpawnEnv([(-2.0, 0.0), (2.0, 0.0)], half=5.0, name="fx")
    walkers = [ScriptedWalker(heading=0.0, speed=1.4, max_dist=10.0),
               ScriptedWalker(heading=0.0, speed=1.4, max_dist=10.0)]
    ctrls = [make_controller("ns"), make_controller("ns")]
    sim = MultiUserSimulator(env, walkers, ctrls, resetter="r2c")
    # ScriptedWalker heading is virtual; physical heading is random. Force
    # physical headings via spawn rng? Instead check via a seed sweep that
    # events occur and are symmetric.
    out = sim.run_episode(seed=3, record=True)
    check("mu: user resets symmetric",
          out["resets_user"][0] == out["resets_user"][1],
          f"({out['resets_user']})")
    check("mu: pairwise events = per-user user-resets",
          out["user_events"] == out["resets_user"][0],
          f"(events={out['user_events']})")
    check("mu: min pair distance >= threshold - step",
          out["min_pair_dist"] >= USER_COLLISION_DIST - 1.4 * 0.02 - 1e-9,
          f"(min={out['min_pair_dist']:.3f})")


def test_head_on_forced():
    """Force a head-on approach by aligning physical headings with a custom
    spawn rng seed sweep: assert at least one user event triggers across
    seeds, and wall resets are counted separately."""
    env = _FixedSpawnEnv([(-2.0, 0.0), (2.0, 0.0)], half=5.0, name="fx")
    got_user_event = False
    wall_only_env = False
    for seed in range(30):
        walkers = [ScriptedWalker(heading=0.0, speed=1.4, max_dist=12.0),
                   ScriptedWalker(heading=0.0, speed=1.4, max_dist=12.0)]
        ctrls = [make_controller("ns"), make_controller("ns")]
        sim = MultiUserSimulator(env, walkers, ctrls, resetter="r2c")
        out = sim.run_episode(seed=seed)
        if out["user_events"] > 0:
            got_user_event = True
        if out["resets_wall"][0] + out["resets_wall"][1] > 0:
            wall_only_env = True
    check("mu: user events occur across seeds", got_user_event)
    check("mu: wall resets also occur and counted separately", wall_only_env)


def test_latch_no_double_count():
    """Two users pinned adjacent (within threshold at spawn cannot happen due
    to min_sep; instead: single approach event should count once per user,
    not once per frame)."""
    env = _FixedSpawnEnv([(-1.0, 0.0), (1.0, 0.0)], half=5.0, name="fx")
    walkers = [ScriptedWalker(heading=0.0, speed=1.4, max_dist=3.0),
               ScriptedWalker(heading=0.0, speed=0.0)]
    ctrls = [make_controller("ns"), make_controller("ns")]
    sim = MultiUserSimulator(env, walkers, ctrls, resetter="r2c",
                             max_steps=3000)
    # sweep spawn seeds until user 0's physical heading points roughly at
    # user 1 (spawn heading is random); then exactly one event should fire
    # during the approach, not hundreds.
    for seed in range(60):
        w = [ScriptedWalker(heading=0.0, speed=1.4, max_dist=3.0),
             ScriptedWalker(heading=0.0, speed=0.0)]
        sim = MultiUserSimulator(env, w, [make_controller("ns"),
                                          make_controller("ns")],
                                 resetter="r2c", max_steps=3000)
        out = sim.run_episode(seed=seed)
        if out["user_events"] > 0:
            check("mu latch: single approach -> few events (no per-frame spam)",
                  out["user_events"] <= 3,
                  f"(seed={seed}, events={out['user_events']})")
            return
    check("mu latch: found an approach seed", False)


def test_paired_virtual_paths():
    """Same seed -> identical virtual paths across controllers/resetters."""
    outs = []
    for ctrl, rst in (("ns", "r2c"), ("apf", "r2g"), ("s2c", "r2c")):
        env = make_env("e1")
        walkers = [TreasureHuntWalker(n_waypoints=5) for _ in range(2)]
        sim = MultiUserSimulator(env, walkers,
                                 [make_controller(ctrl) for _ in range(2)],
                                 resetter=rst)
        outs.append(sim.run_episode(seed=7)["virt_dist"])
    check("mu: virtual dists identical across controller x resetter",
          all(abs(outs[0][i] - o[i]) < 1e-9 for o in outs for i in range(2)),
          f"({[f'{v[0]:.2f}' for v in outs]})")


def test_determinism():
    env = make_env("e2")
    def run():
        walkers = [TreasureHuntWalker(n_waypoints=5) for _ in range(3)]
        sim = MultiUserSimulator(env, walkers,
                                 [make_controller("apf") for _ in range(3)],
                                 resetter="r2g")
        return sim.run_episode(seed=11, record=True)
    a, b = run(), run()
    same = (a["traj"] == b["traj"] and a["resets_wall"] == b["resets_wall"]
            and a["resets_user"] == b["resets_user"])
    check("mu: bit-exact replay determinism", same)


def test_treasure_walker():
    w = TreasureHuntWalker(n_waypoints=8)
    rng = random.Random(0)
    w.reset(rng)
    dists = []
    prev = w.pos
    for _ in range(200_000):
        wp_before = w.waypoint
        d_v, dth, done = w.step(0.02, rng)
        if w.waypoint != wp_before or done:
            dists.append(math.dist(prev, wp_before))
            prev = w.pos
            if done:
                break
    ok = all(3.5 <= d <= 8.5 for d in dists)  # reach_thresh slack
    check("treasure: target distances in [4,8] (+-reach slack)", ok,
          f"(n={len(dists)}, min={min(dists):.2f}, max={max(dists):.2f})")
    check("treasure: episode finishes after n targets", done and
          len(dists) == 8, f"(collected={len(dists)})")


# ---------------------------------------------------------------- feasible
def test_feasible_basics():
    env = make_env("e2")
    # alone at center: everything within 3 s x 1.4 m/s = 4.2 m is free
    v, mask, still = feasible_mask(env, 0.0, 0.0, None)
    check("feas: alone at center fully feasible", v == 1.0, f"(V={v:.3f})")
    # near a wall: headings into the wall infeasible
    v_w, _, _ = feasible_mask(env, 4.0, 0.0, None)
    check("feas: near wall shrinks volume", v_w < 1.0, f"(V={v_w:.3f})")
    # static blocker adjacent on +x: +x headings infeasible, volume drops
    blocker = [[(1.0, 0.0)]] * 31
    v_b, mask_b, still_b = feasible_mask(env, 0.0, 0.0, blocker)
    check("feas: adjacent user shrinks volume", v_b < 1.0, f"(V={v_b:.3f})")
    check("feas: staying still remains feasible", still_b)
    # determinism
    v_b2, mask_b2, _ = feasible_mask(env, 0.0, 0.0, blocker)
    check("feas: deterministic", v_b == v_b2 and mask_b == mask_b2)


def test_fear_directions():
    env = make_env("e2")
    # head-on approach: mutual positive fear
    traj = straight_traj([(-1.5, 0.0), (1.5, 0.0)], [0.0, math.pi],
                         [1.4, 1.4], env=env)
    m = fear_matrix(env, traj)
    check("fear: head-on mutual positive",
          m["fear_freeze"][0][1] > 0.02 and m["fear_freeze"][1][0] > 0.02,
          f"(f01={m['fear_freeze'][0][1]:.3f}, f10={m['fear_freeze'][1][0]:.3f})")
    # static vs moving: frozen static user has zero motion-influence
    traj2 = straight_traj([(2.0, 0.0), (-2.0, 0.0)], [0.0, 0.0],
                          [0.0, 1.4], env=env)
    m2 = fear_matrix(env, traj2)
    check("fear: static user motion-influence == 0",
          abs(m2["fear_freeze"][0][1]) < 1e-12,
          f"({m2['fear_freeze'][0][1]:.4f})")
    check("fear: mover's influence on static > static's on mover",
          m2["fear_freeze"][1][0] > m2["fear_freeze"][0][1],
          f"(mover->static={m2['fear_freeze'][1][0]:.3f})")


def test_fear_replay_determinism():
    env = make_env("e1")
    def run():
        walkers = [TreasureHuntWalker(n_waypoints=4) for _ in range(2)]
        sim = MultiUserSimulator(env, walkers,
                                 [make_controller("ns") for _ in range(2)],
                                 resetter="r2c")
        return sim.run_episode(seed=5, record=True)
    a, b = run(), run()
    fa = fear_matrix(env, traj_from_recording(a["traj"], frame0=500))
    fb = fear_matrix(env, traj_from_recording(b["traj"], frame0=500))
    check("fear: snapshot-replay counterfactuals deterministic",
          fa == fb)


if __name__ == "__main__":
    test_circle_collision()
    test_spawn_positions()
    test_apf_user_repulsion()
    test_gain_bounds_multi()
    test_reset_headings()
    test_user_collision_reset()
    test_head_on_forced()
    test_latch_no_double_count()
    test_paired_virtual_paths()
    test_determinism()
    test_treasure_walker()
    test_feasible_basics()
    test_fear_directions()
    test_fear_replay_determinism()
    print("\n%d failure(s)" % len(FAIL))
    sys.exit(1 if FAIL else 0)
