"""Unit tests for cf_coord (Phase 2): steppable sim equivalence,
snapshot/restore counterfactual discipline, intervention accounting,
coordinator behavior.
Run: nice -n 10 python -m tests.test_cf_coord
"""
import math
import sys

sys.path.insert(0, ".")
from murdw_sim import (make_env, make_controller, MultiUserSimulator,
                       TreasureHuntWalker, ScriptedWalker, PhysicalSpace)
from cf_coord import SteppableSim, CFCoordinator, MODES, gini

FAIL = []


def check(name, cond, detail=""):
    print(f"[{'ok' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAIL.append(name)


def mk(env_name, n, steerer="apf", resetter="r2c", cls=SteppableSim,
       n_wp=6, **kw):
    env = make_env(env_name)
    walkers = [TreasureHuntWalker(n_waypoints=n_wp) for _ in range(n)]
    ctrls = [make_controller(steerer) for _ in range(n)]
    return cls(env, walkers, ctrls, resetter=resetter, **kw)


# ---------------------------------------------------------------- equivalence
def test_bit_exact_vs_multisim():
    """SteppableSim with no interventions == MultiUserSimulator, bit-exact:
    trajectories, headings, all counters, across envs x combos x seeds."""
    combos = [("e1", 2, "apf", "r2c"), ("e2", 3, "s2c", "r2g"),
              ("e3", 4, "ns", "r2c"), ("e5", 2, "apf", "r2g"),
              ("e4", 2, "s2c", "r2c")]
    all_ok = True
    for env_name, n, st, rs in combos:
        a = mk(env_name, n, st, rs, cls=MultiUserSimulator).run_episode(
            seed=f"eq-{env_name}", record=True)
        b = mk(env_name, n, st, rs, record=True).run_episode(
            seed=f"eq-{env_name}")
        same = (a["traj"] == b["traj"]
                and a["traj_heads"] == b["traj_heads"]
                and a["resets_wall"] == b["resets_wall"]
                and a["resets_user"] == b["resets_user"]
                and a["user_events"] == b["user_events"]
                and a["phys_dist"] == b["phys_dist"]
                and a["virt_dist"] == b["virt_dist"]
                and a["steps"] == b["steps"])
        if not same:
            all_ok = False
            print(f"    mismatch in {env_name} {st}+{rs}: "
                  f"resets {a['resets_wall']}/{b['resets_wall']} "
                  f"steps {a['steps']}/{b['steps']}")
    check("stepsim: bit-exact vs multi_sim (5 combos)", all_ok)
    ev_n = b["resets_wall"], b["resets_user"]
    check("stepsim: event log length == total resets",
          len(b["events"]) == sum(ev_n[0]) + sum(ev_n[1]),
          f"({len(b['events'])})")


def test_snapshot_restore():
    sim = mk("e2", 3)
    sim.init_episode(seed="snap-1")
    for _ in range(400):
        sim.step_frame()
    snap = sim.snapshot()
    ref = []
    for _ in range(300):
        sim.step_frame()
        ref.append(list(sim.pos))
    end_a = (list(sim.pos), list(sim.heads), list(sim.resets_wall))
    sim.restore(snap)
    got = []
    for _ in range(300):
        sim.step_frame()
        got.append(list(sim.pos))
    end_b = (list(sim.pos), list(sim.heads), list(sim.resets_wall))
    check("snapshot: restore + re-roll is bit-exact", ref == got
          and end_a == end_b)


def test_rollout_no_leak():
    """An episode interleaved with heavy snapshot/rollout/restore queries must
    be bit-exact identical to the plain episode (rollouts consume nothing)."""
    a = mk("e2", 2, record=True).run_episode(seed="leak-1")
    sim = mk("e2", 2, record=True)
    sim.init_episode(seed="leak-1")
    k = 0
    while not sim.finished:
        if k % 100 == 0:
            snap = sim.snapshot()
            for _ in range(150):
                if sim.step_frame():
                    break
            sim.restore(snap)
        sim.step_frame()
        k += 1
    b = sim.result()
    check("rollout: no leakage into main episode",
          a["traj"] == b["traj"] and a["resets_wall"] == b["resets_wall"]
          and a["resets_user"] == b["resets_user"])


def test_do_query_determinism():
    """Same do() query twice -> identical predicted events."""
    sim = mk("e1", 2)
    sim.init_episode(seed="do-1")
    for _ in range(500):
        sim.step_frame()

    def q():
        snap = sim.snapshot()
        sim.schedule_reset(0, sim.steps + 1, 1.0)
        evs = []
        for _ in range(150):
            if sim.step_frame():
                break
        evs = list(sim.events[snap["n_events"]:])
        pos = list(sim.pos)
        sim.restore(snap)
        return evs, pos
    a, b = q(), q()
    check("do(): deterministic replay of intervention query", a == b)


# ---------------------------------------------------------------- accounting
def test_proact_accounting():
    """Commanded reset: counted in resets_proact and totals, virtual path
    unchanged (paired invariance under interventions)."""
    base = mk("e1", 2).run_episode(seed="acct-1")
    sim = mk("e1", 2)
    sim.init_episode(seed="acct-1")
    n_cmd = 0
    while not sim.finished:
        if sim.steps == 200 or sim.steps == 900:
            sim.schedule_reset(0, sim.steps + 1, math.pi / 3)
            n_cmd += 1
        sim.step_frame()
    out = sim.result()
    check("proact: commanded resets counted", sum(out["resets_proact"]) ==
          n_cmd, f"({out['resets_proact']})")
    check("proact: included in totals", sum(out["resets_total"]) ==
          sum(out["resets_wall"]) + sum(out["resets_user"]) + n_cmd)
    check("proact: virtual paths unchanged under intervention",
          all(abs(a - b) < 1e-9 for a, b in
              zip(base["virt_dist"], out["virt_dist"])),
          f"({base['virt_dist'][0]:.2f} vs {out['virt_dist'][0]:.2f})")
    check("proact: physical trajectory DID change",
          any(abs(a - b) > 1e-6 for a, b in
              zip(base["phys_dist"], out["phys_dist"])))


def test_slow_bounds():
    """Slow intervention never pushes translation gain past G_T_MAX: physical
    step length >= d_v / 1.26 - eps."""
    sim = mk("e2", 2, steerer="ns")
    sim.init_episode(seed="slow-1")
    sim.set_slow(0, 10**9)
    ok = True
    for _ in range(2000):
        vd0 = sim.virt_dist[0]
        pd0 = sim.phys_dist[0]
        ev0 = len(sim.events)
        sim.step_frame()
        dv = sim.virt_dist[0] - vd0
        dp = sim.phys_dist[0] - pd0
        if dv > 0 and dp > 0 and len(sim.events) == ev0:
            if dp < dv / 1.26 - 1e-9 or dp > dv + 1e-9:
                ok = False
                break
    check("slow: gain stays within [1, G_T_MAX]", ok)


class _FixedSpawnEnv(PhysicalSpace):
    def __init__(self, spawns, **kw):
        super().__init__(**kw)
        self._spawns = spawns

    def spawn_positions(self, n, rng, margin=0.2, min_sep=1.0, tries=2000):
        assert n <= len(self._spawns)
        return list(self._spawns[:n])


# ---------------------------------------------------------------- coordinator
def test_coordinator_prevents_event():
    """Head-on scripted approach: find a seed where the base sim has a user
    event; the coordinator must intervene with an explainable record, and
    must not do worse than base on that episode."""
    def build(seed, coord_mode=None):
        env = _FixedSpawnEnv([(-2.0, 0.0), (2.0, 0.0)], half=5.0, name="fx")
        walkers = [ScriptedWalker(heading=0.0, speed=1.4, max_dist=14.0),
                   ScriptedWalker(heading=0.0, speed=1.4, max_dist=14.0)]
        ctrls = [make_controller("ns") for _ in range(2)]
        sim = SteppableSim(env, walkers, ctrls, resetter="r2c",
                           max_steps=3000)
        if coord_mode is None:
            return sim.run_episode(seed=seed)
        coord = CFCoordinator(sim, mode=coord_mode, log_decisions=True)
        return coord.run_episode(seed=seed)

    found = None
    for seed in range(40):
        out = build(seed)
        if out["user_events"] > 0:
            found = seed
            break
    check("coord test setup: found collision-course seed", found is not None)
    if found is None:
        return
    base = build(found)
    out = build(found, coord_mode="full")
    intervened = (out["coord_interv_now"] + out["coord_interv_at"]
                  + out["coord_interv_slow"]) > 0
    check("coord: intervenes on predicted conflict", intervened,
          f"(now={out['coord_interv_now']}, at={out['coord_interv_at']}, "
          f"slow={out['coord_interv_slow']})")
    check("coord: decision log has per-candidate scores",
          len(out["decisions"]) > 0 and
          all("J" in c for d in out["decisions"] for c in d["cands"]),
          f"({len(out['decisions'])} records)")
    check("coord: not worse than base on this episode",
          sum(out["resets_total"]) <= sum(base["resets_total"]),
          f"({sum(out['resets_total'])} vs {sum(base['resets_total'])})")


def test_modes_run():
    """Every mode runs a real episode and keeps the paired virtual paths."""
    base = mk("e1", 2, n_wp=4).run_episode(seed="modes-1")
    ok_all = True
    for mode in MODES:
        sim = mk("e1", 2, n_wp=4)
        coord = CFCoordinator(sim, mode=mode)
        out = coord.run_episode(seed="modes-1")
        paired = all(abs(a - b) < 1e-9 for a, b in
                     zip(base["virt_dist"], out["virt_dist"]))
        if not paired or out["truncated"]:
            ok_all = False
            print(f"    mode {mode}: paired={paired} "
                  f"truncated={out['truncated']}")
    check("coord: all modes run, virtual paths stay paired", ok_all)


def test_fear_debt_sane():
    """Debt accumulates only in full/local/no_timing modes, is >= 0."""
    sim = mk("e1", 2, n_wp=6)
    out = CFCoordinator(sim, mode="full").run_episode(seed="debt-1")
    check("fear debt: nonnegative", all(d >= 0 for d in out["fear_debt"]),
          f"({[round(d, 2) for d in out['fear_debt']]})")
    sim2 = mk("e1", 2, n_wp=6)
    out2 = CFCoordinator(sim2, mode="independent").run_episode(seed="debt-1")
    check("fear debt: not computed in independent mode",
          all(d == 0 for d in out2["fear_debt"]))


def test_gini():
    check("gini: equal -> 0", abs(gini([3, 3, 3])) < 1e-12)
    check("gini: one-takes-all n=2 -> 0.5", abs(gini([0, 10]) - 0.5) < 1e-12)
    check("gini: zero total -> 0", gini([0, 0]) == 0.0)


def test_coordinator_determinism():
    """Full coordinator episode is deterministic (replay discipline)."""
    def run():
        sim = mk("e2", 2, n_wp=5)
        return CFCoordinator(sim, mode="full").run_episode(seed="cdet-1")
    a, b = run(), run()
    check("coord: bit-exact episode replay",
          a["resets_total"] == b["resets_total"]
          and a["events"] == b["events"]
          and a["fear_debt"] == b["fear_debt"])


if __name__ == "__main__":
    test_bit_exact_vs_multisim()
    test_snapshot_restore()
    test_rollout_no_leak()
    test_do_query_determinism()
    test_proact_accounting()
    test_slow_bounds()
    test_coordinator_prevents_event()
    test_modes_run()
    test_fear_debt_sane()
    test_gini()
    test_coordinator_determinism()
    print("\n%d failure(s)" % len(FAIL))
    sys.exit(1 if FAIL else 0)
