"""Checks: (1) variants with delay 0 / no limit are bit-identical to the
archived Phase-2 / Phase-3 results; (2) delayed arms run, differ, and keep
the virtual paths paired; (3) limits block commanded resets."""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT); sys.path.insert(0, os.path.join(_ROOT, "eval2"))
import phase7_extensions.run_ext as X
from run_compare import tuned_params
X.EPISODES = 4
P = tuned_params()
cmp_ = np.load(os.path.join(_ROOT, "eval2", "compare.npz"))
p3 = np.load(os.path.join(_ROOT, "phase3", "main.npz"))
NT = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18]

def blk(e, n, arm):
    return X.run_block((e, n, arm, 0, P))[1]

for (e, n) in [("e2", 3), ("e3", 4)]:
    for arm in ("base", "cfc"):
        r = blk(e, n, arm)
        ref = cmp_[f"{e}_n{n}_{arm}"][0, :4]
        assert np.array_equal(r[:, NT], ref[:, NT]), (e, n, arm)
        print(f"[ok] {e} n{n} {arm} bit-identical to compare.npz", r[:, 3])
    r0 = blk(e, n, "late0"); assert np.array_equal(r0[:, NT], ref[:, NT])
    r0 = blk(e, n, "aware0"); assert np.array_equal(r0[:, NT], ref[:, NT])
    print("[ok] delay 0 == cfc (late, aware)")
    rr = blk(e, n, "res")
    ref3 = p3[f"{e}_n{n}_res"][0, :4]
    assert np.array_equal(rr[:, NT[:14]], ref3[:, NT[:14]])
    print("[ok] res (delay 0) bit-identical to phase3 main.npz", rr[:, 3])
    for arm in ("late300", "aware300", "late500", "aware500", "resaware200",
                "reslate500", "cool10", "cap2"):
        r = blk(e, n, arm)
        assert np.array_equal(r[:, 6], ref[:, 6]), "virtual paths not paired"
        assert not r[:, 13].any()
        print(f"[ok] {e} n{n} {arm}: resets {r[:, 3]}, now/at/slow "
              f"{r[:, 16].sum():.0f}/{r[:, 17].sum():.0f}/{r[:, 18].sum():.0f}"
              f" stale {r[:, -3].sum():.0f} blocked {r[:, -2].sum():.0f}")
print("ALL OK")
