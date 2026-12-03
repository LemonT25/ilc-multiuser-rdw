"""Phase-4 analysis: MARL resetter vs base / indep / cfc (paired).

Loads eval2/compare.npz (Phase-2 arms) and phase4_marl/marl.npz (this
phase). All arms share episode seeds -> paired t-tests over the 250
episodes (5 seeds x 50) per condition; MARL has 3 policy seeds, reported as
mean +- sd across seeds with the per-seed paired-t range vs cfc and base.

Run: nice -n 10 python -m phase4_marl.analyze4
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_N = [("e1", 2), ("e2", 2), ("e2", 3), ("e3", 2), ("e3", 4), ("e3", 6),
         ("e3", 8), ("e4", 2), ("e5", 2), ("e5b", 2)]
# training distribution: e2 n2/n3, e3 n2/n3/n4 (APF steering)
IN_DIST = {("e2", 2), ("e2", 3), ("e3", 2), ("e3", 4)}
OOD_LAYOUT = {("e1", 2), ("e4", 2), ("e5", 2), ("e5b", 2)}
OOD_DENSITY = {("e3", 6), ("e3", 8)}


def paired_t(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    sd = d.std(ddof=1)
    if sd == 0:
        return 0.0
    return d.mean() / (sd / np.sqrt(n))


def main():
    cmp_npz = np.load(os.path.join(HERE, "..", "eval2", "compare.npz"),
                      allow_pickle=True)
    marl_npz = np.load(os.path.join(HERE, os.environ.get("MARL_NPZ",
                                                         "marl.npz")),
                       allow_pickle=True)
    cf = list(cmp_npz["fields"])
    mf = list(marl_npz["fields"])
    n_pol = sum(1 for k in marl_npz.files
                if k.startswith("e1_n2_marl"))

    def carr(env, n, arm, field):
        return cmp_npz[f"{env}_n{n}_{arm}"][:, :, cf.index(field)]

    def marr(env, n, pk, field):
        return marl_npz[f"{env}_n{n}_marl{pk}"][:, :, mf.index(field)]

    print(f"policy seeds: {n_pol}  runs: {marl_npz['runs']}  "
          f"ckpt: {marl_npz['ckpt']}")

    # ------------------------------------------------------------ main table
    print("\n## resets/ep (all users), mean +- seed sd; paired t vs cfc/base")
    hdr = ("| env | N | base | indep | cfc | marl (3 seeds) | "
           "d(marl-cfc) [t range] | d(marl-base) [t range] |")
    print(hdr)
    print("|" + "---|" * 8)
    rows_md = [hdr, "|" + "---|" * 8]
    summary = {}
    for env, n in ENV_N:
        cells = {}
        for arm in ("base", "indep", "cfc"):
            a = carr(env, n, arm, "resets_total")
            cells[arm] = (a.mean(), a.mean(axis=1).std(ddof=1))
        pol_means = [marr(env, n, pk, "resets_total").mean()
                     for pk in range(n_pol)]
        m_mean = float(np.mean(pol_means))
        m_sd = float(np.std(pol_means, ddof=1)) if n_pol > 1 else 0.0
        t_cfc, t_base, d_cfc, d_base = [], [], [], []
        for pk in range(n_pol):
            m = marr(env, n, pk, "resets_total").ravel()
            c = carr(env, n, "cfc", "resets_total").ravel()
            b = carr(env, n, "base", "resets_total").ravel()
            t_cfc.append(paired_t(m - c))
            t_base.append(paired_t(m - b))
            d_cfc.append((m - c).mean())
            d_base.append((m - b).mean())
        line = (f"| {env} | {n} | {cells['base'][0]:.1f}±{cells['base'][1]:.1f}"
                f" | {cells['indep'][0]:.1f} | {cells['cfc'][0]:.1f}±"
                f"{cells['cfc'][1]:.1f} | **{m_mean:.1f}±{m_sd:.1f}** "
                f"({', '.join(f'{p:.1f}' for p in pol_means)}) | "
                f"{np.mean(d_cfc):+.1f} [{min(t_cfc):+.1f},{max(t_cfc):+.1f}]"
                f" | {np.mean(d_base):+.1f} "
                f"[{min(t_base):+.1f},{max(t_base):+.1f}] |")
        print(line)
        rows_md.append(line)
        summary[(env, n)] = dict(base=cells["base"][0],
                                 cfc=cells["cfc"][0], marl=m_mean,
                                 t_cfc=t_cfc, t_base=t_base)

    # ---------------------------------------------------------- splits/mdbr
    print("\n## wall/user split, MDbR, guard-override rate (marl mean)")
    print("| env | N | marl w/u | base w/u | cfc w/u/p | MDbR base/cfc/marl "
          "| guard% | dec/ep |")
    print("|" + "---|" * 8)
    for env, n in ENV_N:
        mw = np.mean([marr(env, n, pk, "resets_wall").mean()
                      for pk in range(n_pol)])
        mu = np.mean([marr(env, n, pk, "resets_user").mean()
                      for pk in range(n_pol)])
        bw = carr(env, n, "base", "resets_wall").mean()
        bu = carr(env, n, "base", "resets_user").mean()
        cw = carr(env, n, "cfc", "resets_wall").mean()
        cu = carr(env, n, "cfc", "resets_user").mean()
        cp = carr(env, n, "cfc", "resets_proact").mean()
        mdb = carr(env, n, "base", "mdbr").mean()
        mdc = carr(env, n, "cfc", "mdbr").mean()
        mdm = np.mean([marr(env, n, pk, "mdbr").mean()
                       for pk in range(n_pol)])
        dec = np.mean([marr(env, n, pk, "n_decisions").mean()
                       for pk in range(n_pol)])
        gov = np.mean([marr(env, n, pk, "guard_overrides").mean()
                      for pk in range(n_pol)])
        print(f"| {env} | {n} | {mw:.0f}/{mu:.0f} | {bw:.0f}/{bu:.0f} | "
              f"{cw:.0f}/{cu:.0f}/{cp:.0f} | {mdb:.1f}/{mdc:.1f}/{mdm:.1f} |"
              f" {100 * gov / max(dec, 1):.0f}% | {dec:.0f} |")

    # ------------------------------------------------- generalization view
    print("\n## generalization: relative excess resets vs cfc "
          "(marl/cfc - 1, %)")
    for name, group in [("in-dist (e2 n2/3, e3 n2/4)", IN_DIST),
                        ("OOD density (e3 n6/n8)", OOD_DENSITY),
                        ("OOD layout (e1,e4,e5,e5b)", OOD_LAYOUT)]:
        rel = [100 * (summary[c]["marl"] / summary[c]["cfc"] - 1)
               for c in ENV_N if c in group]
        relb = [100 * (summary[c]["marl"] / summary[c]["base"] - 1)
                for c in ENV_N if c in group]
        print(f"  {name}: vs cfc {np.mean(rel):+.1f}% "
              f"(cells: {', '.join(f'{r:+.0f}' for r in rel)});  "
              f"vs base {np.mean(relb):+.1f}%")

    with open(os.path.join(HERE, "marl_table.md"), "w") as fh:
        fh.write("\n".join(rows_md) + "\n")
    print("\ntable -> phase4_marl/marl_table.md")


if __name__ == "__main__":
    main()
