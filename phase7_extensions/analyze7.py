"""Tables for the revision experiments (whatever is finished).
Usage: python -m phase7_extensions.analyze7 > phase7_extensions/tables7.md
Statistics: paired differences per episode pooled (n = 250) are reported as
mean; significance is the seed-level paired t (5 seed means, df = 4), the
conservative unit adopted in phase5_robustness/seed_stats.py."""
import os, sys, glob
import numpy as np
from scipy import stats

H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
C = np.load(os.path.join(R, "eval2", "compare.npz"))
P3 = np.load(os.path.join(R, "phase3", "main.npz"))
M = np.load(os.path.join(R, "phase4_marl", "marl_v2.npz"))
IT = 3      # resets_total in compare-style rows


def blocks(d, e, n, arm):
    """(5, 50, F) from finished blocks, or None."""
    fs = [os.path.join(H, d, f"{e}_n{n}_{arm}_{s}.npz") for s in range(5)]
    if not all(os.path.exists(f) for f in fs):
        return None
    return np.stack([np.load(f)["rows"] for f in fs])


def tseed(a, b):
    """seed-level paired t of a-b (arrays (5,50)); returns diff, t, p."""
    d = (a - b).mean(1)
    t, p = stats.ttest_1samp(d, 0.0)
    return d.mean(), t, p


def star(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "ns"


def fmt(d, t, p):
    return f"{d:+.1f} (t={t:+.1f}, {star(p)})"


def sec_pred5():
    print("## A. Learned predictor on the five remaining conditions "
          "(resets/episode, all users; retention = (base-arm)/(base-oracle))\n")
    print("| cond | base | indep (oracle) | oracle coord. | ghost-oracle | "
          "Phi only | Phi+res | GRU | ret. go/phi/res/gru | res-base | "
          "res-indep | res-gru | note |")
    print("|" + "---|" * 13)
    rows = [(e, n, "new") for (e, n) in
            [("e1", 2), ("e3", 2), ("e3", 6), ("e4", 2), ("e5", 2)]] + \
           [(e, n, "phase 3") for (e, n) in
            [("e2", 2), ("e2", 3), ("e3", 4), ("e3", 8), ("e5b", 2)]]
    for e, n, tag in rows:
        k = f"{e}_n{n}"
        b, c, ind = (C[f"{k}_{a}"][..., IT] for a in ("base", "cfc", "indep"))
        arms = {}
        for a in ("go", "phi", "res", "gru"):
            if tag == "new":
                x = blocks("blocks_pred5", e, n, a)
                arms[a] = None if x is None else x[..., IT]
                if x is not None:
                    assert np.array_equal(x[..., 6], C[f"{k}_base"][..., 6])
            else:
                arms[a] = P3[f"{k}_{a}"][..., IT]
        if any(v is None for v in arms.values()):
            print(f"| {e} n{n} | (running) |"); continue
        ret = "/".join(f"{100*(b.mean()-arms[a].mean())/(b.mean()-c.mean()):.0f}"
                       for a in ("go", "phi", "res", "gru"))
        note = tag + ("; e3 model trained on n4+n8" if tag == "new"
                      and e == "e3" else "")
        print(f"| {e} n{n} | {b.mean():.1f} | {ind.mean():.1f} | "
              f"{c.mean():.1f} | " + " | ".join(
                  f"{arms[a].mean():.1f}" for a in ("go", "phi", "res", "gru"))
              + f" | {ret}% | {fmt(*tseed(arms['res'], b))} | "
              f"{fmt(*tseed(arms['res'], ind))} | "
              f"{fmt(*tseed(arms['res'], arms['gru']))} | {note} |")
    print()


def marl_mean(k):
    return np.mean([M[f"{k}_marl{j}"][..., 2] for j in range(3)], axis=0)


def sec_dir():
    print("## D. Reset-direction policies in the MARR action space "
          "(resets/episode)\n")
    print("| cond | fixed resetter (base) | learned resetter (RL, 3 policies)"
          " | distilled (imitation of lookahead) | lookahead 3 s | "
          "lookahead 6 s | coordinator (oracle) | RL/base | distilled/base |"
          " la6/base | coord/base | la6-base | la6-coord |")
    print("|" + "---|" * 13)
    dis = None
    if os.path.exists(os.path.join(H, "distill.npz")):
        dis = np.load(os.path.join(H, "distill.npz"))
    for e, n in [("e1", 2), ("e2", 2), ("e2", 3), ("e3", 2), ("e3", 4),
                 ("e3", 6), ("e3", 8), ("e4", 2), ("e5", 2), ("e5b", 2)]:
        k = f"{e}_n{n}"
        b, c = C[f"{k}_base"][..., IT], C[f"{k}_cfc"][..., IT]
        ml = marl_mean(k)
        la = {a: blocks("blocks_dironly", e, n, a) for a in ("la3", "la6")}
        il = dis[f"{k}_il"][..., 2] if dis is not None else None
        f1 = lambda x: "..." if x is None else f"{x.mean():.1f}"
        r = lambda x: "..." if x is None else f"{x.mean()/b.mean():.2f}"
        l3 = None if la["la3"] is None else la["la3"][..., IT]
        l6 = None if la["la6"] is None else la["la6"][..., IT]
        print(f"| {e} n{n} | {b.mean():.1f} | {ml.mean():.1f} | {f1(il)} | "
              f"{f1(l3)} | {f1(l6)} | {c.mean():.1f} | {r(ml)} | {r(il)} | "
              f"{r(l6)} | {r(c)} | "
              + ("..." if l6 is None else fmt(*tseed(l6, b))) + " | "
              + ("..." if l6 is None else fmt(*tseed(l6, c))) + " |")
    print()


def sec_limit():
    f = os.path.join(H, "limit.npz")
    print("## C. Limits on repeated resets (oracle coordinator)\n")
    if not os.path.exists(f):
        print("(running)\n"); return
    d = np.load(f); F = list(d["fields"]); ix = F.index
    arms = ["base", "cfc", "cool5", "cool10", "cool20", "cap2", "cap4"]
    for metric, title in [("resets_total", "resets/episode"),
                          ("gini_resets", "Gini of per-user resets"),
                          ("max_user_resets", "resets of the most-reset user"),
                          ("repeat5", "resets within 5 s of the same user's previous reset, per episode"),
                          ("resets_proact", "commanded resets/episode")]:
        print(f"**{title}** (in brackets: seed-level test against the "
              "unlimited coordinator)\n")
        print("| cond | " + " | ".join(arms) + " |")
        print("|" + "---|" * (len(arms) + 1))
        for key in sorted({k.rsplit("_", 1)[0] for k in d.files
                           if k.endswith("_cfc") and not k.startswith("pu_")}):
            ref = d[f"{key}_cfc"][..., ix(metric)]
            cells = []
            for a in arms:
                x = d[f"{key}_{a}"][..., ix(metric)]
                s = f"{x.mean():.3f}" if metric == "gini_resets" \
                    else f"{x.mean():.1f}"
                if a != "cfc":
                    _, t, p = tseed(x, ref)
                    s += f" ({star(p)})"
                cells.append(s)
            print(f"| {key} | " + " | ".join(cells) + " |")
        print()


def sec_delay():
    f = os.path.join(H, "delay.npz")
    print("## B. Delay between selecting and applying an intervention\n")
    if not os.path.exists(f):
        print("(running)\n"); return
    d = np.load(f); F = list(d["fields"])
    print("Oracle coordinator: resets/episode and share of the zero-delay "
          "gain over the fixed resetter that is kept.\n")
    hdr = ["base", "0 ms"] + [f"{p} {ms} ms" for p in ("late", "aware")
                              for ms in (100, 200, 300, 500)]
    print("| cond | " + " | ".join(hdr) + " |")
    print("|" + "---|" * (len(hdr) + 1))
    for e, n in [("e2", 3), ("e3", 4), ("e3", 8), ("e5b", 2)]:
        k = f"{e}_n{n}"
        b, c = C[f"{k}_base"][..., IT], C[f"{k}_cfc"][..., IT]
        cells = [f"{b.mean():.1f}", f"{c.mean():.1f}"]
        for p in ("late", "aware"):
            for ms in (100, 200, 300, 500):
                x = d[f"{k}_{p}{ms}"][..., IT]
                _, t, pv = tseed(x, b)
                cells.append(f"{x.mean():.1f} / "
                             f"{100*(b.mean()-x.mean())/(b.mean()-c.mean()):.0f}%"
                             f" ({star(pv)} vs base)")
        print(f"| {k} | " + " | ".join(cells) + " |")
    print("\nLearned predictor (Phi+residual): resets/episode.\n")
    print("| cond | base | 0 ms | aware 200 | aware 500 | late 200 | "
          "late 500 |")
    print("|---|---|---|---|---|---|---|")
    for e, n in [("e2", 3), ("e3", 4), ("e3", 8), ("e5b", 2)]:
        k = f"{e}_n{n}"
        b, r0 = C[f"{k}_base"][..., IT], P3[f"{k}_res"][..., IT]
        cells = [f"{b.mean():.1f}", f"{r0.mean():.1f}"]
        for a in ("resaware200", "resaware500", "reslate200", "reslate500"):
            x = d[f"{k}_{a}"][..., IT]
            _, t, pv = tseed(x, b)
            cells.append(f"{x.mean():.1f} / "
                         f"{100*(b.mean()-x.mean())/(b.mean()-r0.mean()):.0f}%"
                         f" ({star(pv)} vs base)")
        print(f"| {k} | " + " | ".join(cells) + " |")
    print()


if __name__ == "__main__":
    print("# Revision experiments -- tables\n")
    sec_pred5(); sec_dir(); sec_limit(); sec_delay()
