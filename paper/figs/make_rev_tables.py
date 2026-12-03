"""Revision tables (IEEE VR 2027 conditional accept), generated from saved
results -- do not edit the .tex outputs by hand.
  rev_pred10.tex : learned predictors behind the coordinator, all ten
                   conditions (phase3/main.npz + phase7_extensions/pred5.npz)
  rev_limit.tex  : burden cap on early resets (phase7_extensions/limit.npz)
Run: python paper/figs/make_rev_tables.py
"""
import os
import numpy as np
from scipy import stats

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = np.load(os.path.join(R, "eval2", "compare.npz"))
P3 = np.load(os.path.join(R, "phase3", "main.npz"))
P5 = np.load(os.path.join(R, "phase7_extensions", "pred5.npz"))
LIM = np.load(os.path.join(R, "phase7_extensions", "limit.npz"))
ENVS = [("e1", 2), ("e2", 2), ("e2", 3), ("e3", 2), ("e3", 4), ("e3", 6),
        ("e3", 8), ("e4", 2), ("e5", 2), ("e5b", 2)]
NAME = {"e1": "E1", "e2": "E2", "e3": "E3", "e4": "E4", "e5": "E5",
        "e5b": "E5b"}


def p_seed(a, b):
    return stats.ttest_1samp((a - b).mean(1), 0.0).pvalue


def sig(p):
    return "" if p < 0.05 else "$^{\\dagger}$"


def pred10():
    L = ["\\begin{tabular}{@{}l r rrr r c@{}}", "\\toprule",
         " & Reactive & \\multicolumn{3}{c}{Coordinator with predictor} "
         "& Coordinator, & Gain kept (\\%)\\\\",
         "\\cmidrule(lr){3-5}",
         "Condition & baseline & Structure & Structure & Black-box "
         "& exact & S / S+R / B\\\\",
         " & & only & + residual & GRU & futures & \\\\", "\\midrule"]
    for e, n in ENVS:
        k = f"{e}_n{n}"
        src = P3 if k + "_res" in P3.files else P5
        b, c = C[k + "_base"][..., 3], C[k + "_cfc"][..., 3]
        arms = [src[f"{k}_{a}"][..., 3] for a in ("phi", "res", "gru")]
        cells = [f"{x.mean():.1f}{sig(p_seed(x, b))}" for x in arms]
        ret = " / ".join(f"{100*(b.mean()-x.mean())/(b.mean()-c.mean()):.0f}"
                         for x in arms)
        L.append(f"{NAME[e]}, {n} users & {b.mean():.1f} & "
                 + " & ".join(cells) + f" & {c.mean():.1f} & {ret}\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(R, "paper", "rev_pred10.tex"), "w").write(
        "\n".join(L) + "\n")
    print("\n".join(L))


def limit():
    F = list(LIM["fields"]); ig, it = F.index("gini_resets"), F.index("resets_total")
    L = ["\\begin{tabular}{@{}l rrr rrr@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{Gini of per-user resets} & "
         "\\multicolumn{3}{c}{Resets per episode}\\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "Condition & Reactive & Coord. & Coord.+cap & Reactive & Coord. "
         "& Coord.+cap\\\\", "\\midrule"]
    for e, n in [("e1", 2), ("e2", 3), ("e3", 4), ("e3", 6), ("e3", 8),
                 ("e4", 2)]:
        k = f"{e}_n{n}"
        g = [LIM[f"{k}_{a}"][..., ig] for a in ("base", "cfc", "cap2")]
        r = [LIM[f"{k}_{a}"][..., it] for a in ("base", "cfc", "cap2")]
        sg = "$^{\\ddagger}$" if p_seed(g[2], g[1]) < 0.05 else ""
        sr = "$^{\\ddagger}$" if p_seed(r[2], r[1]) < 0.05 else ""
        L.append(f"{NAME[e]}, {n} users & {g[0].mean():.3f} & "
                 f"{g[1].mean():.3f} & {g[2].mean():.3f}{sg} & "
                 f"{r[0].mean():.1f} & {r[1].mean():.1f} & "
                 f"{r[2].mean():.1f}{sr}\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(R, "paper", "rev_limit.tex"), "w").write(
        "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    pred10(); limit()


# ---- added after the equal-predictor and latency runs finished ------------
def indep_same_pred():
    """rev_indep.tex: coordinator vs independent prediction, same predictor."""
    I = np.load(os.path.join(R, "phase7_extensions", "indep.npz"))
    st = lambda p: ("$^{***}$" if p < .001 else "$^{**}$" if p < .01
                    else "$^{*}$" if p < .05 else "$^{ns}$")
    L = ["\\begin{tabular}{@{}l rrr rrr@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{Learned predictor (both)} & "
         "\\multicolumn{3}{c}{Exact futures (both)}\\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "Condition & Indep. & Coord. & $\\Delta$ & Indep. & Coord. & "
         "$\\Delta$\\\\", "\\midrule"]
    for e, n in ENVS:
        k = f"{e}_n{n}"
        src = P3 if k + "_res" in P3.files else P5
        ir, cr = I[k + "_indres"][..., 3], src[k + "_res"][..., 3]
        io, co = C[k + "_indep"][..., 3], C[k + "_cfc"][..., 3]
        L.append(f"{NAME[e]}, {n} users & {ir.mean():.1f} & {cr.mean():.1f} "
                 f"& ${cr.mean()-ir.mean():+.1f}$"
                 f"{st(p_seed(cr, ir))} & {io.mean():.1f} & {co.mean():.1f} "
                 f"& ${co.mean()-io.mean():+.1f}${st(p_seed(co, io))}\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(R, "paper", "rev_indep.tex"), "w").write(
        "\n".join(L) + "\n")
    print("\n".join(L))


def delay():
    """rev_delay.tex: actuation delay, share of the zero-delay reduction kept."""
    D = np.load(os.path.join(R, "phase7_extensions", "delay.npz"))
    L = ["\\begin{tabular}{@{}l r rr rr r rr@{}}", "\\toprule",
         " & & \\multicolumn{4}{c}{Exact futures} & "
         "\\multicolumn{3}{c}{Learned predictor}\\\\",
         "\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}",
         " & & \\multicolumn{2}{c}{delay included} & "
         "\\multicolumn{2}{c}{delay ignored} & & "
         "\\multicolumn{2}{c}{delay included}\\\\",
         "Condition & 0 & 200 & 500 & 200 & 500 & 0 & 200 & 500\\\\",
         "\\midrule"]
    for e, n in [("e2", 3), ("e3", 4), ("e3", 8), ("e5b", 2)]:
        k = f"{e}_n{n}"
        b, c, r0 = (C[k + "_base"][..., 3], C[k + "_cfc"][..., 3],
                    P3[k + "_res"][..., 3])
        f = lambda a, ref: (f"{D[k+'_'+a][...,3].mean():.1f} "
                            f"({100*(b.mean()-D[k+'_'+a][...,3].mean())/(b.mean()-ref.mean()):.0f})")
        L.append(f"{NAME[e]}, {n} users & {c.mean():.1f} & "
                 + " & ".join(f(a, c) for a in ("aware200", "aware500",
                                                 "late200", "late500"))
                 + f" & {r0.mean():.1f} & "
                 + " & ".join(f(a, r0) for a in ("resaware200", "resaware500"))
                 + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(R, "paper", "rev_delay.tex"), "w").write(
        "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    indep_same_pred(); delay()
