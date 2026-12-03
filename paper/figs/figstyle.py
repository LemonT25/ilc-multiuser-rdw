"""Shared style/loaders for all Paper-2 figures (IEEE VR 2027, VGTC
conference format; Times body font -> TeX Gyre Termes in figures).

Palette: Okabe & Ito (2008) colourblind-safe set, fixed identity per arm
across every figure; every multi-series plot also separates series by
marker or hatch (identity never rides on colour alone).

All numbers are read from the frozen result archives:
  eval/baselines.npz        Phase-1 baseline grid (MARR protocol)
  eval/fear_scenarios.npz   FeAR-RDW metric validation scenarios
  eval2/compare.npz         base / indep / cfc comparison (paired)
  eval2/ablations.npz       coordinator ablations

Usage: imported by the fig_*.py scripts in this directory. Run from the
repo root, e.g.
  nice -n 10 python paper/figs/fig_coord_density.py
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(FIG_DIR))
EVAL1 = os.path.join(REPO, "eval")
EVAL2 = os.path.join(REPO, "eval2")

# ---- geometry of the VGTC conference template ----
COLW = 3.34   # \columnwidth in inches
TEXTW = 7.0   # \textwidth in inches

# ---- fixed arm identities (colour + marker), Okabe-Ito ----
C = {
    "base":      "#555555",   # strongest per-env reactive baseline
    "indep":     "#E69F00",   # independent predictive reset (no coordination)
    "cfc":       "#0072B2",   # ILC (ours)
    "no_fear":   "#CC79A7",   # ablation: no responsibility term
    "local":     "#D55E00",   # ablation: no ordering (local decisions)
    "no_timing": "#56B4E9",   # ablation: no timing (event-frame only)
    "naive":     "#000000",   # ablation: naive single-rollout trigger
    # resetter identities (motivation figure)
    "r2c":       "#D55E00",
    "r2g":       "#009E73",
    # per-user trajectory colours (qualitative figure)
    "u0": "#0072B2", "u1": "#E69F00", "u2": "#009E73",
}
M = {"base": "s", "indep": "^", "cfc": "o", "no_fear": "D", "local": "v",
     "no_timing": "<", "naive": "x", "r2c": "s", "r2g": "o"}

ARM_LABEL = {"base": "reactive baseline", "indep": "independent predictive",
             "cfc": "ILC", "no_fear": "no responsibility",
             "local": "no ordering", "no_timing": "no timing",
             "naive": "naive rollout"}

ENV_N = [("e1", 2), ("e2", 2), ("e2", 3), ("e3", 2), ("e3", 4), ("e3", 6),
         ("e3", 8), ("e4", 2), ("e5", 2), ("e5b", 2)]
COND_LABEL = {("e1", 2): "E1\n2", ("e2", 2): "E2\n2",
              ("e2", 3): "E2\n3", ("e3", 2): "E3\n2", ("e3", 4): "E3\n4",
              ("e3", 6): "E3\n6", ("e3", 8): "E3\n8", ("e4", 2): "E4\n2",
              ("e5", 2): "E5\n2", ("e5b", 2): "E5b\n2"}

N_SEEDS = 5
N_EPS = 50


def setup(fontsize=8):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Times New Roman", "Times",
                       "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": fontsize,
        "axes.titlesize": fontsize,
        "axes.labelsize": fontsize,
        "xtick.labelsize": fontsize - 1,
        "ytick.labelsize": fontsize - 1,
        "legend.fontsize": fontsize - 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


class Rows:
    """Loader for eval2 npz archives (compare.npz / ablations.npz)."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        self.fields = list(d["fields"])
        self.d = d

    def rows(self, env, n, arm):
        """(seeds, eps, fields) -> (seeds*eps, fields)."""
        r = self.d[f"{env}_n{n}_{arm}"]
        return r.reshape(-1, r.shape[-1])

    def col(self, env, n, arm, key):
        return self.rows(env, n, arm)[:, self.fields.index(key)]

    def per_user(self, env, n, arm):
        """(seeds, eps, n, 2): per-user resets_total, fear_debt."""
        return self.d[f"pu_{env}_n{n}_{arm}"]


class Base:
    """Loader for eval/baselines.npz (fields fixed by run_baselines.py)."""

    FIELDS = None

    def __init__(self, path):
        self.d = np.load(path, allow_pickle=True)
        if "fields" in self.d.files:
            self.FIELDS = list(self.d["fields"])

    def rows(self, env, n, resetter, steering):
        r = self.d[f"{env}_n{n}_{resetter}_{steering}"]
        return r.reshape(-1, r.shape[-1])

    def col(self, env, n, resetter, steering, key):
        return self.rows(env, n, resetter, steering)[
            :, self.FIELDS.index(key)]


def seed_mean_std(x, n_eps=N_EPS):
    """Mean and across-seed std of per-episode values."""
    g = np.asarray(x).reshape(-1, n_eps).mean(axis=1)
    return g.mean(), g.std(ddof=1)


def paired_t(a, b):
    """t statistic of paired difference a - b."""
    dif = np.asarray(a) - np.asarray(b)
    return dif.mean() / (dif.std(ddof=1) / np.sqrt(len(dif)) + 1e-12)


def compare():
    return Rows(os.path.join(EVAL2, "compare.npz"))


def ablations():
    return Rows(os.path.join(EVAL2, "ablations.npz"))


def baselines():
    return Base(os.path.join(EVAL1, "baselines.npz"))


def fear_scenarios():
    return np.load(os.path.join(EVAL1, "fear_scenarios.npz"),
                   allow_pickle=True)


def save(fig, name):
    out = os.path.join(FIG_DIR, name)
    fig.savefig(out)
    print("wrote", out)
