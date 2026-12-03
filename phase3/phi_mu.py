"""Multi-user Phi structure: the known APF redirect map in closed form.

Paper-1 phase2a's Phi predictor inverted the S2CAlpha gain map and rolled it
forward under constant virtual motion. The multi-user simulator uses the APF
controller family (murdw_sim.controllers.APF + BaseController.redirect), so
the structural prior is re-derived here:

  1. Virtual-rate estimate: the RDW system APPLIES the gains each frame, so it
     knows the per-frame virtual motion (d_v, dth_v) by bookkeeping (phase2a
     recovered it by exact inversion instead; verified equivalent there up to
     float storage). v_hat / w_hat = sums over the last EST_FRAMES frames.
  2. Joint rollout: hold every user's virtual (v, w) constant and step ALL
     users through the known redirect map simultaneously; each user's APF
     steer direction sees the other users' *predicted* positions, so the
     mutual-repulsion coupling enters the prediction in closed form. The
     coordinator's slow intervention (g_T cap) also enters in closed form.
     No collision/reset handling: predicted wall crossings are exactly the
     warning signal the coordinator scores (phase2a convention).

The vectorized redirect (`apf_redirect_vec`) must match the scalar controller
(make_controller("apf").redirect) to float tolerance -- checked in
phase3/tests_p3.py, mirroring phase2a verify C.

Simultaneous- vs sequential-update note: the real sim updates users
sequentially within a frame (each sees fresher positions). The joint Phi
rollout updates simultaneously; the difference is O(one step of one user)
per frame and is part of the (honestly reported) structural approximation.
"""
import numpy as np

from murdw_sim.simulator import DT
from murdw_sim.controllers import (G_T_MAX, G_R_MIN, G_R_MAX, CURV_RADIUS,
                                   DAMP_ANGLE, ALIGN_EPS, APF)

EST_FRAMES = 25          # 0.5 s rate-estimation window (phase2a EST)
N_FUT, SUB = 30, 5       # 3 s @ 10 Hz


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class EnvSegs:
    """Precomputed segment arrays for vectorized apf_force."""

    def __init__(self, env):
        segs = np.asarray(env.segments, dtype=np.float64)  # (S, 5)
        self.ax, self.ay = segs[:, 0], segs[:, 1]
        self.bx, self.by = segs[:, 2], segs[:, 3]
        self.L = segs[:, 4]
        abx, aby = self.bx - self.ax, self.by - self.ay
        self.abx, self.aby = abx, aby
        self.den = np.maximum(abx * abx + aby * aby, 1e-12)
        self.env = env


def apf_force_vec(es, x, y, k_user=APF.K_USER, d_min=APF.D_MIN):
    """Vectorized murdw_sim.controllers.apf_force for n users at once.

    x, y: (n,) positions. Every user repels every other user. Returns
    fx, fy: (n,) total force (walls/obstacles + other users)."""
    # ---- static segments: (n, S)
    dxa = x[:, None] - es.ax[None, :]
    dya = y[:, None] - es.ay[None, :]
    t = (dxa * es.abx[None, :] + dya * es.aby[None, :]) / es.den[None, :]
    np.clip(t, 0.0, 1.0, out=t)
    px = es.ax[None, :] + t * es.abx[None, :]
    py = es.ay[None, :] + t * es.aby[None, :]
    dx = x[:, None] - px
    dy = y[:, None] - py
    d = np.hypot(dx, dy)
    zero = (dx == 0.0) & (dy == 0.0)          # scalar code: skip (d<d_min too)
    dc = np.maximum(d, d_min)
    w = np.where(zero, 0.0, es.L[None, :] / (dc * dc))
    fx = (w * dx).sum(axis=1)
    fy = (w * dy).sum(axis=1)
    # ---- other users: (n, n)
    n = len(x)
    if n > 1:
        ux = x[:, None] - x[None, :]
        uy = y[:, None] - y[None, :]
        du = np.hypot(ux, uy)
        self_or_zero = np.eye(n, dtype=bool) | ((ux == 0.0) & (uy == 0.0))
        duc = np.maximum(du, d_min)
        wu = np.where(self_or_zero, 0.0, k_user / (duc * duc * duc))
        fx = fx + (wu * ux).sum(axis=1)
        fy = fy + (wu * uy).sum(axis=1)
    return fx, fy


def apf_redirect_vec(es, x, y, h, d_v, dth_v, slow, others_xy=None):
    """Vectorized BaseController.redirect with APF steer_dir, + slow cap.

    x, y, h: (n,) physical pose; d_v, dth_v: (n,) virtual step; slow: (n,)
    bool, coordinator g_T cap active. others_xy: optional (n, m, 2) extra
    repulsor positions per user (unused in the joint rollout, where the
    inter-user term of apf_force_vec covers it).
    Returns d_p, dth_p (n,)."""
    fx, fy = apf_force_vec(es, x, y)
    if others_xy is not None:
        ox = x[:, None] - others_xy[..., 0]
        oy = y[:, None] - others_xy[..., 1]
        do = np.hypot(ox, oy)
        zz = (ox == 0.0) & (oy == 0.0)
        doc = np.maximum(do, APF.D_MIN)
        wo = np.where(zz, 0.0, APF.K_USER / (doc * doc * doc))
        fx = fx + (wo * ox).sum(axis=1)
        fy = fy + (wo * oy).sum(axis=1)
    none_force = (fx == 0.0) & (fy == 0.0)
    delta = _wrap(np.arctan2(fy, fx) - h)
    off = none_force | (np.abs(delta) < ALIGN_EPS)
    damp = np.minimum(1.0, np.abs(delta) / DAMP_ANGLE)
    g_t = np.where(np.cos(delta) < 0.0, G_T_MAX, 1.0)
    d_p = d_v / g_t
    rho = np.where((dth_v > 0.0) == (delta > 0.0),
                   1.0 / G_R_MIN - 1.0, 1.0 / G_R_MAX - 1.0)
    inj_rot = np.where(np.abs(dth_v) > 1e-9, dth_v * rho, 0.0)
    inj_curv = np.where(d_p > 0.0, np.sign(delta) * d_p / CURV_RADIUS, 0.0)
    inj = np.where(np.abs(inj_rot) >= np.abs(inj_curv), inj_rot, inj_curv)
    d_p = np.where(off, d_v, d_p)
    dth_p = np.where(off, dth_v, dth_v + damp * inj)
    # coordinator slow intervention: same clamp as stepsim
    # (if slow and d_p > 0: d_p = min(d_p, d_v / G_T_MAX))
    d_p = np.where(slow & (d_p > 0.0), np.minimum(d_p, d_v / G_T_MAX), d_p)
    return d_p, dth_p


def phi_rollout_mu(es, pos, heads, v_v, w_v, slow_rem, active=None,
                   n_steps=N_FUT * SUB, dt=DT, sub=SUB):
    """Joint multi-user Phi rollout.

    pos: (n, 2), heads: (n,), v_v/w_v: (n,) virtual rates [m/s, rad/s],
    slow_rem: (n,) frames of remaining g_T cap, active: (n,) bool (done users
    stand still). Returns (n, n_steps//sub, 2) room-frame future positions
    at 10 Hz.
    """
    pos = np.asarray(pos, dtype=np.float64)
    x, y = pos[:, 0].copy(), pos[:, 1].copy()
    h = np.asarray(heads, dtype=np.float64).copy()
    act = (np.ones(len(x), dtype=bool) if active is None
           else np.asarray(active, dtype=bool))
    d_v = np.where(act, np.asarray(v_v, dtype=np.float64) * dt, 0.0)
    dth_v = np.where(act, np.asarray(w_v, dtype=np.float64) * dt, 0.0)
    slow_rem = np.asarray(slow_rem, dtype=np.float64).copy()
    out = np.empty((len(x), n_steps // sub, 2))
    for t in range(n_steps):
        d_p, dth_p = apf_redirect_vec(es, x, y, h, d_v, dth_v, slow_rem > 0)
        h = _wrap(h + dth_p)
        x = x + d_p * np.cos(h)
        y = y + d_p * np.sin(h)
        slow_rem -= 1.0
        if (t + 1) % sub == 0:
            j = (t + 1) // sub - 1
            out[:, j, 0] = x
            out[:, j, 1] = y
    return out


def est_rates(mlog_tail):
    """Virtual-rate estimate from the last frames' logged (d_v, dth_v).

    mlog_tail: (k, n, 2) with k <= EST_FRAMES most recent frames.
    Returns v_hat, w_hat: (n,). Falls back to zeros with no history."""
    if len(mlog_tail) == 0:
        n = 0
        return np.zeros(0), np.zeros(0)
    m = np.asarray(mlog_tail, dtype=np.float64)
    T = m.shape[0] * DT
    return m[:, :, 0].sum(axis=0) / T, m[:, :, 1].sum(axis=0) / T
