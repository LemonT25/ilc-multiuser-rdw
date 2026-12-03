"""Single-source window features for the multi-user predictors.

Layout mirrors phase2a exactly (same dims -> same TrajNet architecture):
  hist (20, 6)  anchor-frame past 2 s @ 10 Hz: [x, y, sin dpsi, cos dpsi,
                dx, dy] per step
  ctx  (7,)     [x/half, y/half, sin h, cos h, slow_frac, sin d, cos d]
                where d = APF steer-direction bearing relative to heading
                (the multi-user analogue of phase2a's steer-target bearing)
                and slow_frac = remaining coordinator g_T-cap frames / 150
                (the "currently applied gain" input -- phase2a's alpha slot)
  fut  (30, 2)  anchor-frame future 3 s @ 10 Hz (training target)
  phi  (30, 2)  anchor-frame joint-Phi rollout (PhiResidual input)

Both the offline dataset builder (gen -> train) and the online deployment
path (predictors.py) call the SAME functions here; tests_p3 checks the two
paths produce identical features on a logged episode (no train/deploy skew).
"""
import math

import numpy as np

from murdw_sim.geometry import wrap_angle
from .phi_mu import (EnvSegs, apf_force_vec, phi_rollout_mu, _wrap,
                     EST_FRAMES, N_FUT, SUB)

H_PAST, H_FUT, STRIDE = 100, 150, 50
N_PAST = H_PAST // SUB                     # 20
HORIZON_FRAMES = float(H_FUT)


def to_anchor(pts, anchor):
    """Room-frame points (..., 2) -> anchor frame. anchor: (..., 3) pose."""
    dx = pts[..., 0] - anchor[..., None, 0]
    dy = pts[..., 1] - anchor[..., None, 1]
    c = np.cos(anchor[..., 2])[..., None]
    s = np.sin(anchor[..., 2])[..., None]
    return np.stack([c * dx + s * dy, -s * dx + c * dy], axis=-1)


def room_frame(pred, anchor):
    """Anchor-frame predictions (..., T, 2) -> room frame."""
    c = np.cos(anchor[..., 2])[..., None]
    s = np.sin(anchor[..., 2])[..., None]
    x = c * pred[..., 0] - s * pred[..., 1] + anchor[..., None, 0]
    y = s * pred[..., 0] + c * pred[..., 1] + anchor[..., None, 1]
    return np.stack([x, y], axis=-1)


def hist_feats(poses, anchor):
    """poses: (..., 21, 3) past poses @10 Hz (oldest..anchor, anchor last);
    anchor: (..., 3). Returns (..., 20, 6)."""
    rel = to_anchor(poses[..., :2], anchor)                # (..., 21, 2)
    dpsi = _wrap(poses[..., 2] - anchor[..., None, 2])     # (..., 21)
    step = np.diff(rel, axis=-2)                           # (..., 20, 2)
    return np.concatenate([rel[..., 1:, :],
                           np.sin(dpsi[..., 1:, None]),
                           np.cos(dpsi[..., 1:, None]), step], axis=-1)


def steer_delta(es, x, y, h, others):
    """APF steer bearing relative to heading at one pose (scalar).
    others: list/array of other-user positions. 0.0 when the field is zero
    (matches redirect no-op)."""
    xa = np.array([x]); ya = np.array([y])
    fx, fy = apf_force_vec(es, xa, ya)
    if len(others):
        from murdw_sim.controllers import APF
        o = np.asarray(others, dtype=np.float64)
        dx = x - o[:, 0]; dy = y - o[:, 1]
        d = np.hypot(dx, dy)
        keep = ~((dx == 0.0) & (dy == 0.0))
        dc = np.maximum(d, APF.D_MIN)
        w = np.where(keep, APF.K_USER / (dc * dc * dc), 0.0)
        fx = fx + (w * dx).sum(); fy = fy + (w * dy).sum()
    fx, fy = float(fx), float(fy)
    if fx == 0.0 and fy == 0.0:
        return 0.0
    return wrap_angle(math.atan2(fy, fx) - h)


def ctx_feats(anchor, half, slow_frac, delta):
    """anchor: (3,) pose. Returns (7,)."""
    return np.array([anchor[0] / half, anchor[1] / half,
                     math.sin(anchor[2]), math.cos(anchor[2]), slow_frac,
                     math.sin(delta), math.cos(delta)], dtype=np.float64)


# ---------------------------------------------------------------------------
# Offline dataset builder. Episode log format (gen_data_mu):
#   log: (frames, n, 7) float64 = x, y, h, d_v, dth_v, reset_flag, slow_rem
# rows are the state AFTER the frame (gen_data convention).
# ---------------------------------------------------------------------------
def episode_windows(log, env, es=None):
    """All (user, anchor) windows of one episode. Returns dict of arrays."""
    if es is None:
        es = EnvSegs(env)
    L, n, _ = log.shape
    half = env.half
    ks = np.arange(H_PAST, L - H_FUT, STRIDE)
    if not len(ks):
        return None
    hists, ctxs, futs, phis, cvs, hcl, fcl, users, kk = \
        [], [], [], [], [], [], [], [], []
    sub_idx = np.arange(-H_PAST, 1, SUB)
    fut_idx = np.arange(SUB, H_FUT + 1, SUB)
    creset = np.concatenate([np.zeros((1, n)),
                             np.cumsum(log[:, :, 5], axis=0)])
    for k in ks:
        pos_k = log[k, :, 0:2]
        heads_k = log[k, :, 2]
        v_hat = log[k - EST_FRAMES + 1:k + 1, :, 3].sum(axis=0) / (EST_FRAMES * 0.02)
        w_hat = log[k - EST_FRAMES + 1:k + 1, :, 4].sum(axis=0) / (EST_FRAMES * 0.02)
        slow_rem = log[k, :, 6]
        phi_room = phi_rollout_mu(es, pos_k, heads_k, v_hat, w_hat, slow_rem)
        # physical-rate CV anchor (phase2a's zero-learning reference)
        seg = log[k - EST_FRAMES:k + 1, :, 0:2]           # (26, n, 2)
        v_p = np.hypot(*np.diff(seg, axis=0).transpose(2, 0, 1)
                       ).sum(axis=0) / (EST_FRAMES * 0.02)
        t_fut = 0.1 * np.arange(1, N_FUT + 1)
        for i in range(n):
            anchor = log[k, i, 0:3]
            poses = log[k + sub_idx, i, 0:3]              # (21, 3)
            fut_room = log[k + fut_idx, i, 0:2]           # (30, 2)
            cvs.append(np.stack([v_p[i] * t_fut, np.zeros(N_FUT)], axis=-1))
            others = [tuple(pos_k[j]) for j in range(n) if j != i]
            delta = steer_delta(es, anchor[0], anchor[1], anchor[2], others)
            hists.append(hist_feats(poses, anchor))
            ctxs.append(ctx_feats(anchor, half, slow_rem[i] / HORIZON_FRAMES,
                                  delta))
            futs.append(to_anchor(fut_room, anchor))
            phis.append(to_anchor(phi_room[i], anchor))
            hcl.append((creset[k + 1, i] - creset[k - H_PAST + 1, i]) == 0)
            fcl.append((creset[k + H_FUT + 1, i] - creset[k + 1, i]) == 0)
            users.append(i)
            kk.append(k)
    return {"hist": np.asarray(hists, np.float32),
            "ctx": np.asarray(ctxs, np.float32),
            "fut": np.asarray(futs, np.float32),
            "phi": np.asarray(phis, np.float32),
            "cv": np.asarray(cvs, np.float32),
            "hist_clean": np.asarray(hcl, bool),
            "fut_clean": np.asarray(fcl, bool),
            "user": np.asarray(users, np.int32),
            "k": np.asarray(kk, np.int32)}
