"""OthersPredictor implementations for the coordinator's do() seam.

Every predictor returns, once per decision cycle, a room-frame trajectory
(31 points @10 Hz, [0] = current position) plus a mean speed for every
active user. All are deterministic given the sim state (+ episode/frame for
the seeded noise arm) -- the counterfactual replay discipline.

  GhostOracle   -- exact NO-RESET future: real walker + controller dynamics
                   (true rng streams, snapshot/restored) with reset handling
                   suppressed. This is the predictor CONTRACT at zero error:
                   phase2a predictors are trained on reset-free futures and a
                   predicted wall crossing is exactly the warning signal the
                   ghost machinery scores. (Rolling the full reset machinery
                   instead would hide every event from the coordinator --
                   found the hard way, see tests_p3 H.) The gap between the
                   Phase-2 oracle coordinator and this arm is the cost of the
                   one-shot-prediction contract itself, reported separately.
  NoisyOracle   -- GhostOracle + seeded random-walk noise with RMS position
                   error sigma at the 3 s horizon (prediction-quality budget
                   axis).
  PhiPred       -- pure structure: joint closed-form APF rollout under
                   constant virtual rates (zero learning).
  PhiResPred    -- Phi + learned residual (TrajNet use_phi=True).
  GRUPred       -- blackbox GRU (TrajNet use_phi=False), F-RDW style.
"""
import math
import zlib

import numpy as np

from .phi_mu import EnvSegs, phi_rollout_mu, est_rates, EST_FRAMES, N_FUT
from . import features as FT


def pose_hist_10hz(sim, i):
    """(21, 3) poses of user i at 10 Hz over the past 2 s (padded at episode
    start with the earliest available pose). Requires record=True."""
    steps = sim.steps
    out = np.empty((21, 3))
    for kk, f in enumerate(range(steps - FT.H_PAST, steps + 1, 5)):
        idx = f - 1
        if idx < 0:
            if sim.traj:
                x, y = sim.traj[0][i]
                h = sim.traj_heads[0][i]
            else:
                x, y = sim.pos[i]
                h = sim.heads[i]
        else:
            x, y = sim.traj[idx][i]
            h = sim.traj_heads[idx][i]
        out[kk] = (x, y, h)
    return out


class BasePredictor:
    name = "base"

    def begin_episode(self, sim, seed):
        self.es = EnvSegs(sim.env)
        self.seed = str(seed)

    @staticmethod
    def _with_current(sim, fut, active):
        """fut: (m, 30, 2) for active users -> trajs/speeds dicts incl [0]."""
        trajs, speeds = {}, {}
        for row, i in enumerate(active):
            cur = np.asarray(sim.pos[i])[None, :]
            tr = np.concatenate([cur, fut[row]], axis=0)
            trajs[i] = tr
            speeds[i] = float(np.hypot(*np.diff(tr, axis=0).T).sum() / 3.0)
        return trajs, speeds

    def predict(self, sim):
        raise NotImplementedError


class GhostOracle(BasePredictor):
    name = "go"

    def _exact_future(self, sim):
        """(30, n, 2) no-reset future: real walker rng + controller, resets
        and user-blocking suppressed, slow cap honored (known intervention),
        pending NOT honored (predictors cannot see scheduled resets; the
        ghost machinery fires them). Sequential in-frame update like the sim.
        """
        from murdw_sim.geometry import wrap_angle
        from murdw_sim.controllers import G_T_MAX
        snap = sim.snapshot()
        pos = [list(p) for p in sim.pos]
        heads = list(sim.heads)
        done = list(sim.done)
        rec = []
        for k in range(N_FUT * 5):
            step = sim.steps + k + 1
            for i in range(sim.n):
                if done[i]:
                    continue
                d_v, dth_v, wdone = sim.walkers[i].step(sim.dt, sim.rngs[i])
                others = [tuple(pos[j]) for j in range(sim.n) if j != i]
                d_p, dth_p = sim.controllers[i].redirect(
                    pos[i][0], pos[i][1], heads[i], d_v, dth_v, sim.env,
                    others)
                heads[i] = wrap_angle(heads[i] + dth_p)
                if sim.slow_until[i] > step and d_p > 0.0:
                    d_p = min(d_p, d_v / G_T_MAX)
                pos[i][0] += d_p * math.cos(heads[i])
                pos[i][1] += d_p * math.sin(heads[i])
                if wdone:
                    done[i] = True
            if (k + 1) % 5 == 0:
                rec.append([tuple(p) for p in pos])
        sim.restore(snap)
        return np.asarray(rec)                          # (30, n, 2)

    def predict(self, sim):
        active = [i for i in range(sim.n) if not sim.done[i]]
        rec = self._exact_future(sim)
        fut = rec[:, active, :].transpose(1, 0, 2)      # (m, 30, 2)
        return self._with_current(sim, fut, active)


class NoisyOracle(GhostOracle):
    """Oracle + random-walk noise: 30 iid Gaussian increments per axis,
    scaled so E[|pos error|^2]^(1/2) at the 3 s horizon equals sigma."""

    def __init__(self, sigma):
        self.sigma = float(sigma)
        self.name = f"noise{sigma}"

    def predict(self, sim):
        active = [i for i in range(sim.n) if not sim.done[i]]
        rec = self._exact_future(sim)
        fut = rec[:, active, :].transpose(1, 0, 2).copy()
        key = f"{self.seed}|{sim.steps}|{self.sigma}"
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        inc = rng.standard_normal(fut.shape) * (self.sigma / math.sqrt(60.0))
        fut += np.cumsum(inc, axis=1)
        trajs, speeds = self._with_current(sim, fut, active)
        # speed from the clean prediction (noise must not inflate it)
        clean = rec[:, active, :].transpose(1, 0, 2)
        for row, i in enumerate(active):
            d = np.diff(np.concatenate(
                [np.asarray(sim.pos[i])[None, :], clean[row]]), axis=0)
            speeds[i] = float(np.hypot(d[:, 0], d[:, 1]).sum() / 3.0)
        return trajs, speeds


class PhiPred(BasePredictor):
    name = "phi"

    def _phi_inputs(self, sim):
        active = [i for i in range(sim.n) if not sim.done[i]]
        tail = sim.mlog[-EST_FRAMES:]
        v_hat, w_hat = est_rates(tail)
        if len(v_hat) == 0:
            v_hat = np.zeros(sim.n)
            w_hat = np.zeros(sim.n)
        slow_rem = np.array([max(0, sim.slow_until[i] - sim.steps)
                             for i in range(sim.n)], dtype=np.float64)
        act = np.array([not d for d in sim.done])
        return active, v_hat, w_hat, slow_rem, act

    def predict(self, sim):
        active, v_hat, w_hat, slow_rem, act = self._phi_inputs(sim)
        phi = phi_rollout_mu(self.es, np.asarray(sim.pos),
                             np.asarray(sim.heads), v_hat, w_hat, slow_rem,
                             active=act)
        return self._with_current(sim, phi[active], active)


class _NetPred(PhiPred):
    """Shared feature pipeline for the learned predictors."""

    def __init__(self, ckpt_path):
        import torch
        self.torch = torch
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        from .models import TrajNet, Normalizer
        self.model = TrajNet(use_phi=(ck["kind"] == "res"))
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.norm = Normalizer.from_state(ck["norm"])
        self.kind = ck["kind"]
        self.name = ck["kind"]

    def _net_windows(self, sim, active, slow_rem, phi_room):
        half = sim.env.half
        anchors = np.array([(sim.pos[i][0], sim.pos[i][1], sim.heads[i])
                            for i in active])
        hists, ctxs, phis = [], [], []
        for row, i in enumerate(active):
            poses = pose_hist_10hz(sim, i)
            others = [sim.pos[j] for j in range(sim.n) if j != i]
            delta = FT.steer_delta(self.es, anchors[row, 0], anchors[row, 1],
                                   anchors[row, 2], others)
            hists.append(FT.hist_feats(poses, anchors[row]))
            ctxs.append(FT.ctx_feats(anchors[row], half,
                                     slow_rem[i] / FT.HORIZON_FRAMES, delta))
            phis.append(FT.to_anchor(phi_room[i], anchors[row]))
        return (np.asarray(hists, np.float32), np.asarray(ctxs, np.float32),
                np.asarray(phis, np.float32), anchors)

    def _forward(self, hist, ctx, phi):
        t = self.torch
        hist_n, ctx_n, phi_n = self.norm(hist, ctx, phi)
        with t.no_grad():
            out = self.model(t.as_tensor(hist_n, dtype=t.float32),
                             t.as_tensor(ctx_n, dtype=t.float32),
                             t.as_tensor(phi_n, dtype=t.float32),
                             t.as_tensor(phi, dtype=t.float32))
        return out.numpy()

    def predict(self, sim):
        active, v_hat, w_hat, slow_rem, act = self._phi_inputs(sim)
        phi_room = phi_rollout_mu(self.es, np.asarray(sim.pos),
                                  np.asarray(sim.heads), v_hat, w_hat,
                                  slow_rem, active=act)
        hist, ctx, phi, anchors = self._net_windows(sim, active, slow_rem,
                                                    phi_room)
        pred = self._forward(hist, ctx, phi)            # anchor frame
        fut = FT.room_frame(pred.astype(np.float64), anchors)
        return self._with_current(sim, fut, active)


class PhiResPred(_NetPred):
    pass


class GRUPred(_NetPred):
    pass
