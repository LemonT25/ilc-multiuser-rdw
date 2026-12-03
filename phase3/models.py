# Copied unchanged from an earlier single-user project (predictor
# architectures).
"""Predictor architectures, parameter-matched.

BlackBox (F-RDW style): GRU over past 2 s features + context (absolute pose,
alpha, steer bearing) -> MLP -> 30 future positions. Learns everything,
including the gain transform, from correlation.

PhiResidual: SAME trunk/head shape, additionally reads the Phi rollout (30 x 2,
closed-form gain structure) and outputs a CORRECTION added to Phi. It only has
to learn the walker-intent deviation from constant virtual motion.

Head widths chosen so both models have EXACTLY 51,900 parameters.
"""
import numpy as np
import torch
import torch.nn as nn

HIST_DIM, CTX_DIM, N_FUT = 6, 7, 30


class TrajNet(nn.Module):
    def __init__(self, use_phi, gru_hidden=64, head_hidden=None):
        super().__init__()
        self.use_phi = use_phi
        head_hidden = head_hidden or (198 if use_phi else 288)
        in_dim = gru_hidden + CTX_DIM + (2 * N_FUT if use_phi else 0)
        self.gru = nn.GRU(HIST_DIM, gru_hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(in_dim, head_hidden), nn.ReLU(),
                                  nn.Linear(head_hidden, 2 * N_FUT))

    def forward(self, hist, ctx, phi_n=None, phi_raw=None):
        _, h = self.gru(hist)
        z = [h[-1], ctx]
        if self.use_phi:
            z.append(phi_n.reshape(len(hist), -1))
        out = self.head(torch.cat(z, dim=-1)).view(-1, N_FUT, 2)
        if self.use_phi:
            out = out + phi_raw
        return out


class Normalizer:
    """Per-feature standardization fitted on the training split."""

    def __init__(self, hist, ctx, phi):
        self.hm = hist.reshape(-1, HIST_DIM).mean(0)
        self.hs = hist.reshape(-1, HIST_DIM).std(0) + 1e-8
        self.cm, self.cs = ctx.mean(0), ctx.std(0) + 1e-8
        self.pm = phi.reshape(-1, 2).mean(0)
        self.ps = phi.reshape(-1, 2).std(0) + 1e-8

    def state(self):
        return {k: getattr(self, k) for k in
                ("hm", "hs", "cm", "cs", "pm", "ps")}

    @classmethod
    def from_state(cls, st):
        o = cls.__new__(cls)
        for k, v in st.items():
            setattr(o, k, v)
        return o

    def __call__(self, hist, ctx, phi):
        return ((hist - self.hm) / self.hs, (ctx - self.cm) / self.cs,
                (phi - self.pm) / self.ps)


def predict(model, norm, win, device, alpha=None, phi=None, bs=8192):
    """Batched inference. `alpha` overrides ctx alpha (do(gain) queries);
    `phi` overrides the stored Phi rollout (must be room->anchor frame)."""
    model.eval()
    ctx = win["ctx"].copy()
    if alpha is not None:
        ctx[:, 4] = alpha
    phi = win["phi"] if phi is None else phi
    hist_n, ctx_n, phi_n = norm(win["hist"], ctx, phi)
    outs = []
    with torch.no_grad():
        for i in range(0, len(ctx), bs):
            t = lambda a: torch.as_tensor(a[i:i + bs], dtype=torch.float32,
                                          device=device)
            outs.append(model(t(hist_n), t(ctx_n), t(phi_n), t(phi))
                        .cpu().numpy())
    return np.concatenate(outs)


def count_params(m):
    return sum(p.numel() for p in m.parameters())
