"""Predictor interface for the coordinator's do() rollouts.

Phase 2 uses the ORACLE predictor implicitly: the do() query rolls the real
simulator forward, and because every walker is deterministic given its rng
state (Phase-1 design), the "prediction" of the other users' futures is
exact. This is the strongest possible predictor; Phase-2 numbers are an
upper bound w.r.t. prediction quality and the paper must say so.

The seam for the Paper-1 Phi+residual predictor (VRCF_RDW phase2a) is below:
a learned predictor replaces the OTHER users' dynamics inside the rollout
while user i's own dynamics stay exact (the intervention is on i). Concretely
the rollout engine would:
  1. call predict() once per do() query to get others' future physical
     positions over the horizon,
  2. step only user i through the real controller/reset dynamics,
  3. check user-user resets against the predicted others positions
     (murdw_sim.feasible.feasible_mask already consumes exactly this
     others_traj format).
Phase-2a checkpoints are trained on empty rooms only; e3-e5 need the obstacle
fine-tune noted in Paper-1 phase2a sec 7(e) before this seam can be used
beyond E1/E2.
"""
from abc import ABC, abstractmethod


class OthersPredictor(ABC):
    """Predict other users' physical trajectories over a horizon."""

    @abstractmethod
    def predict(self, env, pos, heads, T, dt):
        """Return traj[k] = list of (x, y) per user at time k*dt, k=0..T/dt.

        pos/heads: current physical state of the users to predict.
        Deterministic outputs required (counterfactual replay discipline).
        """


class OracleNote:
    """Marker/documentation: Phase 2 rollouts use the deterministic walker
    model through the real simulator (exact futures). No learned component."""
