"""cf_coord: counterfactual reset coordinator (Paper 2 Phase 2, IEEE VR 2027).

Modules:
  stepsim.py      SteppableSim -- multi_sim-equivalent frame loop (bit-exact,
                  tested) + snapshot/restore + intervention hooks
                  (commanded reset, gain slow-down), event log.
  coordinator.py  CFCoordinator -- do(i,a) rollout queries, joint scoring
                  (resets + time-to-infeasible + min-pair-dist), FeAR
                  responsibility debt ("who owes, pays first"), greedy
                  combinatorial ordering+timing+direction search, explainable
                  decision log; modes for both comparison arms and ablations.
  predictor.py    Interface seam for the Paper-1 Phi+residual predictor
                  (Phase 2 itself uses the deterministic oracle rollout).
"""
from .stepsim import SteppableSim, guarded_heading
from .coordinator import CFCoordinator, MODES, DEFAULTS, gini
