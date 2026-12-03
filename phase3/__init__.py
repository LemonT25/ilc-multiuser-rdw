"""Phase 3: real predictors behind the CF-Coordinator's do() seam.

Modules:
  phi_mu      -- multi-user Phi structure: vectorized APF redirect map +
                 joint closed-form rollout (the known-gain prior, re-derived
                 for the murdw_sim APF controller family).
  features    -- single-source window features (train == deploy, no skew).
  models      -- TrajNet copied from VRCF_RDW/phase2a (same architecture,
                 51,900 params for both blackbox and Phi+residual).
  ghost_sim   -- SteppableSim subclass: ghost users follow predicted
                 trajectories, real users keep exact dynamics.
  predictors  -- OthersPredictor implementations: ghost-oracle, noisy oracle,
                 Phi, Phi+residual, blackbox GRU.
  coord_pred  -- CFCoordinator subclass wiring predictions into the rollouts.
"""
