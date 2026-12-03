"""murdw_sim: multi-user RDW simulator (Paper 2, IEEE VR 2027, Phase 1).

Provenance: geometry.py, env.py, walker.py, controllers.py, simulator.py were
copied 2026-07-28 from an earlier single-user simulator (single-user simulator,
no git repo; source md5sums:
  geometry.py    e0fb3033180cda2aa8291eb8cae20e64  (unchanged)
  env.py         19e902e503df42c2394c8fd76195e852  (extended: circles, sizes,
                                                    MARR layouts, multi spawn)
  walker.py      99e19329a84934b857ab7076cf538312  (added TreasureHuntWalker,
                                                    ScriptedWalker)
  controllers.py 3a97ce2da632f1d6bcfebcc3ac4df6c8  (multi-user `others` arg,
                                                    APF user repulsors,
                                                    shared apf_force)
  simulator.py   39f80f311e6b69f668d2375abc752f62  (unchanged)
). New modules: multi_sim.py (MultiUserSimulator, R2C/R2G resetters,
user-user reset propagation), feasible.py (joint feasible space + FeAR-RDW).
"""
from .env import PhysicalSpace, LAYOUTS, MU_ENVS, make_env
from .walker import (BaseWalker, RandomWaypointWalker, TreasureHuntWalker,
                     ScriptedWalker)
from .controllers import (BaseController, NoRedirection, S2C, S2O, APF,
                          CONTROLLERS, make_controller, apf_force)
from .simulator import Simulator, DT, USER_RADIUS
from .multi_sim import (MultiUserSimulator, USER_COLLISION_DIST, RESETTERS,
                        reset_heading)
from .feasible import (feasible_mask, fear_matrix, straight_traj,
                       traj_from_recording, action_grid)
