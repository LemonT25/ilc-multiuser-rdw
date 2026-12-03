# Interventional Lookahead Coordinator (ILC) for multi-user redirected walking

Code and result archives for the paper

> Shengyao Wang, Junpei Xue, Yihang Bao, and Jiang Liu.
> *Reset Coordination by Interventional Lookahead in Multi-User Redirected Walking.*
> IEEE VR 2027.

The coordinator decides resets for all users who share one tracked room.
Every 0.5 s it simulates all users 3 s ahead, once without intervention and
once for each candidate intervention on one user, and applies an
intervention only when it improves on doing nothing by a margin.

Everything here is simulation. The repository contains the simulator, the
coordinator, the baselines, the learned predictors, our MARR-style learned
resetter, the evaluation scripts, and the stored results from which every
table and figure of the paper is generated.

## Naming

The code was written before the controller got its final name. In the code
and in the result archives:

| in the code | in the paper |
|---|---|
| `cfc`, `CFCoordinator`, mode `full` | Interventional Lookahead Coordinator (ILC) |
| mode `independent`, `indep` | independent prediction |
| `base` | strongest reactive baseline of a condition |
| mode `local` | ablation without the choice among users |
| mode `no_timing` | ablation without early resets |
| mode `no_fear` | ablation without the responsibility term |
| mode `naive` | naive trigger |
| mode `no_margin` | zero margin |
| `oracle` | exact futures |
| `ghost-oracle`, `go` | exact futures given in the form of predicted paths |
| `phi`, `res`, `gru` | structural model, structure+residual, black-box GRU |
| `marl` | MARR-style learned resetter (our reimplementation) |
| `pmarl`, `aligned` | learned resetter with the coordinator's actions |
| `cap2` | cap on early resets |
| `e1` ... `e5b`, `n2` ... `n8` | rooms E1 ... E5b, number of users |

## Layout

| folder | content | paper |
|---|---|---|
| `murdw_sim/` | multi-user simulator: rooms, walkers, steering (APF, S2C, none), resetters (R2C, R2G), feasible-action sets for FeAR | Sec. 4.2-4.4 |
| `cf_coord/` | the coordinator, a step-wise simulator for rollouts, the predictor hook | Sec. 3 |
| `eval/` | reactive baselines in all ten conditions, FeAR scenarios | Sec. 5.1 |
| `eval2/` | hyperparameter grid, main comparison, ablations, decision logs | Sec. 5.2, 5.5 |
| `phase3/` | trajectory predictors: data generation, training, coordinator with predictors, prediction noise | Sec. 3.4, 5.3 |
| `phase4_marl/` | MARR-style learned resetter (MAPPO): training, sweep, evaluation | Sec. 5.4 |
| `phase5_robustness/` | seed-level statistics, cost weight of a commanded reset, zero margin, self-avoiding walkers, learned resetter with the coordinator's actions | Sec. 5.4-5.5 |
| `phase6_sensitivity/` | candidate sets, horizons, self-avoiding walkers in two more conditions | Sec. 5.5 |
| `phase7_extensions/` | predictors in the remaining five conditions, independent prediction with the same predictor, delay, cap on early resets | Sec. 5.3, 5.6, 6 |
| `paper/figs/` | scripts that generate every table and figure from the stored results | all |
| `paper/*.tex` | the generated table bodies, for comparison | all |
| `tests/` | unit tests of the simulator and the coordinator | |

`*.npz` files next to the scripts are the stored results (arrays of shape
seeds x episodes x measures; the `fields` entry names the measures).
`blocks*/` folders hold the same results per seed and condition.
`run_ext.py` and `analyze7.py` in `phase7_extensions/` mention two further
modes (`dironly`, `horizon`) that are not part of the paper; their helper
module and results are not included.

## Setup

Python 3.12 with

```
numpy==2.2.6  scipy==1.18.1  matplotlib==3.11.2  torch==2.15.0
```

(`pip install -r requirements.txt`). PyTorch is needed only for the learned
predictors and the learned resetter; a CPU build is enough. Run everything
from the repository root.

## Quick checks

```
python tests/test_mu_sanity.py        # simulator and measures
python tests/test_cf_coord.py         # coordinator, bit-exact replay
python -m phase3.tests_p3             # predicted paths in the rollouts
python -m phase7_extensions.tests7    # delay and cap versions
python eval2/smoke.py                 # one short episode per controller
```

## Regenerating tables and figures from the stored results

```
python paper/figs/make_tables.py        # Table 2
python paper/figs/make_rev_tables.py    # Tables 3 and 4, delay, cap
python paper/figs/make_marl_table.py    # Table 5
python paper/figs/make_supp_tables.py   # supplement: baselines, comparison, ablations, grid, cost
python paper/figs/make_supp_p3p4.py     # supplement: predictors, learned resetter
python paper/figs/make_supp_p5.py       # supplement: statistics, cost weight, zero margin, avoidance
python paper/figs/make_supp_p6.py       # supplement: candidate sets, horizons
python paper/figs/fig_coord_density.py  # and the other fig_*.py scripts
```

The table scripts rewrite `paper/*.tex`; `git diff` should then show no
change. The figures use the TeX Gyre Termes font if it is installed.

## Rerunning the experiments

All runs use 5 seeds x 50 episodes per condition and are deterministic
given the seed.

```
python eval/run_baselines.py     # six reactive baselines, ten conditions (about 6 min, 8 processes)
python eval2/tune.py             # hyperparameter grid on E1 and E2
python eval2/run_compare.py      # baseline, independent prediction, coordinator (about 52 min)
python eval2/run_ablations.py
python -m phase3.gen_data_mu && python -m phase3.train_mu && python -m phase3.run_p3
python -m phase4_marl.train      # see the script for the options of the final runs
python -m phase7_extensions.run_pred5
python -m phase7_extensions.run_ext delay 4   # experiment name (delay, limit, indep, ...) and processes
python paper/figs/measure_cycle_cost.py   # time per decision cycle
```

The training data of the predictors is not stored here; `gen_data_mu.py`
and `run_pred5.py` regenerate it. The trained models are in
`phase3/results/` and `phase7_extensions/results/`, and the policies of
the learned resetter in `phase4_marl/runs/` and
`phase5_robustness/runs/`.

## Notes

- The learned resetter is our reimplementation from the description in
  Lee et al., *MARR: A Multi-Agent Reinforcement Resetter for Redirected
  Walking*, IEEE TVCG 31(3), 2025. It is not the original implementation,
  and it differs from it in several documented ways (see the supplemental
  material of the paper).
- The rooms follow the room sizes and user counts of that study's
  simulation protocol with our own obstacle dimensions
  (`murdw_sim/env.py`).

## License

MIT, see `LICENSE`.
