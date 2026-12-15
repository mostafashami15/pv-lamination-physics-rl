# Physics-informed RL for batch-adaptive PV lamination: code and results

Code behind the paper "Physics-Informed Reinforcement Learning for Batch-Adaptive Photovoltaic Lamination:
A Simulation Benchmark Against Optimization and Model-Based Control" (Journal of Intelligent Manufacturing, under review).

Everything is a simulation. Needs Python 3.10+ and `pip install -r requirements.txt` (numpy, scipy, scikit-learn, matplotlib).

## Files
| File | What it does | Paper |
| --- | --- | --- |
| `envs.py` | Study 1: the lamination model of the first version, plus a thermal-dose cure check | Sec. 3.1 |
| `dqn.py` | Small numpy DQN (no deep-learning framework needed) | Sec. 3.1, 3.2 |
| `run_rl_variants.py` | Study 1: DQN with/without physics term, network sizes, 20 seeds | Table 2 |
| `run_baselines.py` | Study 1: grid search, DOE, random search, Nelder-Mead, Bayesian optimization | Table 2 |
| `greedy_feasibility.py` | Study 1: feasibility of final greedy recipes | Sec. 4.1 |
| `fit_kinetics.py` | Arrhenius fit of published POE crosslinking data (Wallner et al. 2022, Table 2) | Fig. 2 |
| `adaptive_env.py` | Study 2: batch process with lot variation, platen drift and sensor noise | Sec. 3.2 |
| `run_adaptive.py` | Study 2: baseline, best fixed recipe, physics feed-forward, DQN variants | Table 3, Fig. 3 |
| `run_model_mismatch.py` | Study 2: wrong activation energy in the plant | Table 4 |
| `run_penalty_sweep.py` | Study 2: effect of the under-cure penalty | Fig. 4 |
| `real_recipe_check.py` | Cure model applied to the partner's two-chamber recipe (ranges) | Sec. 4.7 |
| `run_criterion_sensitivity.py` | Study 2 repeated with the cure requirement X >= 0.92 | Table 5 |
| `test_more_data.py` | Study 2: DQN with 60,000 training batches | Sec. 4.4 |
| `run_timing.py` | Training time and decision latency (depends on the computer) | Sec. 4.5 |
| `make_figures.py` | Figures 2-4 from the saved result files (written to `figs/`) | Figs. 2-4 |
| `PARAMETER_SOURCES.md` | Where every model number comes from | Table 1 |
| `results_*.json`, `results_more_data_*.txt` | The results reported in the paper | |

## Reproduce
```
python run_rl_variants.py; python run_baselines.py; python greedy_feasibility.py   # Study 1 (minutes)
python run_adaptive.py                                                             # Study 2, all lot-variation levels
python run_model_mismatch.py; python run_penalty_sweep.py
python real_recipe_check.py; python run_criterion_sensitivity.py 0.0 0.1 0.2 0.3
python make_figures.py
```
Random seeds are fixed inside each script. Timing results differ between computers.

## Not included
The industrial partner's gel-content records (Sec. 4.7, Fig. 5) are confidential company data and are not part of this
repository; the paper reports summary statistics only.

## License
MIT (see LICENSE).
