"""Share of runs whose final greedy recipe meets the quality rule Q >= 0.95 (same seeds/settings as run_rl_variants.py)."""
import json, numpy as np
from envs import OriginalEnv
from dqn import train_dqn
V = {'PI-DQN (submitted reward)': (lambda: OriginalEnv(), (8, 8)),
     'Vanilla DQN (time-only reward)': (lambda: OriginalEnv(reward_mode='time_only'), (8, 8)),
     'PI-DQN 64x64': (lambda: OriginalEnv(), (64, 64))}
out = {}
for name, (mk, hid) in V.items():
    runs = [train_dqn(mk(), s, hidden=hid) for s in range(20)]
    q = np.array([r['greedy_quality'] for r in runs]); g = np.array([(26 - r['greedy_ct']) / 26 * 100 for r in runs])
    out[name] = {'greedy_feasible_runs': int((q >= 0.95).sum()), 'greedy_mean_pct': float(g.mean()),
                 'greedy_feasible_mean_pct': float(g[q >= 0.95].mean()) if (q >= 0.95).any() else None}
    print(name, out[name], flush=True)
json.dump(out, open('results_greedy_feasibility.json', 'w'), indent=1)
