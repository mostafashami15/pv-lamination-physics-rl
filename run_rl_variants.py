"""R8-M2 / R9-M2 / R7-2: DQN variants on the submitted model, 20 seeds each."""
import json, sys, numpy as np
from scipy import stats
from envs import OriginalEnv
from dqn import train_dqn

class NoBonusEnv(OriginalEnv):
    def reward(self, ct, q, e):
        r = super().reward(ct, q, e)
        ti = (self.baseline_cycle_time - ct) / self.baseline_cycle_time
        return r - 5 if 0.05 <= ti <= 0.15 else r

VARIANTS = {
    'PI-DQN (submitted reward)': (lambda: OriginalEnv(), (8, 8)),
    'PI-DQN without +5 band bonus': (lambda: NoBonusEnv(), (8, 8)),
    'Vanilla DQN (time-only reward)': (lambda: OriginalEnv(reward_mode='time_only'), (8, 8)),
    'PI-DQN 32x32': (lambda: OriginalEnv(), (32, 32)),
    'PI-DQN 64x64': (lambda: OriginalEnv(), (64, 64)),
}
B = 26.0
out = {}
for name, (mk, hid) in VARIANTS.items():
    runs = [train_dqn(mk(), seed, hidden=hid) for seed in range(20)]
    def pct(key): return np.array([(B - r[key]) / B * 100 for r in runs])
    s, g, p = pct('sustained_ct'), pct('greedy_ct'), pct('peak_ct')
    ci = stats.t.interval(0.95, 19, s.mean(), s.std(ddof=1) / np.sqrt(20))
    # convergence: first episode after which the 20-episode moving mean stays within 1% of its final value
    conv = []
    for r in runs:
        f = np.array(r['finals']); mm = np.convolve(f, np.ones(20) / 20, 'valid')
        ok = np.abs(mm - mm[-1]) / mm[-1] < 0.01
        idx = next((i for i in range(len(ok)) if ok[i:].all()), len(ok)) + 19
        conv.append(idx)
    out[name] = {
        'sustained_mean': s.mean(), 'sustained_sd': s.std(ddof=1), 'sustained_ci95': ci,
        'greedy_mean': g.mean(), 'greedy_sd': g.std(ddof=1), 'peak_mean': p.mean(), 'peak_sd': p.std(ddof=1),
        'runs_sustained_ge_5': int((s >= 5).sum()), 'runs_sustained_ge_8': int((s >= 8).sum()),
        'shapiro_p': stats.shapiro(s).pvalue, 'infeasible_frac_mean': float(np.mean([r['infeasible_frac'] for r in runs])),
        'convergence_episode_mean': float(np.mean(conv)), 'convergence_episode_sd': float(np.std(conv, ddof=1)),
        'greedy_T_mean': float(np.mean([r['greedy_params']['temperature'] for r in runs])),
        'greedy_hold_mean': float(np.mean([r['greedy_params']['hold_time'] for r in runs])),
        'evals_per_run': runs[0]['evals'],
    }
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[name].items()}, flush=True)
json.dump(out, open('results_rl_variants.json', 'w'), indent=2, default=float)
