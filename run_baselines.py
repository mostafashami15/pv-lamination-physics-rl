"""R8-M2 / R9-M2 / R7-5: classical optimizers on the identical model and constraint (Q >= 0.95)."""
import json, itertools, warnings, numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel
from envs import OriginalEnv, NAMES, BASELINE, LOW, HIGH
warnings.filterwarnings('ignore')
env, B = OriginalEnv(), 26.0

def f(x):  # penalized objective, x in physical units (6-D)
    p = dict(zip(NAMES, np.clip(x, LOW, HIGH)))
    ct, q = env.cycle_time(p), env.quality(p)
    return ct + (100 * (0.95 - q) if q < 0.95 else 0.0)

def feasible_best(xs):
    vals = [(env.cycle_time(dict(zip(NAMES, x))), x) for x in xs if env.quality(dict(zip(NAMES, x))) >= 0.95]
    return min(vals, key=lambda t: t[0])

res = {}
# exact optimum (dense search on the two active parameters, heating rate at max)
grid = [np.array([T, 1.0, 9.0, 5.0, 0.30, h]) for T in np.linspace(152, 158, 601) for h in np.linspace(13, 17, 401)]
ct, x = feasible_best(grid); res['reference optimum (dense)'] = {'ct': ct, 'x': x.tolist(), 'evals': len(grid)}
# 2-D coarse grid on T and hold (others at baseline) : 5x5 and 7x7
for n in (5, 7):
    g = [np.array([T, 1.0, 8.0, 5.0, 0.30, h]) for T in np.linspace(152, 158, n) for h in np.linspace(13, 17, n)]
    ct, x = feasible_best(g); res[f'grid {n}x{n} (T, hold)'] = {'ct': ct, 'x': x.tolist(), 'evals': n * n}
# full-factorial 3-level DOE over all 6 parameters (the "729 runs" in the manuscript)
g = [np.array(c) for c in itertools.product(*[(lo, (lo + hi) / 2, hi) for lo, hi in zip(LOW, HIGH)])]
ct, x = feasible_best(g); res['full factorial 3^6'] = {'ct': ct, 'x': x.tolist(), 'evals': len(g)}

def runs(method, seeds=20):
    cts, evs = [], []
    for s in range(seeds):
        ct, ev = method(np.random.default_rng(s)); cts.append(ct); evs.append(ev)
    return {'ct_mean': float(np.mean(cts)), 'ct_sd': float(np.std(cts, ddof=1)), 'evals': float(np.mean(evs)),
            'reduction_mean_pct': float((B - np.mean(cts)) / B * 100)}

def random_search(rng, n=100):
    xs = LOW + rng.random((n, 6)) * (HIGH - LOW); return feasible_best(xs)[0], n

def nelder_mead(rng):
    x0 = LOW + rng.random(6) * (HIGH - LOW)
    r = minimize(f, x0, method='Nelder-Mead', bounds=list(zip(LOW, HIGH)), options={'maxfev': 300, 'xatol': 1e-3, 'fatol': 1e-4})
    return env.cycle_time(dict(zip(NAMES, np.clip(r.x, LOW, HIGH)))) if env.quality(dict(zip(NAMES, np.clip(r.x, LOW, HIGH)))) >= 0.95 else B, r.nfev

def bayes_opt(rng, n_init=8, n_iter=32):
    U = lambda u: LOW + u * (HIGH - LOW)
    Xu = rng.random((n_init, 6)); y = np.array([f(U(u)) for u in Xu])
    gp = GaussianProcessRegressor(ConstantKernel() * Matern(length_scale=np.ones(6), nu=2.5), normalize_y=True, n_restarts_optimizer=2, random_state=0)
    for _ in range(n_iter):
        gp.fit(Xu, y); cand = rng.random((3000, 6))
        mu, sd = gp.predict(cand, return_std=True); best = y.min()
        z = (best - mu) / np.maximum(sd, 1e-9); ei = (best - mu) * norm.cdf(z) + sd * norm.pdf(z)
        u = cand[np.argmax(ei)]; Xu = np.vstack([Xu, u]); y = np.append(y, f(U(u)))
    return feasible_best([U(u) for u in Xu])[0], n_init + n_iter

res['random search (100 evals)'] = runs(random_search)
res['Nelder-Mead (bounded)'] = runs(nelder_mead)
res['Bayesian optimization (GP-EI, 40 evals)'] = runs(bayes_opt, seeds=10)
for k, v in res.items():
    if 'ct' in v: v['reduction_pct'] = (B - v['ct']) / B * 100
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
json.dump(res, open('results_baselines.json', 'w'), indent=2, default=float)
