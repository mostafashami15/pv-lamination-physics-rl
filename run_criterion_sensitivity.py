"""Study 2 with a plant-anchored cure requirement instead of X >= 0.95.
X_req = 0.92: the cure level that the partner's current two-chamber recipe (135 C/15 min + 150 C/15 min) reaches in
99% of simulated batches at 10% lot variation (1st percentile 0.9175 on the training streams, real_recipe_check.py).
Everything else is identical to run_adaptive.py. Usage: python run_criterion_sensitivity.py 0.1"""
import sys, json
import adaptive_env, run_adaptive as ra
ra.X_MIN = adaptive_env.X_MIN = 0.92
if __name__ == '__main__':
    res = []
    for cv in [float(a) for a in sys.argv[1:]]:
        r = ra.run(dict(lot_cv=cv, lot_size=20, drift_sd=0.1, qc_cv=0.05)); res.append(r)
        print(cv, json.dumps({k: {a: round(b, 2) for a, b in v.items()} for k, v in r['summary'].items()}), flush=True)
    json.dump(res, open('results_criterion092_' + '_'.join(sys.argv[1:]) + '.json', 'w'), indent=1, default=float)
