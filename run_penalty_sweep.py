"""Reviewer 8 M3: effect of the under-cure penalty coefficient (10% film variation, 3 seeds)."""
import json, time, numpy as np, run_adaptive as ra
cfg = dict(lot_cv=0.1, lot_size=20, drift_sd=0.1, qc_cv=0.05)
out = {}
for pen in (0.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 400.0):
    rs = []
    for sd in (0, 1, 2):
        tr, te = ra.stream(20000, 1000 + sd, **cfg), ra.stream(10000, 2000 + sd, **cfg)
        net = ra.train_dqn(tr, sd, penalty=pen)
        rs.append(ra.evaluate(te, np.argmax(net.forward(te['obs']), axis=1)))
    out[pen] = {'reduction_mean': float(np.mean([r['reduction_pct'] for r in rs])), 'reduction_sd': float(np.std([r['reduction_pct'] for r in rs], ddof=1)),
                'undercure_mean': float(np.mean([r['undercure_pct'] for r in rs])), 'undercure_sd': float(np.std([r['undercure_pct'] for r in rs], ddof=1))}
    print(pen, out[pen], flush=True)
json.dump(out, open('results_penalty_sweep.json', 'w'), indent=1)
