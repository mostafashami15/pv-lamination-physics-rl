"""Check the Study-2 cure model against the industrial partner's two-chamber recipe, in the ranges reported in
Sec. 4.7 of the paper (chamber 1: 135-140 C for 12-15 min; chamber 2: about 150 C for about 15 min), and against a
typical supplier-recommended double-chamber process for POE film (chamber 1 135-140 C, ~8-15 min; chamber 2
145-150 C, 10-12 min). First-order progress adds up over stages: X = 1 - exp(-ln20 * sum t_i / t95(T_i)).
Heating time inside each chamber is ignored (the encapsulant is taken at the set temperature for the whole stage),
and the cold-spot offset (2.2 C) is applied in both chambers."""
import json, math, numpy as np
from adaptive_env import t95_minutes, COLD_SPOT, X_MIN, BatchProcess

def X(stages, lot=1.0, off=0.0, cold=COLD_SPOT):
    d = sum(t / t95_minutes(T + off - cold, lot) for T, t in stages)
    return 1 - math.exp(-math.log(20) * d), d

cases = {
    'plant approx 135C/15 + 150C/15': [(135, 15), (150, 15)],
    'plant range low 135C/12 + 150C/15': [(135, 12), (150, 15)],
    'plant range high 140C/15 + 150C/15': [(140, 15), (150, 15)],
    'chamber 2 only 150C/15': [(150, 15)],
    'supplier min 135C/8 + 145C/10': [(135, 8), (145, 10)],
    'supplier max 140C/15 + 150C/12': [(140, 15), (150, 12)],
    'paper baseline 155C/15 (single stage)': [(155, 15)],
}

if __name__ == '__main__':
    out = {'t95_min': {T: round(t95_minutes(T), 2) for T in (135, 137.8, 140, 145, 147.8, 150, 152, 155)}}
    out['nominal_cold_spot'] = {}
    for k, st in cases.items():
        x, d = X(st)
        out['nominal_cold_spot'][k] = {'X': round(x, 4), 'dose_in_t95_units': round(d, 3),
                                        'share_from_chamber1': round((st[0][1] / t95_minutes(st[0][0] - COLD_SPOT)) / d, 3) if len(st) > 1 else 0.0}
    # under-cure share with the paper's disturbance model (same test streams as run_adaptive.py)
    out['undercure_pct'] = {}
    for cv in (0.0, 0.1, 0.2, 0.3):
        lots, offs = [], []
        for sd in range(5):
            bp = BatchProcess(lot_cv=cv, lot_size=20, drift_sd=0.1, qc_cv=0.05, seed=2000 + sd)
            for _ in range(10000):
                bp.next_batch(); lots.append(bp.lot); offs.append(bp.offset)
        for k in ('plant approx 135C/15 + 150C/15', 'plant range low 135C/12 + 150C/15', 'chamber 2 only 150C/15', 'paper baseline 155C/15 (single stage)'):
            x = np.array([X(cases[k], l, o)[0] for l, o in zip(lots, offs)])
            out['undercure_pct'][f'cv{cv}: {k}'] = round(float((x < X_MIN).mean() * 100), 2)
    json.dump(out, open('results_real_recipe_check.json', 'w'), indent=2)
    print(json.dumps(out, indent=2))
