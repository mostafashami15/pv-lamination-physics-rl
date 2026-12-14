"""Reviewer 9 M4(2): epistemic uncertainty in the kinetic model.
The 'true' plant uses an activation energy Ea_true (anchored so t95 at 150 C matches Wallner et al. 2022),
while the physics feed-forward controller keeps using the nominal fit (110.9 kJ/mol).
Ea_true = nominal -/+ 2 standard errors (3.4 kJ/mol) and the gelation-based 151 kJ/mol."""
import sys, json, math, numpy as np
import adaptive_env as ae, run_adaptive as ra

NOM_EA, NOM_LN = ae.T95_EA, ae.T95_LN_PRE
T150 = 150 + 273.15
nominal_t95_150 = math.exp(NOM_LN + NOM_EA / ae.R / T150)

def set_truth(Ea):
    ae.T95_EA = Ea
    ae.T95_LN_PRE = math.log(nominal_t95_150) - Ea / ae.R / T150

def model_progress(T_c, hold, lot):   # controller's (nominal) model
    t95 = lot * math.exp(NOM_LN + NOM_EA / ae.R / (T_c + 273.15))
    return 1 - math.exp(-math.log(20) * hold / t95)

def model_ff_actions(S, margin):
    order = np.argsort([ae.cycle_time(*a) for a in ae.ACTIONS]); acts = []
    for i in range(len(S['lot'])):
        chosen = order[-1]
        for a in order:
            T, h = ae.ACTIONS[a]
            if model_progress(T + S['off_meas'][i] - ae.COLD_SPOT - margin, h, S['lot_meas'][i]) >= ae.X_MIN:
                chosen = a; break
        acts.append(chosen)
    return np.array(acts)

ra.model_ff_actions = model_ff_actions   # tune_margin uses it

if __name__ == '__main__':
    Ea_true = float(sys.argv[1]) * 1000; cv = float(sys.argv[2])
    set_truth(Ea_true)
    cfg = dict(lot_cv=cv, lot_size=20, drift_sd=0.1, qc_cv=0.05)
    out = {'Ea_true_kJ': Ea_true / 1000, 'cfg': cfg, 'best_fixed': [], 'model_ff': [], 'dqn': []}
    for sd in range(5):
        tr, te, va = ra.stream(20000, 1000 + sd, **cfg), ra.stream(10000, 2000 + sd, **cfg), ra.stream(5000, 3000 + sd, **cfg)
        out['best_fixed'].append(ra.evaluate(te, np.full(10000, ra.best_fixed(tr))))
        m = ra.tune_margin(tr); out['model_ff'].append({**ra.evaluate(te, model_ff_actions(te, m)), 'margin_C': m})
        for pen in (20.0, 50.0, 100.0, 200.0, 400.0):
            net = ra.train_dqn(tr, sd, penalty=pen)
            if ra.evaluate(va, np.argmax(net.forward(va['obs']), axis=1))['undercure_pct'] <= 1.0: break
        out['dqn'].append({**ra.evaluate(te, np.argmax(net.forward(te['obs']), axis=1)), 'penalty': pen})
    for k in ('best_fixed', 'model_ff', 'dqn'):
        r = np.array([x['reduction_pct'] for x in out[k]]); u = np.array([x['undercure_pct'] for x in out[k]])
        out[k + '_summary'] = [float(r.mean()), float(r.std(ddof=1)), float(u.mean()), float(u.std(ddof=1))]
    print(json.dumps({k: v for k, v in out.items() if 'summary' in k or k == 'Ea_true_kJ'}))
    json.dump(out, open(f'results_mismatch_Ea{int(Ea_true/1000)}_cv{cv}.json', 'w'), indent=1, default=float)
