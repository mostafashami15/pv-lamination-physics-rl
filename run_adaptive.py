"""Option A experiment: fixed recipe vs. adaptive controllers on simulated batch streams.

Policies (all see the same simulated batches):
  baseline      SoliTek recipe 155 C / 15 min
  best_fixed    best single recipe chosen by exhaustive search on training batches (<= 1% under-cure)
  model_ff      physics feed-forward: uses the cure model + measured lot speed and platen offset,
                with a safety margin tuned on training batches (<= 1% under-cure)
  dqn           DQN (64x64) trained on the simulator, reward = -cycle time - penalty if under-cured
Every result is from simulation; scenario values are swept (see PARAMETER_SOURCES.md).
"""
import json, sys, math, numpy as np
from adaptive_env import BatchProcess, ACTIONS, cure_progress, cycle_time, X_MIN, COLD_SPOT, BASE_CYCLE
from dqn import MLP

N_TRAIN, N_TEST, VIOL_TARGET = 20000, 10000, 0.01


def physics_feature(lot_meas, off_meas):
    from adaptive_env import t95_minutes
    return (t95_minutes(158.0 + off_meas - COLD_SPOT, lot_meas) - 10.0) / 3.0


def stream(n, seed, **kw):
    bp = BatchProcess(seed=seed, **kw)
    obs, lots, offs, lot_meas, off_meas = [], [], [], [], []
    for _ in range(n):
        o = bp.next_batch(); obs.append(o); lots.append(bp.lot); offs.append(bp.offset)
        lot_meas.append(bp.lot_meas); off_meas.append(bp.offset_meas)
    obs = np.array(obs)
    obs_pi = np.column_stack([obs, [physics_feature(a, b) for a, b in zip(lot_meas, off_meas)]])
    return dict(obs=obs, obs_pi=obs_pi, lot=np.array(lots), off=np.array(offs), lot_meas=np.array(lot_meas), off_meas=np.array(off_meas))


def evaluate(S, acts):
    ct = np.array([cycle_time(*ACTIONS[a]) for a in acts])
    x = np.array([cure_progress(ACTIONS[a][0] + S['off'][i] - COLD_SPOT, ACTIONS[a][1], S['lot'][i]) for i, a in enumerate(acts)])
    return {'reduction_pct': float((BASE_CYCLE - ct.mean()) / BASE_CYCLE * 100), 'undercure_pct': float((x < X_MIN).mean() * 100),
            'mean_cycle_min': float(ct.mean())}


def best_fixed(S):
    best = None
    for a in range(len(ACTIONS)):
        r = evaluate(S, np.full(len(S['lot']), a))
        if r['undercure_pct'] <= VIOL_TARGET * 100 and (best is None or r['mean_cycle_min'] < best[1]['mean_cycle_min']):
            best = (a, r)
    if best is None:   # no recipe in the window meets the target: take the one with the fewest under-cured batches
        best = min(((a, evaluate(S, np.full(len(S['lot']), a))) for a in range(len(ACTIONS))),
                   key=lambda t: (t[1]['undercure_pct'], t[1]['mean_cycle_min']))
    return best[0]


def model_ff_actions(S, margin):
    order = np.argsort([cycle_time(*a) for a in ACTIONS])
    acts = []
    for i in range(len(S['lot'])):
        chosen = order[-1]
        for a in order:
            T, h = ACTIONS[a]
            if cure_progress(T + S['off_meas'][i] - COLD_SPOT - margin, h, S['lot_meas'][i]) >= X_MIN:
                chosen = a; break
        acts.append(chosen)
    return np.array(acts)


def tune_margin(S):
    for m in np.arange(0, 6.01, 0.25):
        if evaluate(S, model_ff_actions(S, m))['undercure_pct'] <= VIOL_TARGET * 100:
            return float(m)
    return 6.0


def reward(S, i, a, penalty):
    T, h = ACTIONS[a]
    x = cure_progress(T + S['off'][i] - COLD_SPOT, h, S['lot'][i])
    return -(cycle_time(T, h) - BASE_CYCLE) - (penalty if (penalty and x < X_MIN) else 0.0)


def train_dqn(S, seed, penalty=20.0, key='obs', hidden=(64, 64), lr=1e-3, batch=64, eps_decay_steps=15000):
    rng = np.random.default_rng(seed)
    net = MLP([S[key].shape[1], *hidden, len(ACTIONS)], rng)
    mem_s, mem_a, mem_r = [], [], []
    for i in range(len(S['lot'])):
        eps = max(0.05, 1 - i / eps_decay_steps)
        o = S[key][i]
        a = int(rng.integers(len(ACTIONS))) if rng.random() < eps else int(np.argmax(net.forward(o[None])[0]))
        mem_s.append(o); mem_a.append(a); mem_r.append(reward(S, i, a, penalty))
        if len(mem_s) >= batch:
            idx = rng.integers(0, len(mem_s), batch)
            X = np.array([mem_s[j] for j in idx]); A = np.array([mem_a[j] for j in idx]); Rw = np.array([mem_r[j] for j in idx])
            tgt = net.forward(X); tgt[np.arange(batch), A] = Rw          # contextual bandit: gamma = 0
            net.train_step(X, tgt, lr)
    return net


def run(cfg, seeds=(0, 1, 2, 3, 4)):
    out = {'config': cfg, 'baseline': [], 'best_fixed': [], 'model_ff': [], 'dqn': [], 'dqn_physics_state': [], 'dqn_no_cure_penalty': []}
    for sd in seeds:
        tr, te = stream(N_TRAIN, 1000 + sd, **cfg), stream(N_TEST, 2000 + sd, **cfg)
        base_a = ACTIONS.index((155.0, 15.0))
        out['baseline'].append(evaluate(te, np.full(N_TEST, base_a)))
        out['best_fixed'].append({**evaluate(te, np.full(N_TEST, best_fixed(tr))), 'recipe': ACTIONS[best_fixed(tr)]})
        m = tune_margin(tr); out['model_ff'].append({**evaluate(te, model_ff_actions(te, m)), 'margin_C': m})
        # DQN: under-cure penalty chosen by the same rule as the other methods (<= 1% on a validation stream)
        va = stream(5000, 3000 + sd, **cfg)
        for pen in (20.0, 50.0, 100.0, 200.0, 400.0):
            net = train_dqn(tr, sd, penalty=pen)
            if evaluate(va, np.argmax(net.forward(va['obs']), axis=1))['undercure_pct'] <= VIOL_TARGET * 100:
                break
        out['dqn'].append({**evaluate(te, np.argmax(net.forward(te['obs']), axis=1)), 'penalty': pen})
        for pen in (20.0, 50.0, 100.0, 200.0, 400.0):
            net = train_dqn(tr, sd, penalty=pen, key='obs_pi')
            if evaluate(va, np.argmax(net.forward(va['obs_pi']), axis=1))['undercure_pct'] <= VIOL_TARGET * 100:
                break
        out['dqn_physics_state'].append({**evaluate(te, np.argmax(net.forward(te['obs_pi']), axis=1)), 'penalty': pen})
        net = train_dqn(tr, sd, penalty=0.0)
        out['dqn_no_cure_penalty'].append(evaluate(te, np.argmax(net.forward(te['obs']), axis=1)))
    summ = {}
    for k in ('baseline', 'best_fixed', 'model_ff', 'dqn', 'dqn_physics_state', 'dqn_no_cure_penalty'):
        red = np.array([r['reduction_pct'] for r in out[k]]); uc = np.array([r['undercure_pct'] for r in out[k]])
        summ[k] = {'reduction_mean': float(red.mean()), 'reduction_sd': float(red.std(ddof=1)), 'undercure_mean': float(uc.mean()), 'undercure_sd': float(uc.std(ddof=1))}
    out['summary'] = summ
    return out


if __name__ == '__main__':
    results = []
    for lot_cv in [float(a) for a in sys.argv[1:]] or (0.0, 0.1, 0.2, 0.3):
        cfg = dict(lot_cv=lot_cv, lot_size=20, drift_sd=0.1, qc_cv=0.05)
        r = run(cfg); results.append(r)
        print(cfg, json.dumps({k: {a: round(b, 2) for a, b in v.items()} for k, v in r['summary'].items()}), flush=True)
    json.dump(results, open('results_adaptive_' + '_'.join(sys.argv[1:] or ['all']) + '.json', 'w'), indent=1, default=float)
