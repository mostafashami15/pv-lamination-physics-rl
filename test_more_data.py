import sys, json, numpy as np, run_adaptive as ra
cv, ntr = float(sys.argv[1]), int(sys.argv[2])
cfg = dict(lot_cv=cv, lot_size=20, drift_sd=0.1, qc_cv=0.05)
res = []
for sd in (0, 1, 2):
    tr, te, va = ra.stream(ntr, 1000 + sd, **cfg), ra.stream(10000, 2000 + sd, **cfg), ra.stream(5000, 3000 + sd, **cfg)
    for pen in (20.0, 50.0, 100.0, 200.0, 400.0):
        net = ra.train_dqn(tr, sd, penalty=pen, eps_decay_steps=int(0.75 * ntr))
        if ra.evaluate(va, np.argmax(net.forward(va['obs']), axis=1))['undercure_pct'] <= 1.0: break
    res.append({**ra.evaluate(te, np.argmax(net.forward(te['obs']), axis=1)), 'penalty': pen})
print(cv, ntr, json.dumps(res))
