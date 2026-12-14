"""Reviewer 1-3, 8-m2, 9-m4: training time and inference latency of the adaptive DQN."""
import json, time, platform, os, numpy as np, run_adaptive as ra
cfg = dict(lot_cv=0.1, lot_size=20, drift_sd=0.1, qc_cv=0.05)
tr, te = ra.stream(20000, 1000, **cfg), ra.stream(10000, 2000, **cfg)
t0 = time.perf_counter(); net = ra.train_dqn(tr, 0, penalty=50.0); t_train = time.perf_counter() - t0
o = te['obs'][:1]; lat = []
for i in range(2000):
    t = time.perf_counter(); np.argmax(net.forward(te['obs'][i:i+1])[0]); lat.append(time.perf_counter() - t)
lat = np.array(lat) * 1e6
res = {'train_seconds_20000_batches': t_train, 'inference_us_median': float(np.median(lat)), 'inference_us_p99': float(np.percentile(lat, 99)),
       'cpu': platform.processor() or platform.machine(), 'cores_available': os.cpu_count(), 'python': platform.python_version(), 'numpy': np.__version__}
print(res); json.dump(res, open('results_timing.json', 'w'), indent=1)
