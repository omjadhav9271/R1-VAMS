"""Paired exactness test of the discrete pivotality prediction, one-shot best-of-n, independent noise.
Usage: paperC_paired_check.py <dataset> <m> <runs>. E[winner noise - prediction] = 0 exactly."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paperC_halving import kernel
C = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paperC_cache', sys.argv[1] + '.npy')); q = C.mean(1); n, N = C.shape
m = int(sys.argv[2]); R = int(sys.argv[3]); rng = np.random.default_rng(7)
d, meas, pred = [], [], []
for _ in range(R):
    sc = np.array([C[j, rng.choice(N, m, replace=False)].mean() for j in range(n)])
    w = np.argmax(sc + rng.uniform(0, 1e-9, n))
    p = sum(kernel(q[j], N, m, np.delete(sc, j), 1) for j in range(n))
    meas.append(sc[w] - q[w]); pred.append(p); d.append(sc[w] - q[w] - p)
d = np.array(d)
import json; F = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paperC_paired_results.json')
J = json.load(open(F)) if os.path.exists(F) else {}
J[f"{sys.argv[1]}|m={m}"] = dict(measured=float(np.mean(meas)), pred=float(np.mean(pred)), diff=float(d.mean()),
                                  ci=float(1.96 * d.std(ddof=1) / np.sqrt(R)), runs=R)
json.dump(J, open(F, 'w'), indent=1)
print(sys.argv[1], m, 'measured', np.mean(meas), 'pred', np.mean(pred),
      'paired diff', d.mean(), '+-', 1.96 * d.std(ddof=1) / np.sqrt(R), 'sd(pred) per run', np.std(pred))
