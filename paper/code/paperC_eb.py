"""
Paper C: empirical-Bayes correction of the reported score, from one shared validation set.

The analyst sees only the n observed accuracies s_j = x_j/m on one validation sample of size m.
Fit a nonparametric prior G over true accuracy on a grid (NPMLE by EM, binomial(m, q) likelihood),
then report the selected configurations' posterior mean E[q_j | x_j] instead of s_j. If G is
right, a posterior mean is unaffected by selecting on x (Efron 2011, Tweedie's formula and
selection bias). Treats the configurations as independent given G: the shared sample's
correlation is ignored, which is what the experiment tests.

Compared with the bootstrap audit (paperC_bootstrap.py) on the same settings and seeds.
Output: paperC_eb_results.json
"""
import numpy as np, json, sys, os, time
from scipy.stats import binom
from sklearn.datasets import load_digits, load_breast_cancer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paperC_halving import datasets, ETA, _out
sys.stdout.reconfigure(encoding='utf-8')
RUNS = int(os.environ.get('RUNS', '1000')); OUT = _out('paperC_eb_results.json')
GRID = np.linspace(0.0005, 0.9995, 400)

def eb_posterior_means(x, m, iters=300):
    L = binom.pmf(x[:, None], m, GRID[None, :])             # (n, grid)
    w = np.full(len(GRID), 1 / len(GRID))
    for _ in range(iters):
        P = L * w; P /= P.sum(1, keepdims=True); w = P.mean(0)
    P = L * w; P /= P.sum(1, keepdims=True)
    return P @ GRID

def top(s, k, rng): return np.argsort(-(s + rng.uniform(0, 1e-9, len(s))))[:k]

if __name__ == '__main__':
    t0 = time.time(); res = {}
    for dname, C in datasets():
        C = C; q = C.mean(1); n, N = C.shape
        print(f"\n{dname}: pool {N}", flush=True)
        for name, m, k in [('oneshot', m, 1) for m in (50, 100, 300, 1000) if m < N] + \
                          [('halving r0', 10, int(np.ceil(n / ETA))), ('halving r0', 30, int(np.ceil(n / ETA)))]:
            rng = np.random.default_rng(4000 + m)        # same validation samples as paperC_bootstrap
            rep, tru, eb = [], [], []
            for _ in range(RUNS):
                idx = rng.choice(N, m, replace=False); x = C[:, idx].sum(1); s = x / m
                keep = top(s, k, rng)
                rng.integers(0, m, (200, m)); rng.uniform(0, 1e-9, (200, n))   # keep stream aligned with bootstrap script
                pm = eb_posterior_means(x, m)
                rep.append(s[keep].mean()); tru.append(q[keep].mean()); eb.append(pm[keep].mean())
            rep, tru, eb = map(np.array, (rep, tru, eb))
            r = dict(setting=name, m=m, k=k, reported=float(rep.mean()), true=float(tru.mean()),
                     eb=float(eb.mean()), bias_raw=float((rep - tru).mean()), bias_eb=float((eb - tru).mean()),
                     rmse_raw=float(np.sqrt(((rep - tru)**2).mean())), rmse_eb=float(np.sqrt(((eb - tru)**2).mean())))
            res[f"{dname}|{name}|m={m}"] = r
            print(f"  {name:<11} m={m:<4} top-{k:<3} true {r['true']:.4f}  reported {r['reported']:.4f} (bias {r['bias_raw']:+.4f})  "
                  f"EB {r['eb']:.4f} (bias {r['bias_eb']:+.4f})  RMSE {r['rmse_raw']:.4f} -> {r['rmse_eb']:.4f}", flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    print(f"elapsed {time.time()-t0:.0f}s -> {OUT}")
