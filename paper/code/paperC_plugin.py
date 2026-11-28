"""
Paper C: can Theorem 1 be used without the true accuracies? The exact prediction needs every
candidate's q_j. A practitioner has only the logged scores, so we plug in estimates:
  naive : q_j := s_j (the candidate's own score)
  EB    : q_j := empirical-Bayes posterior mean (NPMLE prior, binomial likelihood; paperC_eb.py)
and use the plug-in prediction as a correction: reported - prediction. Compared, per run, with the
raw score, the oracle prediction (true q) and the bootstrap correction, on best-of-81 and top-27
selection, in the independent regime (Theorem 1 exact) and the shared regime (one validation set).
Run with .venv/bin/python; PAPERC_DATA=covtype for covertype. Output: paperC_plugin_results*.json
"""
import numpy as np, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paperC_halving import datasets, kernel, _out
from paperC_eb import eb_posterior_means
RUNS = int(os.environ.get('RUNS', '500')); BOOT = int(os.environ.get('BOOT', '200'))
OUT = _out('paperC_plugin_results.json')

def top(s, k, rng): return np.argsort(-(s + rng.uniform(0, 1e-9, s.shape)), axis=-1)[..., :k]

def pred(qh, N, m, s, k):
    return sum(kernel(qh[j], N, m, np.delete(s, j), k) for j in range(len(s))) / k

def one(args):
    C, m, k, regime, seed = args; rng = np.random.default_rng(seed); n, N = C.shape; q = C.mean(1)
    if regime == 'shared':
        idx = rng.choice(N, m, replace=False); X = C[:, idx]
    else:
        X = np.stack([C[j, rng.choice(N, m, replace=False)] for j in range(n)])
    x = X.sum(1); s = x / m; keep = top(s, k, rng)
    rep, tru = s[keep].mean(), q[keep].mean()
    p_or = pred(q, N, m, s, k); p_nv = pred(s, N, m, s, k); p_eb = pred(eb_posterior_means(x, m), N, m, s, k)
    # bootstrap: resample items (shared: common items; independent: each candidate's own)
    ex = []
    for _ in range(BOOT):
        if regime == 'shared': Xb = X[:, rng.integers(0, m, m)]
        else: Xb = np.take_along_axis(X, rng.integers(0, m, (n, m)), 1)
        sb = Xb.mean(1); kb = top(sb, k, rng); ex.append(sb[kb].mean() - s[kb].mean())
    return rep, tru, p_or, p_nv, p_eb, rep - np.mean(ex)

if __name__ == '__main__':
    t0 = time.time(); res = {}; W = int(os.environ.get('WORKERS', '20'))
    with ProcessPoolExecutor(W) as ex:
        for dname, C in datasets():
            n, N = C.shape
            for regime in ('indep', 'shared'):
                for m, k in [(50, 1), (300, 1), (30, 27)]:
                    if m >= N: continue
                    R = np.array(list(ex.map(one, [(C, m, k, regime, 7000 + 13 * m + i) for i in range(RUNS)], chunksize=5)))
                    rep, tru, p_or, p_nv, p_eb, boot = R.T; bias = rep - tru
                    est = dict(raw=rep, oracle=rep - p_or, naive=rep - p_nv, eb=rep - p_eb, boot=boot)
                    row = dict(bias=float(bias.mean()), bias_se=float(bias.std(ddof=1) / np.sqrt(RUNS)),
                               pred=dict(oracle=float(p_or.mean()), naive=float(p_nv.mean()), eb=float(p_eb.mean())),
                               est_bias={e: float((v - tru).mean()) for e, v in est.items()},
                               rmse={e: float(np.sqrt(((v - tru) ** 2).mean())) for e, v in est.items()})
                    key = f"{dname}|{regime}|m={m}|k={k}"; res[key] = row
                    print(f"{key:<32} bias {row['bias']:+.4f}  pred/meas oracle {row['pred']['oracle']/row['bias']:.2f} "
                          f"naive {row['pred']['naive']/row['bias']:.2f} EB {row['pred']['eb']/row['bias']:.2f} | RMSE "
                          + " ".join(f"{e} {v:.4f}" for e, v in row['rmse'].items()), flush=True)
                    json.dump(res, open(OUT, 'w'), indent=1)
    print(f"elapsed {time.time()-t0:.0f}s")
