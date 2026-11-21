"""
Paper C: log-only corrections and the sample-splitting baseline, PER RUN, shared validation set.

For each validation sample (size m, shared by all n candidates) and selection (best of n, or the
first successive-halving cut, top ceil(n/3)), on the SAME sample:
  raw    : mean validation score of the selected (what is reported)
  boot   : raw minus the bootstrap bias estimate (B item resamples; Tibshirani & Tibshirani 2009)
  eb     : mean empirical-Bayes posterior mean of the selected (NPMLE prior, binomial; Efron 2011)
  split  : select on half the items, report the selected on the other half (unbiased report,
           but a noisier choice: its regret is reported too)
  truth  : mean true (pool) accuracy of the selected
Reports bias, RMSE, the regret of full-sample vs half-sample selection, and the per-run coverage
of the interval [min(eb, boot), max(eb, boot)]. Output: paperC_corrections_results[_<data>].json
"""
import numpy as np, json, sys, os, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paperC_halving import datasets, ETA, _out
from paperC_eb import eb_posterior_means
sys.stdout.reconfigure(encoding='utf-8')
RUNS = int(os.environ.get('RUNS', '1000')); B = int(os.environ.get('BOOT', '200'))
OUT = _out('paperC_corrections_results.json')

def top(s, k, rng): return np.argsort(-(s + rng.uniform(0, 1e-9, s.shape)), axis=-1)[..., :k]

def job(a):
    d, C, name, m, k, seed = a
    C = C.astype(float); q = C.mean(1); n, N = C.shape; rng = np.random.default_rng(seed)
    best_k = np.sort(q)[::-1][:k].mean(); R = []
    for _ in range(RUNS):
        idx = rng.choice(N, m, replace=False); Cv = C[:, idx]; s = Cv.mean(1); keep = top(s, k, rng)
        raw = s[keep].mean(); tru = q[keep].mean()
        bi = rng.integers(0, m, (B, m)); sb = Cv[:, bi].mean(2).T; kb = top(sb, k, rng)
        boot = raw - np.mean(np.take_along_axis(sb, kb, 1).mean(1) - s[kb].mean(1))
        eb = eb_posterior_means(Cv.sum(1).astype(int), m)[keep].mean()
        h = m // 2; sa, sbh = Cv[:, :h].mean(1), Cv[:, h:].mean(1); ka = top(sa, k, rng)
        R.append((raw, boot, eb, sbh[ka].mean(), tru, q[ka].mean(), best_k))
    R = np.array(R); raw, boot, eb, spl, tru, tru_s, bk = R.T
    lo, hi = np.minimum(eb, boot), np.maximum(eb, boot)
    f = lambda x, t: dict(bias=float((x - t).mean()), ci=float(1.96 * (x - t).std(ddof=1) / np.sqrt(len(x))),
                          rmse=float(np.sqrt(((x - t)**2).mean())))
    return f"{d}|{name}|m={m}", dict(data=d, setting=name, m=m, k=k, runs=RUNS, truth=float(tru.mean()),
        raw=f(raw, tru), boot=f(boot, tru), eb=f(eb, tru), split=f(spl, tru_s),
        regret_full=float((bk - tru).mean()), regret_split=float((bk - tru_s).mean()),
        coverage=float(((lo <= tru) & (tru <= hi)).mean()), width=float((hi - lo).mean()))

if __name__ == '__main__':
    t0 = time.time(); jobs = []
    for d, C in datasets():
        n, N = C.shape
        for name, m, k in [('oneshot', m, 1) for m in (50, 100, 300, 1000) if m < N] + \
                          [('halving r0', m, int(np.ceil(n / ETA))) for m in (10, 30)]:
            jobs.append((d, C, name, m, k, 6000 + m))
    res = {}
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', '20'))) as ex:
        for key, r in ex.map(job, jobs):
            res[key] = r
            print(f"{key:<30} truth {r['truth']:.4f} | bias raw {r['raw']['bias']:+.4f} boot {r['boot']['bias']:+.4f} "
                  f"eb {r['eb']['bias']:+.4f} split {r['split']['bias']:+.4f} | RMSE raw {r['raw']['rmse']:.4f} "
                  f"boot {r['boot']['rmse']:.4f} eb {r['eb']['rmse']:.4f} split {r['split']['rmse']:.4f} | regret "
                  f"full {r['regret_full']:.4f} split {r['regret_split']:.4f} | coverage {r['coverage']:.2f} "
                  f"width {r['width']:.4f}", flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    print(f"elapsed {time.time()-t0:.0f}s -> {OUT}")
