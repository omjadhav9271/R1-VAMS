"""
Paper C: conditional pivotality for correlated noise (shared validation sets).

Theorem 1 of Paper A needs independent noise. When every configuration is scored on the SAME
validation sample, the noise vector eps = s - q is correlated across configurations. Conditioning
on the others' noise gives, exactly for any joint law,
    E[eps_j R_j] = E[ E[eps_j 1{eps_j > u_j} | eps_{-j}] ],
and for Gaussian noise with covariance Sigma (precision L = Sigma^-1) the inner term is closed form:
    mu_j  = -(1/L_jj) sum_{k!=j} L_jk eps_k          conditional mean of eps_j
    sig_j = 1/sqrt(L_jj)                              conditional sd
    E[eps_j 1{eps_j>u} | .] = mu_j (1 - Phi(z)) + sig_j phi(z),  z = (u - mu_j)/sig_j.
So   bias = (1/k) sum_j E[ mu_j (1-Phi(z_j)) + sig_j phi(z_j) ]   ('conditional pivotality');
with Sigma diagonal it reduces to Theorem 1 (Gaussian kernel). Sigma is known exactly here: the
covariance of a subsample mean of item-level correctness vectors, with finite-population factor.

Tested on the same 81 sklearn configs as paperC_halving.py, one-shot best-of-81 and the first
two successive-halving rounds, both regimes. Also reports the Theorem-1 (independent) prediction
on the shared regime to show how far it is off. Output: paperC_correlated_results.json
"""
import numpy as np, json, sys, os, time
from scipy.stats import norm
from sklearn.datasets import load_digits, load_breast_cancer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paperC_halving import datasets, ETA, _out
sys.stdout.reconfigure(encoding='utf-8')
RUNS = int(os.environ.get('RUNS', '1000')); OUT = _out('paperC_correlated_results.json')

def cov_mean(C, m, shared):
    """Covariance of the vector of subsample-mean scores (m items without replacement)."""
    N = C.shape[1]; S = np.cov(C.astype(float), bias=True) * (N - m) / (N - 1) / m
    return S if shared else np.diag(np.diag(S))

def predict(S, eps, s, q, k, ridge=1e-9):
    n = len(s); L = np.linalg.inv(S + ridge * np.trace(S) / n * np.eye(n))
    d = np.diag(L); sig = 1 / np.sqrt(d); mu = -(L @ eps - d * eps) / d
    order = np.sort(s)[::-1]; tot = 0.0
    for j in range(n):
        t = order[k] if s[j] >= order[k - 1] else order[k - 1]     # k-th largest of the others
        z = (t - q[j] - mu[j]) / sig[j]
        tot += mu[j] * norm.sf(z) + sig[j] * norm.pdf(z)
    return tot / k

if __name__ == '__main__':
    t0 = time.time(); res = {}
    for dname, C in datasets():
        C = C; q = C.mean(1); n, N = C.shape
        print(f"\n{dname}: pool {N}", flush=True)
        settings = [('oneshot', m, n, 1) for m in (50, 100, 300, 1000) if m < N] + \
                   [('halving r0', 10, n, int(np.ceil(n / ETA))), ('halving r0', 30, n, int(np.ceil(n / ETA)))]
        for name, m, nf, k in settings:
            for regime in ('indep', 'shared'):
                rng = np.random.default_rng(3000 + m); S_full = cov_mean(C, m, True); S_ind = np.diag(np.diag(S_full))
                meas, pc, pi = [], [], []
                for _ in range(RUNS):
                    if regime == 'shared':
                        idx = rng.choice(N, m, replace=False); s = C[:, idx].mean(1)
                    else:
                        s = np.array([C[j, rng.choice(N, m, replace=False)].mean() for j in range(n)])
                    keep = np.argsort(-(s + rng.uniform(0, 1e-9, n)))[:k]
                    meas.append(s[keep].mean() - q[keep].mean()); eps = s - q
                    pc.append(predict(S_full if regime == 'shared' else S_ind, eps, s, q, k))
                    pi.append(predict(S_ind, eps, s, q, k))
                b = float(np.mean(meas)); se = float(np.std(meas, ddof=1) / np.sqrt(RUNS))
                r = dict(setting=name, m=m, k=k, regime=regime, bias=b, se=se,
                         pred_conditional=float(np.mean(pc)), pred_independent=float(np.mean(pi)))
                res[f"{dname}|{name}|m={m}|{regime}"] = r
                print(f"  {name:<11} m={m:<4} top-{k:<3} {regime:<6} bias {b:+.4f}±{1.96*se:.4f}   "
                      f"conditional pred {r['pred_conditional']:+.4f} (ratio {r['pred_conditional']/b:.3f})   "
                      f"Thm-1 pred {r['pred_independent']:+.4f} (ratio {r['pred_independent']/b:.3f})", flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    print(f"elapsed {time.time()-t0:.0f}s -> {OUT}")
