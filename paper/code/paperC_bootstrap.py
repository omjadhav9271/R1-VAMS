"""
Paper C: a log-only bootstrap audit of the selection-conditioned bias, for shared validation sets.

An analyst has ONE validation sample (shared by all configurations), the item-level correctness
of every configuration on it, and the selection rule. Bootstrap the items B times; on each
resample re-run the selection and record (mean resample score of the selected) minus (their mean
score on the original sample). The average estimates the bias of the reported score, in the
spirit of Tibshirani & Tibshirani (2009) for cross-validation tuning. No latent truth used.

Compared with the true bias (truth = accuracy on the full evaluation pool), over RUNS
independent validation samples, for one-shot best-of-81 and the first successive-halving round.
Output: paperC_bootstrap_results.json
"""
import numpy as np, json, sys, os, time
from sklearn.datasets import load_digits, load_breast_cancer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paperC_halving import datasets, ETA, _out
sys.stdout.reconfigure(encoding='utf-8')
RUNS = int(os.environ.get('RUNS', '1000')); B = int(os.environ.get('BOOT', '200'))
OUT = _out('paperC_bootstrap_results.json')

def top(s, k, rng): return np.argsort(-(s + rng.uniform(0, 1e-9, s.shape)), axis=-1)[..., :k]

if __name__ == '__main__':
    t0 = time.time(); res = {}
    for dname, C in datasets():
        C = C.astype(float); q = C.mean(1); n, N = C.shape
        print(f"\n{dname}: pool {N}", flush=True)
        for name, m, k in [('oneshot', m, 1) for m in (50, 100, 300, 1000) if m < N] + \
                          [('halving r0', 10, int(np.ceil(n / ETA))), ('halving r0', 30, int(np.ceil(n / ETA)))]:
            rng = np.random.default_rng(4000 + m); true_b, est_b, rep = [], [], []
            for _ in range(RUNS):
                idx = rng.choice(N, m, replace=False); Cv = C[:, idx]; s = Cv.mean(1)
                keep = top(s, k, rng); true_b.append(s[keep].mean() - q[keep].mean()); rep.append(s[keep].mean())
                bi = rng.integers(0, m, (B, m)); sb = Cv[:, bi].mean(2).T          # (B, n)
                kb = top(sb, k, rng)                                               # (B, k)
                est_b.append(np.mean(np.take_along_axis(sb, kb, 1).mean(1) - s[kb].mean(1)))
            tb, eb = np.array(true_b), np.array(est_b)
            r = dict(setting=name, m=m, k=k, true_bias=float(tb.mean()), true_se=float(tb.std(ddof=1) / np.sqrt(RUNS)),
                     boot_bias=float(eb.mean()), boot_se=float(eb.std(ddof=1) / np.sqrt(RUNS)),
                     reported=float(np.mean(rep)), corrected=float(np.mean(np.array(rep) - eb)),
                     true_of_selected=float(np.mean(np.array(rep) - tb)),
                     corr_runwise=float(np.corrcoef(tb, eb)[0, 1]))
            res[f"{dname}|{name}|m={m}"] = r
            print(f"  {name:<11} m={m:<4} top-{k:<3} true bias {r['true_bias']:+.4f}±{1.96*r['true_se']:.4f}  "
                  f"bootstrap {r['boot_bias']:+.4f} (ratio {r['boot_bias']/r['true_bias']:.2f})  "
                  f"reported {r['reported']:.4f} -> corrected {r['corrected']:.4f} vs true {r['true_of_selected']:.4f}", flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    print(f"elapsed {time.time()-t0:.0f}s -> {OUT}")
