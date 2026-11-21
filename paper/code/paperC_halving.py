"""
Paper C pilot: the selection-conditioned bias in successive halving on real models and data.

Successive halving (the core of Hyperband and sklearn's HalvingRandomSearchCV) fields a set of
configurations, scores each on a validation sample, keeps the top 1/eta, and repeats with a
larger sample. Retention is monotone in a configuration's own score, so Theorem 1 of Paper A
applies to every round.

Setup. Real models (81 random configurations of five sklearn families) are trained once on a
fixed training split. Each one's correctness on a fixed evaluation POOL defines its true
accuracy q_j (the pool is the population; nothing is approximated). Validation noise is the
sampling noise of scoring on a random subsample of the pool of size m_r = m0 * eta^r. Two
regimes:
  indep  : each configuration gets its own subsample (Theorem 1's independence holds exactly)
  shared : all configurations in a round share one subsample (common practice; outside the theorem)
Measured per round, over many independent halving runs:
  M2 = mean score of the retained configurations, on the scores that retained them
  M3 = mean true accuracy of the retained configurations
  reported = the winner's final-round score (what a tuning report or best_score_ shows)
Prediction (indep only): (1/k) sum_j g_j, where retention flips at the k-th largest of the OTHER fielded
scores minus q_j. The prediction is made exact for discrete scores: E[eps * P(retained | eps)]
over the hypergeometric law of eps = subsample mean - q_j, with ties broken uniformly at random.
Output: paperC_halving_results.json
"""
import numpy as np, json, sys, os, time
from scipy.stats import hypergeom
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import warnings; warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

N_CONF, ETA, RUNS = 81, 3, int(os.environ.get('RUNS', '2000'))
OUT = None   # set after DATA is known

def _out(base): return base.replace('.json', SUFFIX + '.json')

def configs(rng):
    out = []
    for _ in range(N_CONF):
        f = rng.integers(5)
        if f == 0: out.append(('logreg', make_pipeline(StandardScaler(), LogisticRegression(C=10**rng.uniform(-4, 2), max_iter=2000))))
        elif f == 1: out.append(('svc', make_pipeline(StandardScaler(), SVC(C=10**rng.uniform(-3, 2), gamma=10**rng.uniform(-4, 0)))))
        elif f == 2: out.append(('knn', make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=int(rng.integers(1, 60))))))
        elif f == 3: out.append(('tree', DecisionTreeClassifier(max_depth=int(rng.integers(1, 15)), random_state=int(rng.integers(1e6)))))
        else: out.append(('forest', RandomForestClassifier(n_estimators=int(rng.integers(2, 60)), max_depth=int(rng.integers(1, 12)),
                                                          random_state=int(rng.integers(1e6)), n_jobs=1)))
    return out

def correctness(name, X, y, seed=0):
    """Train the N_CONF configs once; return their correctness on the evaluation pool.
    Small datasets: 50/50 train/pool. Large ones: a stratified 30k subsample, 10k train / 20k pool."""
    if len(y) > 30000:
        X, _, y, _ = train_test_split(X, y, train_size=30000, random_state=seed, stratify=y)
        Xtr, Xpool, ytr, ypool = train_test_split(X, y, test_size=2/3, random_state=seed, stratify=y)
    else:
        Xtr, Xpool, ytr, ypool = train_test_split(X, y, test_size=0.5, random_state=seed, stratify=y)
    rng = np.random.default_rng(seed); C = []
    for fam, m in configs(rng):
        m.fit(Xtr, ytr); C.append(m.predict(Xpool) == ypool)
    return np.array(C, dtype=np.int8)              # (N_CONF, Npool)

def _covtype(return_X_y=True):
    from sklearn.datasets import fetch_covtype
    return fetch_covtype(return_X_y=True)

LOADERS = {'digits': load_digits, 'breast_cancer': load_breast_cancer, 'covtype': _covtype}
DATA = os.environ.get('PAPERC_DATA', 'digits,breast_cancer').split(',')
SUFFIX = '' if DATA == ['digits', 'breast_cancer'] else '_' + '_'.join(DATA)
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paperC_cache')

def datasets():
    """Yield (name, correctness matrix); matrices are cached in paperC_cache/<name>.npy."""
    os.makedirs(CACHE, exist_ok=True)
    for d in DATA:
        f = os.path.join(CACHE, d + '.npy')
        if os.path.exists(f): C = np.load(f)
        else:
            t = time.time(); X, y = LOADERS[d](return_X_y=True); C = correctness(d, X, y); np.save(f, C)
            print(f"[{d}: trained {len(C)} configs in {time.time()-t:.0f}s]", flush=True)
        yield d, C

def kernel(q, N, m, others, k):
    """Exact E[eps * P(retained | eps)] for eps = Hypergeom subsample mean - q, given the other
    fielded configurations' scores. Ties are broken uniformly at random, so a score tied with
    e others when a slots remain is retained with probability min(1, a/(e+1))."""
    K = int(round(q * N)); x = np.arange(max(0, m - (N - K)), min(K, m) + 1)
    p = hypergeom.pmf(x, N, K, m); v = x / m; eps = v - K / N
    above = (others[None, :] > v[:, None] + 1e-12).sum(1)
    tied = (np.abs(others[None, :] - v[:, None]) <= 1e-12).sum(1)
    slots = k - above
    rho = np.where(slots <= 0, 0.0, np.minimum(1.0, np.maximum(slots, 0) / (tied + 1)))
    return float((eps * p * rho).sum())

def halving(C, m0, regime, rng, predict):
    n, N = C.shape; q = C.mean(1); alive = np.arange(n); r = 0; rounds = []
    while len(alive) > 1:
        m = min(N, m0 * ETA**r); k = int(np.ceil(len(alive) / ETA))
        if regime == 'shared':
            idx = rng.choice(N, m, replace=False); s = C[alive][:, idx].mean(1)
        else:
            s = np.array([C[j, rng.choice(N, m, replace=False)].mean() for j in alive])
        keep = np.argsort(-(s + rng.uniform(0, 1e-9, len(s))))[:k]   # random tie-break
        rec = dict(r=r, m=m, fielded=len(alive), k=k, M1=s.mean(), lat_field=q[alive].mean(),
                   M2=s[keep].mean(), M3=q[alive[keep]].mean())
        if predict and m < N:
            pred = sum(kernel(q[j], N, m, np.delete(s, i), k) for i, j in enumerate(alive))
            rec['pred'] = pred / k
        rounds.append(rec); alive = alive[keep]; r += 1
    return rounds, s[keep][0] if len(keep) else np.nan, q[alive[0]]

if __name__ == '__main__':
    t0 = time.time(); res = {}
    for dname, C in datasets():
        C = C
        q = C.mean(1); N = C.shape[1]
        print(f"\n{dname}: pool {N}, true accuracy of 81 configs: min {q.min():.3f} median {np.median(q):.3f} "
              f"max {q.max():.3f}  (best {np.sort(q)[-3:]})", flush=True)
        for m0 in (10, 30):
            for regime in ('indep', 'shared'):
                rng = np.random.default_rng(1000 + m0); R = []; W = []
                for _ in range(RUNS):
                    rr, rep, tru = halving(C, m0, regime, rng, predict=(regime == 'indep'))
                    R.append(rr); W.append((rep, tru))
                W = np.array(W); nr = max(len(x) for x in R)
                rows = []
                for r in range(nr):
                    Z = [x[r] for x in R if len(x) > r]
                    row = {k: float(np.mean([z[k] for z in Z])) for k in Z[0] if k != 'r'}
                    row['bias'] = row['M2'] - row['M3']
                    row['bias_se'] = float(np.std([z['M2'] - z['M3'] for z in Z], ddof=1) / np.sqrt(len(Z)))
                    rows.append(row)
                rep_bias = W[:, 0] - W[:, 1]
                summ = dict(reported=float(W[:, 0].mean()), winner_true=float(W[:, 1].mean()),
                            reported_bias=float(rep_bias.mean()), reported_bias_se=float(rep_bias.std(ddof=1) / np.sqrt(RUNS)),
                            best_true=float(q.max()), regret=float(q.max() - W[:, 1].mean()), rounds=rows)
                res[f"{dname}|m0={m0}|{regime}"] = summ
                print(f"  m0={m0:<3} {regime:<6} reported {summ['reported']:.4f}  winner true {summ['winner_true']:.4f}  "
                      f"bias {summ['reported_bias']:+.4f}±{1.96*summ['reported_bias_se']:.4f}  "
                      f"(regret vs best config {summ['regret']:.4f})", flush=True)
                for row in rows:
                    print(f"      m={int(row['m']):>4} {int(row['fielded']):>2}->{int(row['k']):<2} bias {row['bias']:+.4f}±{1.96*row['bias_se']:.4f}"
                          + (f"  pred {row['pred']:+.4f}  ratio {row['pred']/row['bias']:.3f}" if 'pred' in row and row['bias'] > 1e-4 else ''),
                          flush=True)
        # one-shot selection: score all 81 once on one validation sample of size m, report the
        # winner's score on that same sample (what best_score_ / a tuning table reports)
        for m in [x for x in (50, 100, 300, 1000) if x < N]:
            for regime in ('indep', 'shared'):
                rng = np.random.default_rng(2000 + m); B = []; Pp = []
                for _ in range(RUNS):
                    if regime == 'shared':
                        idx = rng.choice(N, m, replace=False); sc = C[:, idx].mean(1)
                    else:
                        sc = np.array([C[j, rng.choice(N, m, replace=False)].mean() for j in range(len(q))])
                    w = np.argmax(sc + rng.uniform(0, 1e-9, len(sc))); B.append((sc[w], q[w]))
                    if regime == 'indep':
                        Pp.append(sum(kernel(q[j], N, m, np.delete(sc, j), 1) for j in range(len(q))))
                B = np.array(B); b = B[:, 0] - B[:, 1]
                summ = dict(reported=float(B[:, 0].mean()), winner_true=float(B[:, 1].mean()),
                            reported_bias=float(b.mean()), reported_bias_se=float(b.std(ddof=1) / np.sqrt(RUNS)),
                            regret=float(q.max() - B[:, 1].mean()), pred=float(np.mean(Pp)) if Pp else None)
                res[f"{dname}|oneshot m={m}|{regime}"] = summ
                print(f"  one-shot m={m:<4}{regime:<6} reported {summ['reported']:.4f}  winner true {summ['winner_true']:.4f}  "
                      f"bias {summ['reported_bias']:+.4f}±{1.96*summ['reported_bias_se']:.4f}  regret {summ['regret']:.4f}"
                      + (f"  pred {summ['pred']:+.4f} ratio {summ['pred']/summ['reported_bias']:.3f}" if Pp else ''), flush=True)
    OUT = _out('paperC_halving_results.json'); json.dump(res, open(OUT, 'w'), indent=1)
    print(f"elapsed {time.time()-t0:.0f}s -> {OUT}")
