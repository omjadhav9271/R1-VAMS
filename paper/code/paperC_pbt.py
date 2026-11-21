"""
Paper C: the selection-conditioned bias in population-based training (PBT).

A population of POP neural nets (sklearn MLPClassifier, adam) trains on covtype (the same 10k
train / 20k pool split as paperC_halving.py). Every round each member trains one more epoch, is
scored on a validation sample of size M from the pool, and truncation selection runs: the bottom
quarter copies the weights of a random member of the top quarter and perturbs its learning rate
by x0.8 or x1.25 (exploit/explore, Jaderberg et al. 2017). The member reported each round is the
top scorer, with its validation score: the number a PBT dashboard or final report shows.

Truth = accuracy on the full 20k pool, computed for every member every round.
Regimes: indep (each member its own validation sample) and shared (one sample per round).
Prediction (indep): exact discrete pivotality for top-1 (kernel() of paperC_halving), tested
PAIRED per round: E[reported score - truth - prediction] = 0.
Output: paperC_pbt_results.json
"""
import numpy as np, json, sys, os, time, copy
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paperC_halving import kernel
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import warnings; warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

POP, ROUNDS, RUNS = 20, 30, int(os.environ.get('RUNS', '40'))
MS = [int(x) for x in os.environ.get('MS', '100,300').split(',')]
OUT = 'paperC_pbt_results.json'

def data():
    X, y = fetch_covtype(return_X_y=True)
    X, _, y, _ = train_test_split(X, y, train_size=30000, random_state=0, stratify=y)
    Xtr, Xp, ytr, yp = train_test_split(X, y, test_size=2/3, random_state=0, stratify=y)
    sc = StandardScaler().fit(Xtr); return sc.transform(Xtr), ytr, sc.transform(Xp), yp

def one_run(args):
    seed, M, regime = args
    Xtr, ytr, Xp, yp = data(); N = len(yp); classes = np.unique(ytr)
    rng = np.random.default_rng(seed)
    pop = [MLPClassifier(hidden_layer_sizes=(int(rng.choice([16, 32, 64])),),
                         learning_rate_init=float(10**rng.uniform(-4, -1.5)), random_state=int(rng.integers(1e6)))
           for _ in range(POP)]
    recs = []
    for r in range(ROUNDS):
        for m in pop:
            idx = rng.permutation(len(ytr))
            for b in range(0, len(idx), 500):
                m.partial_fit(Xtr[idx[b:b+500]], ytr[idx[b:b+500]], classes=classes)
        C = np.array([m.predict(Xp) == yp for m in pop], dtype=np.int8); q = C.mean(1)
        if regime == 'shared':
            v = rng.choice(N, M, replace=False); s = C[:, v].mean(1)
        else:
            s = np.array([C[j, rng.choice(N, M, replace=False)].mean() for j in range(POP)])
        order = np.argsort(-(s + rng.uniform(0, 1e-9, POP))); w = order[0]
        rec = dict(round=r, reported=float(s[w]), truth=float(q[w]), best_truth=float(q.max()),
                   mean_truth=float(q.mean()))
        if regime == 'indep':
            rec['pred'] = float(sum(kernel(q[j], N, M, np.delete(s, j), 1) for j in range(POP)))
        recs.append(rec)
        # truncation selection: bottom quarter <- copy of a random top-quarter member, perturbed lr
        nq = POP // 4
        for lo in order[-nq:]:
            hi = order[rng.integers(nq)]; pop[lo] = copy.deepcopy(pop[hi])
            f = float(rng.choice([0.8, 1.25])); pop[lo].learning_rate_init *= f
            if hasattr(pop[lo], '_optimizer'): pop[lo]._optimizer.learning_rate_init *= f
    return recs

if __name__ == '__main__':
    t0 = time.time(); nw = int(os.environ.get('WORKERS', '20')); res = {}
    data()                                                     # fetch once before forking
    with ProcessPoolExecutor(nw) as ex:
        for M in MS:
            for regime in ('indep', 'shared'):
                R = list(ex.map(one_run, [(50000 + i, M, regime) for i in range(RUNS)]))
                flat = [x for run in R for x in run[5:]]           # skip warm-up rounds
                b = np.array([x['reported'] - x['truth'] for x in flat])
                regret = np.array([x['best_truth'] - x['truth'] for x in flat])
                out = dict(M=M, regime=regime, n=len(flat), reported=float(np.mean([x['reported'] for x in flat])),
                           truth=float(np.mean([x['truth'] for x in flat])), bias=float(b.mean()),
                           bias_ci=float(1.96 * b.std(ddof=1) / np.sqrt(len(b))), regret=float(regret.mean()),
                           final_reported=float(np.mean([run[-1]['reported'] for run in R])),
                           final_truth=float(np.mean([run[-1]['truth'] for run in R])))
                line = (f"M={M:<4} {regime:<6} rounds {len(flat)}: reported {out['reported']:.4f} truth {out['truth']:.4f} "
                        f"bias {out['bias']:+.4f}±{out['bias_ci']:.4f} regret {out['regret']:.4f} | final round: "
                        f"reported {out['final_reported']:.4f} vs true {out['final_truth']:.4f}")
                if regime == 'indep':
                    d = b - np.array([x['pred'] for x in flat])
                    out.update(pred=float(np.mean([x['pred'] for x in flat])), paired_diff=float(d.mean()),
                               paired_ci=float(1.96 * d.std(ddof=1) / np.sqrt(len(d))))
                    line += f" | pred {out['pred']:+.4f}, paired diff {out['paired_diff']:+.4f}±{out['paired_ci']:.4f}"
                print(line, flush=True); res[f"M={M}|{regime}"] = out
                json.dump(res, open(OUT, 'w'), indent=1)
    print(f"elapsed {time.time()-t0:.0f}s -> {OUT}")
