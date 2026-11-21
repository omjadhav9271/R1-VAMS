"""
Paper D: check of the Sybil-staleness proposition (no engine change).

Proposition: a rule that re-examines every identity at least once per tau epochs spends at least
S/tau slots per epoch on S Sybils, so their share of the selected set is >= S/(tau N_act).
Under flooding at rate r with geometric lifetimes (attrition p), the expected number of Sybils
alive at epoch t is S(t) = r * sum_{u<t} (1-p)^u. The effective re-examination period
    tau_eff(t) = S(t) / (share(t) * N_act)
is then a property of the RULE: if the proposition's mechanism is what drives flooding, tau_eff
should be about the same at every flooding rate until the share saturates.

Rules keep Paper B's honest-tuned picks at theta=0.1 (drift). 40 EVAL seeds per setting; share(t)
is averaged over seeds and over 50-epoch windows. Output: paperD_staleness_results.json
"""
import numpy as np, json, sys, os
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding='utf-8')
from engine_v import run, SCENARIOS
import paperB_baselines as B, paperB_complete as PC
F = json.load(open('paperB_final_complete.json'))
RULES = ('static', 'ucb', 'ducb', 'ts'); RATES = (0.1, 0.5, 2.0); POOLS = ('Fixed', 'Evolving'); TH = 0.1
SEEDS = B.EVAL[:40]; WIN = 50

def job(a):
    pool, r, rate, s = a
    kw = PC.GRID[F[f"{pool}|{TH}"]['picks'][r]]; st = {}
    run(**SCENARIOS[pool], ou_theta=TH, seed=s, stats=st, atk='flood', flood_rate=rate, flood_Q=0.0, **kw)
    return st['adv_share']

if __name__ == '__main__':
    jobs = [(p, r, rate, s) for p in POOLS for r in RULES for rate in RATES for s in SEEDS]
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', '4'))) as ex:
        R = list(ex.map(job, jobs, chunksize=10))
    out = {}; i = 0
    for p in POOLS:
        sc = SCENARIOS[p]; pa = max(sc['pattr'], 1e-15); N = sc['Nact']
        t = np.arange(1000); S = np.array([sum((1 - pa) ** u for u in range(k)) for k in range(1, 1001)])
        print(f"\n{p} (theta={TH}), tau_eff = S(t)/(share*N_act) in windows of {WIN} epochs; share in % at the end")
        for r in RULES:
            line = f"  {r:<7}"
            for rate in RATES:
                sh = np.nanmean(np.array(R[i:i + len(SEEDS)]), axis=0); i += len(SEEDS)
                w = np.arange(WIN, 1000, WIN)
                tau = [rate * S[k - 1] / (np.nanmean(sh[k - WIN:k]) * N) for k in w if np.nanmean(sh[k - WIN:k]) > 1e-3]
                late = [x for x, k in zip(tau, w) if k >= 300]
                out[f"{p}|{r}|{rate}"] = dict(share=[float(x) for x in sh], S=[float(rate * x) for x in S], N=N,
                                              share_end=float(np.nanmean(sh[-WIN:])), tau_windows=[float(x) for x in tau],
                                              tau_late_median=float(np.median(late)) if late else None)
                line += f" | rate {rate:g}: share {100*np.nanmean(sh[-WIN:]):5.1f}%  tau_eff(t>=300) median {np.median(late) if late else float('nan'):7.1f}"
            print(line)
    json.dump(out, open('paperD_staleness_results.json', 'w'), indent=1)
