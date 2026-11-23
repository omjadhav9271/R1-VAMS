"""
Paper D: an adaptive copier that adds noise to evade exact-match duplicate detection, and a
tolerant detector. The copier submits target + N(0, copy_eps^2): in expectation it loses nothing.
Detectors: exact (tol 1e-6, 3 consecutive matches with the same nearest neighbour) and pairwise
(paperD_engine_patch3.py: any pair within tol 0.05 or 0.1 for 10 consecutive epochs). A first
version of the tolerant detector tracked nearest neighbours only; it was inert against clusters of
copiers (the neighbour changes every epoch) and was replaced by the pairwise one. Honest pairs differ by ~N(0, 2V^2), so tolerant
detection must use long runs to keep false removals negligible; its cost on an honest pool is
measured directly. Rules keep Paper B's honest-tuned picks; 100 EVAL seeds, paired.
Output: paperD_evasion_results.json
"""
import numpy as np, json, sys, os, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding='utf-8')
from engine_v import run, SCENARIOS
import paperB_baselines as B, paperB_complete as PC
F = json.load(open('paperB_final_complete.json'))
CELLS = (('Fixed', 0.0), ('Fixed', 0.1), ('Evolving', 0.0), ('Evolving', 0.1)); RULES = ('static', 'ducb')
DET = {'none': {}, 'exact': dict(dedup_d=3, dedup_tol=1e-6),
       'pair.05': dict(dedup_d=10, dedup_tol=0.05, dedup_pair=True),
       'pair.1': dict(dedup_d=10, dedup_tol=0.1, dedup_pair=True)}
EPS = (0.0, 0.01, 0.02, 0.05, 0.1)

def job(a):
    pool, th, r, eps, det, s = a; st = {}
    kw = dict(PC.GRID[F[f"{pool}|{th}"]['picks'][r]], **DET[det])
    if eps is not None: kw.update(atk='copy', atk_frac=0.2, flood_Q=0.0, copy_eps=eps)
    out = run(**SCENARIOS[pool], ou_theta=th, seed=s, stats=st, **kw)
    sh = st['adv_share']
    return float(np.nanmean(out[5])), float(np.nanmean(sh)) if np.isfinite(sh).any() else 0.0

if __name__ == '__main__':
    t0 = time.time(); keys = []
    for pool, th in CELLS:
        for r in RULES:
            for det in DET:
                keys.append((pool, th, r, None, det))                      # honest pool: detector cost
                for eps in EPS:
                    if det != 'none' or eps == 0.0: keys.append((pool, th, r, eps, det))
    jobs = [k + (s,) for k in keys for s in B.EVAL]
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', '3'))) as ex:
        R = list(ex.map(job, jobs, chunksize=20))
    n = len(B.EVAL); res = {}
    for i, k in enumerate(keys):
        blk = np.array(R[i * n:(i + 1) * n]); res['|'.join(map(str, k))] = dict(m1=blk[:, 0].tolist(), share=blk[:, 1].tolist())
    json.dump(res, open('paperD_evasion_results.json', 'w'))
    for pool, th in CELLS:
        g = F[f"{pool}|{th}"]['gap']
        for r in RULES:
            base = np.array(res[f"{pool}|{th}|{r}|None|none"]['m1'])
            line = f"{pool}|{th} {r:<6} copy, no detector: share {100*np.mean(res[f'{pool}|{th}|{r}|0.0|none']['share']):.0f}% |"
            for det in ('exact', 'pair.05', 'pair.1'):
                cost = np.array(res[f"{pool}|{th}|{r}|None|{det}"]['m1']) - base
                line += f" {det}: cost {100*cost.mean()/g:+.1f}%±{196*cost.std(ddof=1)/np.sqrt(n)/g:.1f} share@eps " + \
                        "/".join(f"{100*np.mean(res[f'{pool}|{th}|{r}|{e}|{det}']['share']):.0f}" for e in EPS) + " |"
            print(line, flush=True)
    print(f"elapsed {time.time()-t0:.0f}s")
