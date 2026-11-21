"""
Paper D main experiment: strategic attacks x selection rules x defences.

Each rule keeps the configuration it was tuned to on honest pools in Paper B
(paperB_final_complete.json picks for that pool and drift rate): the defender does not tune
against the attack. Pools Fixed and Evolving, drift theta in {0, 0.02, 0.1}; 100 EVAL seeds,
paired across every arm of a cell. Attacks (see paperD_engine_patch.py):
  milk  : 20% adaptive milkers (work at milk_hi = mu_Q + sigma_Q, shirk at 0), margin in {.02,.05,.1}
  flood : Sybils of quality 0 at rate in {0.1, 0.5, 2} per epoch
  copy  : 10% / 20% copycats
Defences: evict (asymmetric forgetting: evict_n=5, evict_gap=0.1), dedup (dedup_d=3), and the
newcomer prior n0=30 of Paper B for flooding.
Records per run: M1 (all fielded observations), honest M1, attackers' share of the selected set.
Output: paperD_attacks_results.json  {cell|rule|arm: {m1:[...], hon:[...], share:[...]}}
"""
import numpy as np, json, sys, os, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding='utf-8')
from engine_v import run, SCENARIOS
import paperB_baselines as B, paperB_complete as PC

OUT = 'paperD_attacks_results.json'
POOLS = ('Fixed', 'Evolving'); THETAS = (0.0, 0.02, 0.1); RULES = ('static', 'ucb', 'ducb', 'ts')
EV = dict(evict_n=5, evict_gap=0.1); DD = dict(dedup_d=3)
ARMS = {'none': {}, 'none+evict': EV, 'none+dedup': DD}
for m in (0.02, 0.05, 0.1):
    ARMS[f'milk{m:g}'] = dict(atk='milk', atk_frac=0.2, milk_hi=0.3, milk_lo=0.0, milk_margin=m)
    ARMS[f'milk{m:g}+evict'] = dict(ARMS[f'milk{m:g}'], **EV)
for r in (0.1, 0.5, 2.0):
    ARMS[f'flood{r:g}'] = dict(atk='flood', flood_rate=r, flood_Q=0.0)
    ARMS[f'flood{r:g}+evict'] = dict(ARMS[f'flood{r:g}'], **EV)
    ARMS[f'flood{r:g}+n0'] = dict(ARMS[f'flood{r:g}'], prior_n0=30)
for f in (0.1, 0.2):
    ARMS[f'copy{f:g}'] = dict(atk='copy', atk_frac=f, flood_Q=0.0)
    ARMS[f'copy{f:g}+dedup'] = dict(ARMS[f'copy{f:g}'], **DD)

def picks():
    F = json.load(open('paperB_final_complete.json')); G = PC.GRID
    return {c: {r: (F[c]['picks'][r], G[F[c]['picks'][r]]) for r in RULES} for c in F}

def job(a):
    pool, th, kw, s = a; st = {}
    out = run(**SCENARIOS[pool], ou_theta=th, seed=s, stats=st, **kw)
    sh = st['adv_share']; ho = st.get('obs_honest')
    return (float(np.nanmean(out[5])),
            float(np.nanmean(ho)) if ho is not None and np.isfinite(ho).any() else float(np.nanmean(out[5])),
            float(np.nanmean(sh)) if np.isfinite(sh).any() else 0.0)

if __name__ == '__main__':
    t0 = time.time(); P = picks(); res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    jobs, keys = [], []
    for pool in POOLS:
        for th in THETAS:
            cell = f"{pool}|{th}"
            for r in RULES:
                pk, kw = P[cell][r]
                for arm, akw in ARMS.items():
                    k = f"{cell}|{r}|{arm}"
                    if k in res: continue
                    keys.append((k, pk)); jobs += [(pool, th, dict(kw, **akw), s) for s in B.EVAL]
    print(f"{len(keys)} settings x {len(B.EVAL)} seeds", flush=True)
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', '20'))) as ex:
        R = list(ex.map(job, jobs, chunksize=20))
    n = len(B.EVAL)
    for i, (k, pk) in enumerate(keys):
        blk = np.array(R[i * n:(i + 1) * n])
        res[k] = dict(pick=pk, m1=blk[:, 0].tolist(), hon=blk[:, 1].tolist(), share=blk[:, 2].tolist())
    json.dump(res, open(OUT, 'w'))
    print(f"elapsed {time.time()-t0:.0f}s -> {OUT}", flush=True)
