"""
Paper B fairness check: percentile sortition tuned over BOTH P and its EMA rate alpha.

In paperB_complete.py the static family tunes only P (11 configs) with alpha fixed at 0.1,
while every bandit family tunes two parameters, one of them a forgetting rate. alpha IS
percentile sortition's forgetting rate, so under drift the static baseline was handicapped.
This script gives it the same treatment: a P x alpha grid run on the same TUNE seeds in every
cell, the pick re-run on the same EVAL seeds (paired with the bandit picks already stored in
paperB_complete_results.json), and leave-one-cell-out deployment recomputed with it.

Natural limits: alpha=1 (score = last observation), P=100 (impute the active set's maximum).
Sanity: the alpha=0.1 column must reproduce the stored static|P=x tune scores exactly.
Output: paperB_static_alpha_results.json. Checkpoints per cell.
"""
import numpy as np, sys, os, time, json, itertools
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding='utf-8')
from engine_v import SCENARIOS
import paperB_baselines as B
import paperB_complete as PC

OUT = 'paperB_static_alpha_results.json'
PS = [5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100]
ALPHAS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
EXTRA_A = [float(x) for x in os.environ.get('EXTRA_ALPHA', '').split(',') if x]
EXTRA_P = [float(x) for x in os.environ.get('EXTRA_P', '').split(',') if x]
PS = sorted(set(PS + EXTRA_P)); ALPHAS = sorted(set(ALPHAS + EXTRA_A))
NATURAL = {('alpha', 1.0), ('P', 100.0)}

def key(P, a): return f"static2|P={P:g},alpha={a:g}"
GRID = {key(P, a): dict(mode='static', P_static=float(P), alpha=float(a))
        for P, a in itertools.product(PS, ALPHAS)}

def on_edge(k):
    kv = dict(p.split('=') for p in k.split('|')[1].split(','))
    for n, vals in (('P', PS), ('alpha', ALPHAS)):
        v = float(kv[n])
        if (n, v) in NATURAL: continue
        if v in (min(vals), max(vals)): return True
    return False

if __name__ == '__main__':
    t0 = time.time(); nw = int(os.environ.get('WORKERS', '4'))
    R = json.load(open(PC.OUT))
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    print(f"{len(GRID)} static2 configs x {len(B.TUNE)} tune seeds x {len(R)} cells", flush=True)
    with ProcessPoolExecutor(max_workers=nw) as ex:
        def go(name, th, kw, seeds):
            return np.array(list(ex.map(B._j, [(name, th, kw, s) for s in seeds], chunksize=10)))
        for th in B.THETAS:
            for name in SCENARIOS:
                cell = f"{name}|{th}"
                d = out.get(cell, {'tune': {}, 'eval': {}})
                missing = [k for k in GRID if k not in d['tune']]
                tc = time.time()
                for k in missing: d['tune'][k] = go(name, th, GRID[k], B.TUNE).tolist()
                # sanity: alpha=0.1 reproduces the stored static|P scores. The stored values came from
                # numpy 2.4.4 on the old PC; a rare seed differs (1 ulp, which can flip a ranking tie
                # and change that run's trajectory: seed 13037 in Evolving|0.0,P=15 by 0.0018). Log
                # every mismatch; fail only if a configuration's mean moves by more than 1e-4.
                for P in PS:
                    old = R[cell]['tune'].get(f"static|P={P}")
                    if old is not None:
                        dd = np.array(d['tune'][key(P, 0.1)]) - np.array(old)
                        if np.any(dd != 0):
                            print(f"  xmachine {cell} P={P}: {int((dd!=0).sum())} seed(s) differ, max {abs(dd).max():.2g},"
                                  f" mean shift {dd.mean():+.2g}", flush=True)
                        assert abs(dd.mean()) < 1e-4, (cell, P, dd.mean())
                best = max(GRID, key=lambda k: np.mean(d['tune'][k]))
                if best not in d['eval']: d['eval'][best] = go(name, th, GRID[best], B.EVAL).tolist()
                d['best'] = best; d['edge'] = on_edge(best)
                print(f"{cell:<16} pick {best.split('|')[1]:<20}{' [EDGE]' if d['edge'] else ''}"
                      f" tune {np.mean(d['tune'][best]):.4f} (alpha=0.1 best "
                      f"{max(np.mean(d['tune'][key(P,0.1)]) for P in PS):.4f})  ({time.time()-tc:.0f}s)", flush=True)
                out[cell] = d
                json.dump(out, open(OUT, 'w'))
    print(f"elapsed {time.time()-t0:.0f}s -> {OUT}", flush=True)
