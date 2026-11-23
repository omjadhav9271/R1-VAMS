"""
Paper B: the two non-stationary baselines reviewers expect, tuned under Paper B's protocol.

  cducb : change-detection UCB (per-participant two-window mean-shift test, M-UCB/CUSUM-UCB style)
          grid c x cd_w x cd_b
  bob   : Bandit-over-Bandits (EXP3 over D-UCB discounts, blocks of bob_H), grid c x H x restart
Same TUNE seeds (pick) and EVAL seeds (report, paired with the stored picks of
paperB_complete_results.json) in all 12 pool x drift cells. Natural limits: cd_b large = no
detection (D-UCB with gamma=1), restart in {0,1}. EXTRA_* env vars extend a grid; reruns fill only
missing configurations. Output: paperB_cd_bob_results.json
"""
import numpy as np, sys, os, time, json, itertools
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding='utf-8')
from engine_v import SCENARIOS
import paperB_baselines as B

OUT = 'paperB_cd_bob_results.json'
ext = lambda k: [float(x) for x in os.environ.get(k, '').split(',') if x]
CD_C = sorted(set([0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.4] + ext('EXTRA_CD_C')))
CD_W = sorted(set([6, 10, 20, 40] + [int(x) for x in ext('EXTRA_CD_W')]))
CD_B = sorted(set([0.1, 0.15, 0.2, 0.3, 0.5] + ext('EXTRA_CD_B')))
BOB_C = sorted(set([0.01, 0.02, 0.03, 0.05, 0.1, 0.2] + ext('EXTRA_BOB_C')))
BOB_H = sorted(set([10, 25, 50, 100, 200] + [int(x) for x in ext('EXTRA_BOB_H')]))
GRID = {}
for c, w, b in itertools.product(CD_C, CD_W, CD_B):
    GRID[f"cducb|c={c:g},w={w},b={b:g}"] = dict(mode='cducb', c_ucb=c, cd_w=w, cd_b=b)
for c, H, r in itertools.product(BOB_C, BOB_H, (0, 1)):
    GRID[f"bob|c={c:g},H={H},restart={r}"] = dict(mode='bob', c_ucb=c, bob_H=H, bob_restart=bool(r))
FAMS = ('cducb', 'bob')
# natural limits, not truncation: BoB with c=0 adds no exploration bonus; H=1 switches every epoch;
# change-detection window 1000 = run length, never fills, so no change is ever detected
NATURAL = {('bob', 'c', 0.0), ('bob', 'H', 1.0), ('cducb', 'w', 1000.0), ('cducb', 'w', 2.0)}   # w=2: halves of one observation, the smallest possible   # w=1000=Nepochs never fills: no detection
AXES = {'cducb': (('c', CD_C), ('w', CD_W), ('b', CD_B)), 'bob': (('c', BOB_C), ('H', BOB_H))}

def on_edge(k):
    fam = k.split('|')[0]; kv = dict(p.split('=') for p in k.split('|')[1].split(','))
    for n, vals in AXES[fam]:
        if (fam, n, float(kv[n])) in NATURAL: continue
        if len(vals) > 1 and float(kv[n]) in (min(vals), max(vals)): return True
    return False

if __name__ == '__main__':
    t0 = time.time(); nw = int(os.environ.get('WORKERS', '20'))
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    print(f"{len(GRID)} configs x {len(B.TUNE)} tune seeds x 12 cells", flush=True)
    with ProcessPoolExecutor(nw) as ex:
        def go(name, th, kw, seeds):
            return np.array(list(ex.map(B._j, [(name, th, kw, s) for s in seeds], chunksize=5)))
        for th in B.THETAS:
            for name in SCENARIOS:
                cell = f"{name}|{th}"; d = out.get(cell, {'tune': {}, 'eval': {}}); tc = time.time()
                for k in [k for k in GRID if k not in d['tune']]:
                    d['tune'][k] = go(name, th, GRID[k], B.TUNE).tolist()
                d['best'] = {}
                for f in FAMS:
                    best = max((k for k in GRID if k.startswith(f + '|')), key=lambda k: np.mean(d['tune'][k]))
                    # bitwise-identical tune results (e.g. a threshold the detector never reaches) are the
                    # same rule; among them take an interior configuration so the edge check is meaningful
                    ties = [k for k in GRID if k.startswith(f + '|') and d['tune'][k] == d['tune'][best]]
                    best = next((k for k in ties if not on_edge(k)), best)
                    if best not in d['eval']: d['eval'][best] = go(name, th, GRID[best], B.EVAL).tolist()
                    d['best'][f] = best
                print(f"{cell:<16} " + "  ".join(f"{f}: {d['best'][f].split('|')[1]}{' [EDGE]' if on_edge(d['best'][f]) else ''}"
                                                 f" ({np.mean(d['tune'][d['best'][f]]):.4f})" for f in FAMS)
                      + f"  ({time.time()-tc:.0f}s)", flush=True)
                out[cell] = d; json.dump(out, open(OUT, 'w'))
    print(f"elapsed {time.time()-t0:.0f}s -> {OUT}", flush=True)
