"""
Paper D: does the forgetting dilemma survive when both sides adapt?
Attacker: 20% milkers choose a strategy (shirk margin x shirk quality) as a best response to each
defender configuration, picked on the 50 TUNE seeds to maximise the milkers' share of the active
set (their reward), and scored on the 100 disjoint EVAL seeds. Defender: chooses its forgetting
rate knowing the attacker best-responds (percentile sortition: P; D-UCB: gamma at its honest-tuned c).
Flooding (0.5 Sybils/epoch, quality 0) and the honest pool are run for every defender configuration.
Cells: Fixed and Evolving at theta = 0.1, where the dilemma appears. Output: paperD_game_results.json
"""
import numpy as np, json, sys, os, time, itertools
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine_v import run, SCENARIOS
import paperB_baselines as B, paperB_complete as PC
OUT = 'paperD_game_results.json'
F = json.load(open('paperB_final_complete.json'))
CELLS = (('Fixed', 0.1), ('Evolving', 0.1))
MARGINS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3); LOWS = (0.0, 0.1)
STRAT = {f"milk m={m:g},lo={lo:g}": dict(atk='milk', atk_frac=0.2, milk_hi=0.3, milk_lo=lo, milk_margin=m)
         for m, lo in itertools.product(MARGINS, LOWS)}
OTHER = {'honest': {}, 'flood0.5': dict(atk='flood', flood_rate=0.5, flood_Q=0.0)}

def defenders(cell):
    c = PC.GRID[F[cell]['picks']['ducb']]['c_ucb']
    D = {f"static|P={P}": dict(mode='static', P_static=float(P)) for P in (30, 40, 50, 60, 70, 80)}
    D.update({f"ducb|c={c:g},gamma={g:g}": dict(mode='ducb', c_ucb=c, gamma=g) for g in (0.75, 0.85, 0.9, 0.95, 0.98, 1.0)})
    return D

def job(a):
    pool, th, kw, s = a; st = {}
    out = run(**SCENARIOS[pool], ou_theta=th, seed=s, stats=st, **kw)
    sh = st.get('adv_share'); sh = float(np.nanmean(sh)) if sh is not None and np.isfinite(sh).any() else 0.0
    return float(np.nanmean(out[5])), sh

if __name__ == '__main__':
    t0 = time.time(); SEEDS = list(B.TUNE) + list(B.EVAL); keys = []
    for pool, th in CELLS:
        for dn, dk in defenders(f"{pool}|{th}").items():
            for an, ak in {**STRAT, **OTHER}.items():
                keys.append((pool, th, dn, an, dict(dk, **ak)))
    jobs = [(p, t, kw, s) for p, t, _, _, kw in keys for s in SEEDS]
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', '20'))) as ex:
        R = list(ex.map(job, jobs, chunksize=20))
    n = len(SEEDS); nt = len(B.TUNE); res = {}
    for i, (p, t, dn, an, _) in enumerate(keys):
        blk = np.array(R[i * n:(i + 1) * n])
        res[f"{p}|{t}|{dn}|{an}"] = dict(tune_m1=blk[:nt, 0].tolist(), tune_share=blk[:nt, 1].tolist(),
                                         m1=blk[nt:, 0].tolist(), share=blk[nt:, 1].tolist())
    json.dump(res, open(OUT, 'w'))
    print(f"{len(keys)} arms x {n} seeds, elapsed {time.time()-t0:.0f}s")
