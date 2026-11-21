"""
Paper D: is the copycat residual (copy 20% + dedup vs a fully honest pool) just a smaller honest pool?
Compares copy+dedup with an honest pool of 80% of the initial size, same EVAL seeds.
Output: paperD_smallpool_results.json
"""
import numpy as np, json, sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
from engine_v import run, SCENARIOS
import paperB_baselines as B, paperB_complete as PC
F=json.load(open('paperB_final_complete.json'))
R=json.load(open('paperD_attacks_results.json'))
def job(a):
    pool,th,r,s=a; kw=PC.GRID[F[f"{pool}|{th}"]['picks'][r]]; sc=dict(SCENARIOS[pool]); sc['Ninit']=int(round(0.8*sc['Ninit']))
    return float(np.nanmean(run(**sc,ou_theta=th,seed=s,**kw)[5]))
if __name__=='__main__':
    out={}
    for pool,th in (('Fixed',0.0),('Fixed',0.1),('Evolving',0.0)):
        for r in ('static','ducb'):
            with ProcessPoolExecutor(4) as ex: small=np.array(list(ex.map(job,[(pool,th,r,s) for s in B.EVAL])))
            c=f"{pool}|{th}"; base=np.array(R[f"{c}|{r}|none"]['m1']); dd=np.array(R[f"{c}|{r}|copy0.2+dedup"]['m1']); g=F[c]['gap']
            out[f"{c}|{r}"]=dict(dedup_vs_full=100*(dd-base).mean()/g, small_vs_full=100*(small-base).mean()/g, dedup_vs_small=100*(dd-small).mean()/g, se=100*(dd-small).std(ddof=1)/g/np.sqrt(len(small)))
            print(f"{c:<13}{r:<7} copy+dedup vs full honest {100*(dd-base).mean()/g:+6.1f}%  80%-size honest pool vs full {100*(small-base).mean()/g:+6.1f}%  copy+dedup vs 80% pool {100*(dd-small).mean()/g:+6.1f}% (sd of diff {100*(dd-small).std()/g/10:.1f})")
    json.dump(out,open('paperD_smallpool_results.json','w'),indent=1)
