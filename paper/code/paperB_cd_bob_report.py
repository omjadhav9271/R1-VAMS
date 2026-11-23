"""
Report for paperB_cd_bob.py (no simulation).

Per cell: change-detection UCB and Bandit-over-Bandits (picked on TUNE seeds) against the paper's
tuned percentile sortition and against D-UCB (paperB_final_complete.json picks), paired on the
same EVAL seeds, Holm over these 48 comparisons. Then leave-one-cell-out deployment (as
paperB_robust.py) with the two new families added. Writes paperB_cd_bob_summary.json and prints
every number the paper quotes.
"""
import json, sys, numpy as np
sys.stdout.reconfigure(encoding='utf-8')
from collections import Counter
from stats_util import paired, tost_paired
from paperB_final import holm
import paperB_baselines as B, paperB_complete as PC

R = json.load(open(PC.OUT)); X = json.load(open('paperB_cd_bob_results.json'))
F = json.load(open('paperB_final_complete.json'))
CELLS = sorted(R, key=lambda c: (float(c.split('|')[1]), c)); NEW = ('cducb', 'bob')

def cmp(a, b):
    _, p, dz = paired(a, b); tp, m, lo, hi = tost_paired(a, b, B.EPS)
    return dict(diff=m, ci=[lo, hi], p=p, tost=tp)
def verdict(c, pa): return ('WIN' if c['diff'] > 0 else 'LOSS') if pa < 0.05 else ('equiv' if c['tost'] < 0.05 else 'inconc')

res = {}
for cell in CELLS:
    S = np.array(R[cell]['eval'][F[cell]['picks']['static']]); D = np.array(R[cell]['eval'][F[cell]['picks']['ducb']])
    for f in NEW:
        x = np.array(X[cell]['eval'][X[cell]['best'][f]])
        res[(cell, f, 'static')] = cmp(x, S); res[(cell, f, 'ducb')] = cmp(x, D)
adj = dict(zip(res, holm(np.array([r['p'] for r in res.values()]))))
print("Per cell, % of the cell's static-over-random gap (verdict, Holm over 48):")
summ = {}
for cell in CELLS:
    g = F[cell]['gap']; line = f"{cell:<16}"
    for f in NEW:
        a, b = res[(cell, f, 'static')], res[(cell, f, 'ducb')]
        va, vb = verdict(a, adj[(cell, f, 'static')]), verdict(b, adj[(cell, f, 'ducb')])
        line += f" {f}={X[cell]['best'][f].split('|')[1]:<22} vs static {100*a['diff']/g:+6.1f}({va[:3]}) vs D-UCB {100*b['diff']/g:+6.1f}({vb[:3]}) |"
        summ.setdefault(cell, {})[f] = dict(pick=X[cell]['best'][f], vs_static=dict(a, pct=100*a['diff']/g, verdict=va),
                                            vs_ducb=dict(b, pct=100*b['diff']/g, verdict=vb))
    print(line)
for f in NEW:
    for ref in ('static', 'ducb'):
        v = [summ[c][f]['vs_' + ref]['verdict'] for c in CELLS]
        t = lambda v: "/".join(str(v.count(x)) for x in ('WIN', 'LOSS', 'equiv', 'inconc'))
        print(f"  {f} vs {ref:<6} W/L/eq/? all {t(v)}   no drift {t(v[:4])}   drift {t(v[4:])}")

# leave-one-cell-out with the new families
M = {c: {**{k: np.array(v) for k, v in R[c]['tune'].items()}, **{k: np.array(v) for k, v in X[c]['tune'].items()}} for c in CELLS}
best = {c: max(v.mean() for v in M[c].values()) for c in CELLS}
regret = {c: {k: 100 * (best[c] - v.mean()) / R[c]['gap'] for k, v in M[c].items()} for c in CELLS}
FAMS = ['static', 'ucb', 'ducb', 'swucb', 'ts', 'cducb', 'bob']
pick = {}
for h in CELLS:
    o = [c for c in CELLS if c != h]
    for f in FAMS:
        ks = [k for k in M[h] if k.startswith(f + '|')]
        pick[(h, f)] = min(ks, key=lambda k: np.mean([regret[c][k] for c in o]))
dres = {(h, f): cmp(M[h][pick[(h, f)]], M[h][pick[(h, 'static')]]) for h in CELLS for f in FAMS if f != 'static'}
dadj = dict(zip(dres, holm(np.array([r['p'] for r in dres.values()]))))
print("\nLeave-one-cell-out (regret % of gap; vs static on held-out cell's 50 tune seeds, Holm over all):")
dep = {}
for f in FAMS:
    rg = [regret[h][pick[(h, f)]] for h in CELLS]
    line = f"  {f:<7} mean {np.mean(rg):5.1f} worst {max(rg):5.1f}  picks {Counter(pick[(h, f)].split('|')[1] for h in CELLS).most_common(2)}"
    if f != 'static':
        v = [verdict(dres[(h, f)], dadj[(h, f)]) for h in CELLS]
        line += f"  W/L/eq/? {v.count('WIN')}/{v.count('LOSS')}/{v.count('equiv')}/{v.count('inconc')}"
        dep[f] = dict(mean=float(np.mean(rg)), worst=float(max(rg)), verdicts=v)
    else:
        dep[f] = dict(mean=float(np.mean(rg)), worst=float(max(rg)))
    print(line)
json.dump(dict(cells=summ, deploy=dep), open('paperB_cd_bob_summary.json', 'w'), indent=1)

# ---------------- Table: the two additional baselines ----------------
import os
TAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paperB', 'tables')
NAME = {'static': 'static', 'ducb': 'D-UCB', 'cducb': 'CD-UCB', 'bob': 'BoB'}
def wl(v): return '/'.join(str(v.count(x)) for x in ('WIN', 'LOSS', 'equiv', 'inconc'))
L = [r'\begin{tabular}{lcccccc}', r'\toprule',
     r' & \multicolumn{2}{c}{vs static} & \multicolumn{2}{c}{vs D-UCB} & \multicolumn{2}{c}{one config.}\\',
     r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
     r'Rule & $\theta=0$ & $\theta>0$ & $\theta=0$ & $\theta>0$ & mean & worst\\', r'\midrule']
for f in NEW:
    cells = []
    for ref in ('static', 'ducb'):
        v = [summ[c][f]['vs_' + ref]['verdict'] for c in CELLS]
        cells += [wl(v[:4]), wl(v[4:])]
    L.append(f"{NAME[f]} & " + ' & '.join(cells) + f" & ${dep[f]['mean']:.1f}$ & ${dep[f]['worst']:.1f}$" + r'\\')
L.append(r'\midrule')
for f in ('static', 'ducb'):
    L.append(f"{NAME[f]} & \\multicolumn{{4}}{{c}}{{}} & ${dep[f]['mean']:.1f}$ & ${dep[f]['worst']:.1f}$" + r'\\')
L += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(TAB, 'baselines.tex'), 'w').write('\n'.join(L) + '\n')
print("wrote tables/baselines.tex")
