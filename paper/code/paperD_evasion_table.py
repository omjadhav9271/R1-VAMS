"""
Paper D evasion table (no simulation): copycats' share of the active set against the copier's
added noise, for each detector, as the range over the 8 pool x drift x rule settings of
paperD_evasion_results.json; and each detector's cost on an honest pool (% of the gap, range),
with the number of settings in which that cost is significant (paired t, Holm over the 24
cost tests). Writes ../paperD/tables/evasion.tex and prints the prose numbers.
"""
import json, os, sys, numpy as np
sys.stdout.reconfigure(encoding='utf-8')
from stats_util import paired
from paperB_final import holm
H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(H, 'paperD_evasion_results.json'))); F = json.load(open(os.path.join(H, 'paperB_final_complete.json')))
CELLS = [('Fixed', 0.0), ('Fixed', 0.1), ('Evolving', 0.0), ('Evolving', 0.1)]; RULES = ('static', 'ducb')
EPS = (0.0, 0.01, 0.02, 0.05, 0.1); DET = [('none', 'none'), ('exact', 'exact match'), ('pair.05', 'pairwise, tol 0.05'), ('pair.1', 'pairwise, tol 0.1')]
sh = lambda c, r, e, d: 100 * np.mean(R[f"{c[0]}|{c[1]}|{r}|{e}|{d}"]['share'])
cost, ps = {}, {}
for d, _ in DET[1:]:
    for c in CELLS:
        for r in RULES:
            b = np.array(R[f"{c[0]}|{c[1]}|{r}|None|none"]['m1']); x = np.array(R[f"{c[0]}|{c[1]}|{r}|None|{d}"]['m1'])
            k = (d, c, r); cost[k] = 100 * (x - b).mean() / F[f"{c[0]}|{c[1]}"]['gap']
            ps[k] = paired(x, b)[1] if np.any(x != b) else 1.0
adj = dict(zip(ps, holm(np.array(list(ps.values())))))
L = [r'\begin{tabular}{l' + 'r' * len(EPS) + 'r}', r'\toprule',
     r'Detector & ' + ' & '.join(f'$\\epsilon={e:g}$' for e in EPS) + r' & honest cost\\', r'\midrule']
for d, name in DET:
    cells = []
    for e in EPS:
        if d == 'none' and e != 0.0: cells.append(''); continue
        v = [sh(c, r, e, d) for c in CELLS for r in RULES]; cells.append(f"{min(v):.0f}--{max(v):.0f}")
    if d == 'none': ct = '--'
    else:
        v = [cost[(d, c, r)] for c in CELLS for r in RULES]; nsig = sum(adj[(d, c, r)] < 0.05 for c in CELLS for r in RULES)
        z = lambda x: round(x, 1) + 0.0
        ct = f"{z(min(v)):+.1f} to {z(max(v)):+.1f} ({nsig}/8)".replace('-', '$-$')
        print(d, 'cost range', round(min(v), 1), round(max(v), 1), 'significant in', nsig, '/8', {f"{c}|{r}": round(cost[(d, c, r)], 1) for c in CELLS for r in RULES if adj[(d, c, r)] < 0.05})
    L.append(f"{name} & " + ' & '.join(cells) + f" & {ct}" + r'\\')
L += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(H, '..', 'paperD', 'tables', 'evasion.tex'), 'w').write('\n'.join(L) + '\n')
print(open(os.path.join(H, '..', 'paperD', 'tables', 'evasion.tex')).read())
