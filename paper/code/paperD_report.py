"""
Paper D analysis (no simulation). Reads paperD_attacks_results.json and paperB_final_complete.json.

For every cell (pool x drift) and rule:
  damage   = M1(attack) - M1(no attack), paired on the same seeds, as % of that cell's
             static-over-random gap (Paper B's unit)
  share    = attackers' mean share of the selected set
  defence  = M1(attack + defence) - M1(attack), paired, % of gap
  cost     = M1(no attack + defence) - M1(no attack), paired, % of gap (price on an honest pool)
All damage, defence and cost comparisons are Holm-adjusted together. Writes
../paperD/tables/*.tex and paperD_summary.json, and prints every number the prose quotes.
"""
import json, os, sys, numpy as np
sys.stdout.reconfigure(encoding='utf-8')
from stats_util import paired, tost_paired
from paperB_final import holm
H = os.path.dirname(os.path.abspath(__file__)); TAB = os.path.join(H, '..', 'paperD', 'tables'); os.makedirs(TAB, exist_ok=True)
R = json.load(open(os.path.join(H, 'paperD_attacks_results.json'))); F = json.load(open(os.path.join(H, 'paperB_final_complete.json')))
EPS = 0.005
CELLS = sorted({k.rsplit('|', 2)[0] for k in R}, key=lambda c: (c.split('|')[0] != 'Fixed', float(c.split('|')[1])))
RULES = ('static', 'ucb', 'ducb', 'ts'); RN = dict(static='Percentile', ucb='UCB', ducb='D-UCB', ts='TS')
A = lambda c, r, a: np.array(R[f"{c}|{r}|{a}"]['m1'])
SH = lambda c, r, a: float(np.mean(R[f"{c}|{r}|{a}"]['share']))
ATT = ['milk0.02', 'milk0.05', 'milk0.1', 'flood0.1', 'flood0.5', 'flood2', 'copy0.1', 'copy0.2']
DEF = {a: ('evict' if a.startswith(('milk', 'flood')) else 'dedup') for a in ATT}

def cmp(x, y):
    _, p, _ = paired(x, y); tp, m, lo, hi = tost_paired(x, y, EPS); return dict(diff=m, p=p, tost=tp, ci=[lo, hi])
C = {}
for c in CELLS:
    for r in RULES:
        base = A(c, r, 'none')
        for a in ATT:
            C[(c, r, a, 'damage')] = cmp(A(c, r, a), base)
            C[(c, r, a, 'defence')] = cmp(A(c, r, a + '+' + DEF[a]), A(c, r, a))
            C[(c, r, a, 'residual')] = cmp(A(c, r, a + '+' + DEF[a]), base)
            if a.startswith('flood'): C[(c, r, a, 'n0')] = cmp(A(c, r, a + '+n0'), A(c, r, a))
        for d in ('evict', 'dedup'):
            C[(c, r, d, 'cost')] = cmp(A(c, r, 'none+' + d), base)
adj = dict(zip(C, holm(np.array([v['p'] for v in C.values()]))))
def v(k): c = C[k]; return ('+' if c['diff'] > 0 else '-') if adj[k] < 0.05 else ('=' if c['tost'] < 0.05 else '?')
pct = lambda c, k: 100 * C[k]['diff'] / F[c]['gap']
print(f"{len(C)} comparisons Holm-adjusted together")

# ---- Table 1: attackers' share of the selected set and damage, no defence (theta=0 and 0.1, both pools)
show = [c for c in CELLS if c.split('|')[1] in ('0.0', '0.1')]
L = [r'\begin{tabular}{ll' + 'r' * len(ATT) + '}', r'\toprule',
     r'Cell & Rule & ' + ' & '.join([r'milk .02', r'milk .05', r'milk .1', r'flood .1', r'flood .5', r'flood 2', r'copy 10\%', r'copy 20\%']) + r'\\',
     r'\midrule']
for c in show:
    pool, th = c.split('|')
    for i, r in enumerate(RULES):
        cells = []
        for a in ATT:
            k = (c, r, a, 'damage'); s = SH(c, r, a)
            cells.append(f"{100*s:.0f} ({pct(c, k):+.0f}{v(k)})".replace('-', '$-$'))
        L.append((f"{pool}, $\\theta={float(th):g}$" if i == 0 else '') + f" & {RN[r]} & " + ' & '.join(cells) + r'\\')
    if c != show[-1]: L.append(r'\midrule')
L += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(TAB, 'attacks.tex'), 'w').write('\n'.join(L) + '\n')

# ---- Table 2: defences: attackers' share without -> with the defence, residual damage
#      (attack + defence vs no attack), and the defence's cost on an honest pool
M = lambda x: x.replace('-', '$-$')
L = [r'\begin{tabular}{llrrrrrr}', r'\toprule',
     r'Cell & Rule & \multicolumn{2}{c}{flood .5, evict} & \multicolumn{2}{c}{copy 20\%, dedup} & \multicolumn{2}{c}{cost, no attack}\\',
     r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}',
     r' & & share & residual & share & residual & evict & dedup\\', r'\midrule']
for c in CELLS:
    pool, th = c.split('|')
    for i, r in enumerate(RULES):
        k1, k2 = (c, r, 'flood0.5', 'residual'), (c, r, 'copy0.2', 'residual')
        ke, kd = (c, r, 'evict', 'cost'), (c, r, 'dedup', 'cost')
        L.append((f"{pool}, $\\theta={float(th):g}$" if i == 0 else '') + f" & {RN[r]} & "
                 + M(f"{100*SH(c, r, 'flood0.5'):.0f}$\\to${100*SH(c, r, 'flood0.5+evict'):.0f} & {pct(c, k1):+.0f}{v(k1)} & "
                     f"{100*SH(c, r, 'copy0.2'):.0f}$\\to${100*SH(c, r, 'copy0.2+dedup'):.0f} & {pct(c, k2):+.0f}{v(k2)} & "
                     f"{pct(c, ke):+.1f}{v(ke)} & {pct(c, kd):+.1f}{v(kd)}") + r'\\')
    if c != CELLS[-1]: L.append(r'\midrule')
L += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(TAB, 'defences.tex'), 'w').write('\n'.join(L) + '\n')

# ---- numbers for the prose
def rng_(f, rules, attacks, cells=CELLS):
    xs = [f(c, r, a) for c in cells for r in rules for a in attacks]; return f"{min(xs):.0f}--{max(xs):.0f}"
sh = lambda c, r, a: 100 * SH(c, r, a)
print("milk share, long memory (static,ucb):", rng_(sh, ('static', 'ucb'), ('milk0.05', 'milk0.1')))
print("milk share, forgetting (ducb,ts):   ", rng_(sh, ('ducb', 'ts'), ('milk0.05', 'milk0.1')))
print("flood0.5 share long memory:", rng_(sh, ('static', 'ucb'), ('flood0.5',)), " forgetting:", rng_(sh, ('ducb', 'ts'), ('flood0.5',)))
print("flood2 share long memory:", rng_(sh, ('static', 'ucb'), ('flood2',)), " forgetting:", rng_(sh, ('ducb', 'ts'), ('flood2',)))
print("flood0.5+evict share forgetting:", rng_(sh, ('ducb', 'ts'), ('flood0.5+evict',)))
print("flood0.5+n0 share forgetting:", rng_(sh, ('ducb', 'ts'), ('flood0.5+n0',)))
print("copy0.2 share:", rng_(sh, RULES, ('copy0.2',)), " +dedup:", rng_(sh, RULES, ('copy0.2+dedup',)))
print("copy damage % (M1 RISES):", rng_(lambda c, r, a: pct(c, (c, r, a, 'damage')), RULES, ('copy0.2',)))
print("evict cost % by theta:", {th: rng_(lambda c, r, a: pct(c, (c, r, 'evict', 'cost')), RULES, ('x',), [c for c in CELLS if c.endswith(th)]) for th in ('|0.0', '|0.02', '|0.1')})
print("evict cost verdicts:", {c: [v((c, r, 'evict', 'cost')) for r in RULES] for c in CELLS})
print("dedup cost verdicts:", {c: [v((c, r, 'dedup', 'cost')) for r in RULES] for c in CELLS})
json.dump({'|'.join(map(str, k)): dict(C[k], p_holm=float(adj[k]), pct=pct(k[0], k), verdict=v(k)) for k in C},
          open(os.path.join(H, 'paperD_summary.json'), 'w'), indent=0)
print("copy+dedup residual verdicts:", {c: [v((c, r, 'copy0.2', 'residual')) for r in RULES] for c in CELLS})
print("copy+dedup residual %:", rng_(lambda c, r, a: pct(c, (c, r, a, 'residual')), RULES, ('copy0.2',)))
print("flood0.5+evict residual % by theta:", {th: rng_(lambda c, r, a: pct(c, (c, r, a, 'residual')), RULES, ('flood0.5',), [c for c in CELLS if c.endswith(th)]) for th in ('|0.0', '|0.02', '|0.1')})
print("flood0.5 damage % by theta:", {th: rng_(lambda c, r, a: pct(c, (c, r, a, 'damage')), RULES, ('flood0.5',), [c for c in CELLS if c.endswith(th)]) for th in ('|0.0', '|0.02', '|0.1')})
print("milk0.05 damage % by theta:", {th: rng_(lambda c, r, a: pct(c, (c, r, a, 'damage')), RULES, ('milk0.05',), [c for c in CELLS if c.endswith(th)]) for th in ('|0.0', '|0.02', '|0.1')})
print("written:", sorted(os.listdir(TAB)))
