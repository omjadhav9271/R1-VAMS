"""
Report for paperB_static_alpha.py (no simulation).

1. Per cell: each bandit family's final pick (paperB_final_complete.json) against static
   tuned over P x alpha, paired on the same EVAL seeds, Holm over the same 108-comparison
   family as the paper (rule-vs-rule comparisons are unchanged but kept in the family).
2. Leave-one-cell-out deployment with the P x alpha static family added to the grid.
Prints old (alpha=0.1) and new verdicts side by side. Writes paperB_static_alpha_summary.json.
"""
import json, sys, numpy as np
sys.stdout.reconfigure(encoding='utf-8')
from collections import Counter
from stats_util import paired, tost_paired
from paperB_final import holm
import paperB_baselines as B, paperB_complete as PC

R = json.load(open(PC.OUT)); S2 = json.load(open('paperB_static_alpha_results.json'))
F = json.load(open('paperB_final_complete.json'))
CELLS = sorted(R, key=lambda c: (float(c.split('|')[1]), c))
FAMS = ['ucb', 'ducb', 'swucb', 'ts']

def cmp(a, b):
    _, p, dz = paired(a, b); tp, m, lo, hi = tost_paired(a, b, B.EPS)
    return dict(diff=m, ci=[lo, hi], p=p, tost=tp, dz=dz)
def verdict(c, pa): return ('WIN' if c['diff'] > 0 else 'LOSS') if pa < 0.05 else ('equiv' if c['tost'] < 0.05 else 'inconc')

rows = {}
for cell in CELLS:
    ev = lambda f: np.array(R[cell]['eval'][F[cell]['picks'][f]])
    s2k = S2[cell]['best']; S = np.array(S2[cell]['eval'][s2k]); rnd = np.array(R[cell]['random'])
    gap = S.mean() - rnd.mean()
    C = {f"{f} vs static": cmp(ev(f), S) for f in FAMS}
    C.update({f"ucb vs {f}": cmp(ev('ucb'), ev(f)) for f in ('ducb', 'swucb', 'ts')})
    C["ducb vs swucb"] = cmp(ev('ducb'), ev('swucb')); C["ducb vs ts"] = cmp(ev('ducb'), ev('ts'))
    old_S = ev('static')
    rows[cell] = dict(C=C, gap=gap, pick=s2k, edge=S2[cell]['edge'],
                      s2_vs_s1=cmp(S, old_S), old_gap=F[cell]['gap'])
keys = [(c, l) for c in rows for l in rows[c]['C']]
adj = dict(zip(keys, holm(np.array([rows[c]['C'][l]['p'] for c, l in keys]))))

print("Per cell: static tuned over P x alpha (new) vs P only at alpha=0.1 (old)")
print(f"{'cell':<16}{'old pick':<10}{'new pick':<20}{'new-old':>9}{'%oldgap':>9}  bandit vs static: % of new gap (verdict) [old verdict]")
summary = {}
for cell in CELLS:
    r = rows[cell]; s = r['s2_vs_s1']
    line = f"{cell:<16}{F[cell]['picks']['static'].split('|')[1]:<10}{r['pick'].split('|')[1]+(' EDGE' if r['edge'] else ''):<20}" \
           f"{s['diff']:+9.4f}{100*s['diff']/r['old_gap']:+8.1f}%  "
    out = {}
    for f in FAMS:
        c = r['C'][f"{f} vs static"]; v = verdict(c, adj[(cell, f"{f} vs static")])
        ov = F[cell]['comparisons'][f"{f} vs static"]['verdict']
        line += f"{f}={100*c['diff']/r['gap']:+.1f}({v[:3]})[{ov[:3]}] "
        out[f] = dict(c, pct=100*c['diff']/r['gap'], p_holm=float(adj[(cell, f'{f} vs static')]), verdict=v, old_verdict=ov)
    print(line)
    summary[cell] = dict(pick=r['pick'], edge=r['edge'], gap=r['gap'], static_gain=s, rules=out,
                         pairwise={l: dict(r['C'][l], p_holm=float(adj[(cell, l)]), verdict=verdict(r['C'][l], adj[(cell, l)]))
                                   for l in r['C'] if ' vs static' not in l})
print("\nTally vs static (W/L/eq/inconc), new [old]:")
for f in FAMS:
    nv = [summary[c]['rules'][f]['verdict'] for c in CELLS]; ov = [summary[c]['rules'][f]['old_verdict'] for c in CELLS]
    t = lambda v: "/".join(str(v.count(x)) for x in ('WIN', 'LOSS', 'equiv', 'inconc'))
    print(f"  {f:<6} all {t(nv)} [{t(ov)}]   drift only {t(nv[4:])} [{t(ov[4:])}]")

# ---------------- leave-one-cell-out with the P x alpha static family ----------------
M = {c: {**{k: np.array(v) for k, v in R[c]['tune'].items() if not k.startswith('static|')},
         **{k: np.array(v) for k, v in S2[c]['tune'].items()}} for c in CELLS}
gapT = {c: rows[c]['gap'] for c in CELLS}
best = {c: max(v.mean() for v in M[c].values()) for c in CELLS}
regret = {c: {k: 100*(best[c]-v.mean())/gapT[c] for k, v in M[c].items()} for c in CELLS}
FAM5 = ['static2', 'ucb', 'ducb', 'swucb', 'ts']
pick = {}
for h in CELLS:
    others = [c for c in CELLS if c != h]
    for f in FAM5:
        ks = [k for k in M[h] if k.startswith(f + '|')]
        pick[(h, f)] = min(ks, key=lambda k: np.mean([regret[c][k] for c in others]))
res = {}
for h in CELLS:
    for a in FAMS:
        x, y = M[h][pick[(h, a)]], M[h][pick[(h, 'static2')]]
        res[(h, a)] = cmp(x, y)
adjD = dict(zip(res, holm(np.array([r['p'] for r in res.values()]))))
print("\nLeave-one-cell-out deployment (regret % of gap; verdicts on held-out cell's 50 tune seeds, Holm):")
dep = {}
for f in FAM5:
    rg = [regret[h][pick[(h, f)]] for h in CELLS]
    line = f"  {f:<8} mean {np.mean(rg):5.1f} worst {max(rg):5.1f}  picks {Counter(pick[(h,f)].split('|')[1] for h in CELLS).most_common(2)}"
    if f != 'static2':
        v = [verdict(res[(h, f)], adjD[(h, f)]) for h in CELLS]
        line += f"  W/L/eq/? {v.count('WIN')}/{v.count('LOSS')}/{v.count('equiv')}/{v.count('inconc')}"
        dep[f] = dict(mean=float(np.mean(rg)), worst=float(max(rg)), verdicts=v)
    else:
        dep[f] = dict(mean=float(np.mean(rg)), worst=float(max(rg)))
    print(line)
json.dump(dict(cells=summary, deploy=dep,
               deploy_picks={f"{h}|{f}": pick[(h, f)] for h in CELLS for f in FAM5}),
          open('paperB_static_alpha_summary.json', 'w'), indent=1)
