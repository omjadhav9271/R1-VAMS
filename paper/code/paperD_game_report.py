"""
Report for paperD_game.py (no simulation).
Attacker: within the milking family, the strategy that does most damage (lowest M1 on TUNE seeds)
against each defender configuration -- a saboteur's best response. (A milker that maximises its
own share instead works almost always: its best response is the largest margin, and M1 rises.)
Conditions: honest pool, best-responding milkers, flooding at 0.5 Sybils/epoch.
Regret of a defender configuration in a condition = best M1 over all 12 configurations (both
families) minus its M1, as % of the cell's gap. The defender picks, on TUNE seeds, the
configuration with the smallest worst-case regret over the three conditions; everything is
reported on EVAL seeds. Writes ../paperD/tables/game.tex and paperD_game_summary.json.
"""
import json, os, numpy as np
from paperD_game import CELLS, STRAT, defenders, F
R = json.load(open('paperD_game_results.json'))
TAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paperD', 'tables')
mt = lambda k, f: float(np.mean(R[k][f]))
CONDS = ('honest', 'milk', 'flood')
L = [r'\begin{tabular}{llrrrrr}', r'\toprule',
     r" & & \multicolumn{3}{c}{regret (\% of gap)} & \multicolumn{2}{c}{attackers' share}\\",
     r'\cmidrule(lr){3-5}\cmidrule(lr){6-7}', r'Pool & Defender & honest & milk & flood & milk & flood\\', r'\midrule']
out = {}
for ci, (pool, th) in enumerate(CELLS):
    cell = f"{pool}|{th}"; g = F[cell]['gap']; D = list(defenders(cell)); P = F[cell]['picks']
    br = {d: min(STRAT, key=lambda a: mt(f"{cell}|{d}|{a}", 'tune_m1')) for d in D}
    key = lambda d, c: f"{cell}|{d}|" + {'honest': 'honest', 'milk': br[d], 'flood': 'flood0.5'}[c]
    reg = {}
    for split, f in (('tune', 'tune_m1'), ('eval', 'm1')):
        best = {c: max(mt(key(d, c), f) for d in D) for c in CONDS}
        reg[split] = {d: {c: 100 * (best[c] - mt(key(d, c), f)) / g for c in CONDS} for d in D}
    share = {d: {c: 100 * mt(key(d, c), 'share') for c in ('milk', 'flood')} for d in D}
    hp = {'static': f"static|P={P['static'].split('=')[1]}",
          'ducb': next(d for d in D if d.startswith('ducb') and d.endswith('gamma=' + P['ducb'].split('gamma=')[1]))}
    rows = []
    for fam, nm in (('static', 'pct.'), ('ducb', 'D-UCB')):
        ds = [d for d in D if d.startswith(fam)]
        mm = min(ds, key=lambda d: max(reg['tune'][d].values()))
        rows += [(f"{nm} tuned", hp[fam]), (f"{nm} minimax", mm)]
    allmm = min(D, key=lambda d: max(reg['tune'][d].values()))
    for i, (lab, d) in enumerate(rows):
        par = d.split('|')[1].split(',')[-1].replace('gamma', r'\gamma')
        r = reg['eval'][d]
        L.append(f"{pool if i == 0 else ''} & {lab}, ${par}$ & "
                 + ' & '.join(f"{r[c]:.0f}" for c in CONDS) + f" & {share[d]['milk']:.0f}\\% & {share[d]['flood']:.0f}\\%" + r'\\')
        print(f"{cell:<13} {lab:<26} {d:<24} regret h/m/f {r['honest']:5.0f} {r['milk']:5.0f} {r['flood']:5.0f}  "
              f"share milk {share[d]['milk']:3.0f}% flood {share[d]['flood']:3.0f}%  BR={br[d]}")
    print(f"{cell:<13} overall minimax config {allmm}: worst regret {max(reg['eval'][allmm].values()):.0f}% "
          f"(tune {max(reg['tune'][allmm].values()):.0f}%)")
    print('  per-config eval regret:', {d: [round(reg['eval'][d][c]) for c in CONDS] for d in D})
    if ci < len(CELLS) - 1: L.append(r'\midrule')
    out[cell] = dict(br=br, regret=reg, share=share, rows=rows, overall_minimax=allmm)
L += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(TAB, 'game.tex'), 'w').write('\n'.join(L) + '\n')
json.dump(out, open('paperD_game_summary.json', 'w'), indent=1)
