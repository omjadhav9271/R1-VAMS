"""
Paper D, Theorem 1 (forgetting dilemma) check. No simulation: reads paperD_game_results.json.
For each D-UCB discount gamma in the game grid: the milkers' best share (strategy chosen by share
on TUNE seeds, reported on EVAL seeds) and the Sybils' share under flooding at 0.5/epoch, plus the
theorem's milking run K(gamma) and re-examination bound tau(gamma) for illustrative q_h, kappa, Delta.
Writes paperD_dilemma_summary.json and prints a table.
"""
import json, math, numpy as np
from paperD_game import CELLS, STRAT, defenders
R = json.load(open('paperD_game_results.json')); mt = lambda k, f: float(np.mean(R[k][f]))
QH, KAPPA, DELTA = 0.3, 0.2, 0.2
out = {}
for pool, th in CELLS:
    cell = f'{pool}|{th}'; c = None
    for d in defenders(cell):
        if not d.startswith('ducb'): continue
        c, g = (float(x.split('=')[1]) for x in d.split('|')[1].split(','))
        a = max(STRAT, key=lambda s: mt(f'{cell}|{d}|{s}', 'tune_share'))
        row = dict(milk_share=100 * mt(f'{cell}|{d}|{a}', 'share'), milk_strategy=a,
                   flood_share=100 * mt(f'{cell}|{d}|flood0.5', 'share'))
        if g < 1:
            l = math.log(1 / g)
            row.update(K=math.floor(math.log(QH / KAPPA) / l), tau=math.ceil(math.log(DELTA**2 / (c**2 * (1 - g))) / l),
                       product_bound=math.log(QH / KAPPA) / math.log(DELTA**2 / (c**2 * g * (1 - g))))
        out[f'{cell}|gamma={g}'] = row
        print(f'{cell:<13} c={c} gamma={g:<5} milk {row["milk_share"]:5.1f}% ({a})  flood {row["flood_share"]:5.1f}%  '
              + (f'K={row["K"]} tau<={row["tau"]} bound/(S/N)={row["product_bound"]:.3f}' if g < 1 else ''))
json.dump(out, open('paperD_dilemma_summary.json', 'w'), indent=1)
