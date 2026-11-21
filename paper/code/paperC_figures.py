"""
Paper C figure (no simulation): predicted vs measured bias for every setting, from the JSON
results. Left: independent validation samples, Theorem 1 (successive-halving rounds, best of 81
paired, PBT). Right: shared validation sets, the independent formula vs Proposition 1 (conditional).
Writes ../../paper_figs/figC1_pred_vs_measured.pdf
"""
import json, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); J = lambda f: json.load(open(os.path.join(H, f)))
HV = {**J('paperC_halving_results.json'), **J('paperC_halving_results_covtype.json')}
CO = {**J('paperC_correlated_results.json'), **J('paperC_correlated_results_covtype.json')}
PA = J('paperC_paired_results.json'); PB = J('paperC_pbt_results.json')
DS = {'digits': ('o', '#4C72B0'), 'breast_cancer': ('s', '#DD8452'), 'covtype': ('^', '#55A868')}
LAB = {'digits': 'Digits', 'breast_cancer': 'Breast cancer', 'covtype': 'Covertype'}
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))

a = ax[0]
for d, (mk, c) in DS.items():
    xs, ys = [], []
    for m0 in (10, 30):
        for r in HV[f"{d}|m0={m0}|indep"]['rounds']:
            if 'pred' in r: xs.append(r['pred']); ys.append(r['bias'])
    a.scatter(xs, ys, marker=mk, s=18, facecolors='none', edgecolors=c, label=f"{LAB[d]}: halving rounds")
    P = [v for k, v in PA.items() if k.startswith(d + '|')]
    a.scatter([p['pred'] for p in P], [p['measured'] for p in P], marker=mk, s=22, color=c,
              label=f"{LAB[d]}: best of 81")
pb = [PB[f"M={M}|indep"] for M in (100, 300)]
a.scatter([p['pred'] for p in pb], [p['bias'] for p in pb], marker='*', s=60, color='k', label='PBT (covertype)')
lim = [0, 0.15]; a.plot(lim, lim, color='0.6', lw=0.8, zorder=0)
a.set(xlim=lim, ylim=lim, xlabel='predicted bias (Theorem 1)', ylabel='measured bias',
      title='(a) independent validation samples')
a.legend(fontsize=6, frameon=False, loc='upper left')

a = ax[1]
for d, (mk, c) in DS.items():
    K = [k for k in CO if k.startswith(d + '|') and k.endswith('|shared')]
    a.scatter([CO[k]['pred_independent'] for k in K], [CO[k]['bias'] for k in K], marker=mk, s=18,
              facecolors='none', edgecolors=c)
    a.scatter([CO[k]['pred_conditional'] for k in K], [CO[k]['bias'] for k in K], marker=mk, s=22, color=c,
              label=LAB[d])
a.scatter([], [], marker='o', s=22, color='0.4', label='conditional (Prop. 1)')
a.scatter([], [], marker='o', s=18, facecolors='none', edgecolors='0.4', label='independent formula')
lim = [0.002, 0.7]; a.plot(lim, lim, color='0.6', lw=0.8, zorder=0)
a.set(xscale='log', yscale='log', xlim=lim, ylim=lim, xlabel='predicted bias', ylabel='measured bias',
      title='(b) one shared validation set')
a.legend(fontsize=6, frameon=False, loc='upper left')
fig.tight_layout()
out = os.path.join(H, '..', '..', 'paper_figs', 'figC1_pred_vs_measured.pdf'); fig.savefig(out); print(out)
