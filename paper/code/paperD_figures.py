"""
Paper D figure (no simulation): Sybil share of the selected set against Sybils per active slot,
S(t)/N_act, under drift (theta=0.1), from paperD_staleness_results.json. Dashed lines: the
proposition's S/(tau N) for tau = 5 and 10. Writes ../../paper_figs/figD1_sybil_share.pdf
"""
import json, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(os.path.join(H, 'paperD_staleness_results.json')))
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
COL = dict(static='#4C72B0', ucb='#C44E52', ducb='#55A868', ts='#8172B2')
NAME = dict(static='Percentile sortition', ucb='UCB', ducb='D-UCB', ts='Thompson sampling')
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
for a, pool in zip(ax, ('Fixed', 'Evolving')):
    for r in COL:
        xs, ys = [], []
        for rate in (0.1, 0.5, 2.0):
            d = R[f"{pool}|{r}|{rate}"]; S = np.array(d['S']) / d['N']; sh = np.array(d['share'])
            k = np.arange(25, 1000, 25); xs += list(S[k]); ys += [np.nanmean(sh[j - 25:j]) for j in k]
        o = np.argsort(xs); a.plot(np.array(xs)[o], np.array(ys)[o], '.', ms=3, color=COL[r], label=NAME[r])
    x = np.logspace(-2, 2, 50)
    for tau, ls in ((5, '--'), (10, ':')):
        a.plot(x, np.minimum(1, x / tau), ls, color='0.5', lw=0.8, label=f"S/({tau} N)" if pool == 'Fixed' else None)
    a.set(xscale='log', xlim=(0.01, 70), ylim=(0, 1.02), xlabel='Sybils per active slot, $S/N_{act}$',
          title=f"{pool} pool, $\\theta=0.1$")
ax[0].set_ylabel('Sybil share of selected set'); ax[0].legend(fontsize=6, frameon=False, loc='upper left')
fig.tight_layout(); out = os.path.join(H, '..', '..', 'paper_figs', 'figD1_sybil_share.pdf'); fig.savefig(out); print(out)
