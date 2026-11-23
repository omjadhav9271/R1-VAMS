"""
Paper A, Sections 3-4 (no simulation): prints every number the prose quotes from metrics.py and
generality.py (200 seeds each) and writes ../paperA/tables/pstar.tex. "Gain over random
sortition" uses random selection's expected quality, the latent mean mu_Q = 0.2.
"""
import json, os, numpy as np
MU = 0.2; POOLS = ['Fixed', 'Growing', 'Shrinking', 'Evolving']
TAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paperA', 'tables')
R = json.load(open('metrics_results.json')); G = json.load(open('generality_results.json'))
rows = []; forf = []; p2 = []
for n in POOLS:
    ks = sorted({int(k.split('|')[1]) for k in R if k.startswith(n + '|')})
    m = lambda P, i: np.mean(R[f"{n}|{P}"][i])
    b1, b2, b3 = (max(ks, key=lambda P: m(P, i)) for i in (0, 1, 2))
    f = 100 * (m(b1, 0) - m(b2, 0)) / (m(b1, 0) - MU); forf.append(f); p2.append(b2)
    rows.append(f"{n:<9} & ${b1}\\%$ & ${b3}\\%$ & ${b2}\\%$ & ${f:.0f}\\%$\\\\")
    print(f"P*: {n:<9} M1={b1} M3={b3} M2={b2} forfeited {f:.1f}%")
print(f"M2 optimum {min(p2)}-{max(p2)}%, forfeited {min(forf):.0f}-{max(forf):.0f}%")
L = [r'\begin{tabular}{lrrrr}', r'\toprule',
     r'Pool & $P^\star(M_1)$ & $P^\star(M_3)$ & $P^\star(M_2)$ & gain forfeited\\', r'\midrule'] + rows + \
    [r'\bottomrule', r'\end{tabular}']
open(os.path.join(TAB, 'pstar.tex'), 'w').write('\n'.join(L) + '\n')
print(f"UCB: bias-churn slope {G['fit']['slope']:.4f} R2 {G['fit']['r2']:.3f}")
for n in POOLS:
    a = G[n + '|argmax']; c = {float(k): np.array(v) for k, v in G[n].items()}
    m1 = {k: v[:, 0].mean() if v.ndim == 2 else np.mean(v[0]) for k, v in c.items()}
    print(f"UCB {n:<9} c*(M1)={a['M1']} c*(M2)={a['M2']} loss {a['loss']:.4f} = "
          f"{100*a['loss']/(m1[float(a['M1'])]-MU):.0f}% of gain over random")
