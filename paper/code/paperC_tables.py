"""
Paper C tables (no simulation). Reads the paperC_*_results*.json files and writes
../paperC/tables/*.tex, printing every number the prose quotes.
"""
import json, os, sys, numpy as np
sys.stdout.reconfigure(encoding='utf-8')
H = os.path.dirname(os.path.abspath(__file__)); TAB = os.path.join(H, '..', 'paperC', 'tables')
os.makedirs(TAB, exist_ok=True)
J = lambda f: json.load(open(os.path.join(H, f)))
HV = {**J('paperC_halving_results.json'), **J('paperC_halving_results_covtype.json')}
CO = {**J('paperC_correlated_results.json'), **J('paperC_correlated_results_covtype.json')}
BO = {**J('paperC_bootstrap_results.json'), **J('paperC_bootstrap_results_covtype.json')}
EB = {**J('paperC_eb_results.json'), **J('paperC_eb_results_covtype.json')}
PA = J('paperC_paired_results.json'); PB = J('paperC_pbt_results.json')
DS = [('digits', 'Digits'), ('breast_cancer', 'Breast cancer'), ('covtype', 'Covertype')]
f3 = lambda x: f"{x:.3f}"; s3 = lambda x: f"{x:+.3f}".replace('-', '$-$')

# ---- Table 1: one-shot best-of-81 and PBT: reported vs true, bias vs regret, paired exactness
L = [r'\begin{tabular}{llrrrrrr}', r'\toprule',
     r'Pipeline & Data, $m$ & reported & true & bias & regret & pred. & paired diff.\\', r'\midrule']
for d, name in DS:
    for m in (50, 300):
        k = f"{d}|oneshot m={m}|indep"
        if k not in HV: continue
        r = HV[k]; p = PA.get(f"{d}|m={m}")
        L.append(f"Best of 81 & {name}, {m} & {f3(r['reported'])} & {f3(r['winner_true'])} & {s3(r['reported_bias'])} & "
                 f"{f3(r['regret'])} & " + (f"{s3(p['pred'])} & ${p['diff']:+.3f}\\pm{p['ci']:.3f}$" if p else '-- & --') + r'\\')
for M in (100, 300):
    r = PB[f"M={M}|indep"]
    L.append(f"PBT, 20 MLPs & Covertype, {M} & {f3(r['reported'])} & {f3(r['truth'])} & {s3(r['bias'])} & {f3(r['regret'])} & "
             f"{s3(r['pred'])} & ${r['paired_diff']:+.3f}\\pm{r['paired_ci']:.3f}$" + r'\\')
L += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(TAB, 'indep.tex'), 'w').write('\n'.join(L) + '\n')

# ---- Table 2: successive halving, every round, independent noise (m0=10)
L = [r'\begin{tabular}{lrrrr}', r'\toprule', r'Data & round & $m$ & bias & predicted\\', r'\midrule']
for d, name in DS:
    rows = HV[f"{d}|m0=10|indep"]['rounds']
    for i, r in enumerate(rows):
        L.append(f"{name if i == 0 else ''} & {i+1} ({int(r['fielded'])}$\\to${int(r['k'])}) & {int(r['m'])} & "
                 f"${r['bias']:+.4f}\\pm{1.96*r['bias_se']:.4f}$ & ${r['pred']:+.4f}$" + r'\\')
    rep = HV[f"{d}|m0=10|indep"]
    L.append(f" & reported & & ${rep['reported_bias']:+.4f}\\pm{1.96*rep['reported_bias_se']:.4f}$ & \\\\")
    if d != DS[-1][0]: L.append(r'\addlinespace')
L += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(TAB, 'halving.tex'), 'w').write('\n'.join(L) + '\n')

# ---- Table 3: shared validation set: measured bias (95% CI) and the two predictions
L = [r'\begin{tabular}{llrrr}', r'\toprule',
     r'Data & selection, $m$ & bias & cond. & indep.\\', r'\midrule']
for d, name in DS:
    first = True
    for sel, m, lab in (('oneshot', 50, 'best of 81'), ('oneshot', 300, 'best of 81'), ('halving r0', 30, 'top 27/81')):
        kc = f"{d}|{sel}|m={m}|shared"
        if kc not in CO: continue
        c = CO[kc]
        L.append(f"{name if first else ''} & {lab}, {m} & ${c['bias']:.3f}\\pm{1.96*c['se']:.3f}$ & "
                 f"{c['pred_conditional']/c['bias']:.2f} & {c['pred_independent']/c['bias']:.2f}\\\\")
        first = False
L += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(TAB, 'shared.tex'), 'w').write('\n'.join(L) + '\n')

# ---- Table 4: corrections, per run, shared validation set
CR = {**J('paperC_corrections_results.json'), **J('paperC_corrections_results_covtype.json')}
L = [r'\begin{tabular}{llrrrrrrrrrrr}', r'\toprule',
     r' & & \multicolumn{4}{c}{bias} & \multicolumn{4}{c}{RMSE} & \multicolumn{2}{c}{regret} & \\',
     r'\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-12}',
     r'Data & selection, $m$ & raw & boot & EB & split & raw & boot & EB & split & full & split & cover\\', r'\midrule']
for d, name in DS:
    first = True
    for sel, m, lab in (('oneshot', 50, 'best of 81'), ('oneshot', 300, 'best of 81'), ('oneshot', 1000, 'best of 81'),
                        ('halving r0', 30, 'top 27/81')):
        k = f"{d}|{sel}|m={m}"
        if k not in CR: continue
        r = CR[k]; rm = [r[x]['rmse'] for x in ('raw', 'boot', 'eb', 'split')]; b = min(rm)
        rms = [(r'\textbf{%.3f}' if v == b else '%.3f') % v for v in rm]
        L.append(f"{name if first else ''} & {lab}, {m} & " + ' & '.join(s3(r[x]['bias']) for x in ('raw', 'boot', 'eb', 'split'))
                 + ' & ' + ' & '.join(rms) + f" & {f3(r['regret_full'])} & {f3(r['regret_split'])} & {r['coverage']:.2f}\\\\")
        first = False
L += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(TAB, 'corrections.tex'), 'w').write('\n'.join(L) + '\n')

# ---- Table: Theorem 1 without truth (paperC_plugin.py)
PL = {}
for f in ('paperC_plugin_results.json', 'paperC_plugin_results_covtype.json'):
    if os.path.exists(os.path.join(H, f)): PL.update(json.load(open(os.path.join(H, f))))
NM = {'digits': 'Digits', 'breast_cancer': 'Breast', 'covtype': 'Covert.'}
L = [r'\begin{tabular}{llrrrrrrr}', r'\toprule',
     r' & & & \multicolumn{2}{c}{pred./meas.} & \multicolumn{4}{c}{RMSE ($\times10^{-3}$)}\\',
     r'\cmidrule(lr){4-5}\cmidrule(lr){6-9}',
     r' & Data & $k/n$, $m$ & naive & EB & raw & naive & EB & boot\\', r'\midrule']
for reg in ('indep', 'shared'):
    first = True
    for d in ('digits', 'breast_cancer', 'covtype'):
        for m, k in ((50, 1), (300, 1), (30, 27)):
            key = f"{d}|{reg}|m={m}|k={k}"
            if key not in PL: continue
            r = PL[key]; feas = {e: r['rmse'][e] for e in ('raw', 'naive', 'eb', 'boot')}; b = min(feas.values())
            rm = [(r'\textbf{%.1f}' if v == b else '%.1f') % (1000 * v) for v in feas.values()]
            sel = '1/81' if k == 1 else '27/81'
            L.append(f"{'indep.' if reg == 'indep' and first else 'shared' if first else ''} & {NM[d]} & {sel}, {m} & "
                     f"{r['pred']['naive']/r['bias']:.2f} & {r['pred']['eb']/r['bias']:.2f} & " + ' & '.join(rm) + r'\\')
            first = False
    if reg == 'indep': L.append(r'\midrule')
L += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(TAB, 'plugin.tex'), 'w').write('\n'.join(L) + '\n')
for reg in ('indep', 'shared'):
    for k in (1, 27):
        ks = [x for x in PL if f'|{reg}|' in x and x.endswith(f'k={k}')]
        print(f"plugin {reg} k={k}: EB ratio {min(PL[x]['pred']['eb']/PL[x]['bias'] for x in ks):.2f}-{max(PL[x]['pred']['eb']/PL[x]['bias'] for x in ks):.2f}"
              f" naive {min(PL[x]['pred']['naive']/PL[x]['bias'] for x in ks):.2f}-{max(PL[x]['pred']['naive']/PL[x]['bias'] for x in ks):.2f}"
              f" best feasible RMSE: " + str({x.split('|')[0] + x.split('|')[2]: min(('raw','naive','eb','boot'), key=lambda e: PL[x]['rmse'][e]) for x in ks}))

# ---- numbers quoted in the prose
ins = sum(EB[k]['eb'] <= EB[k]['true'] <= BO[k]['corrected'] for k in EB); print(f"bracket holds on average {ins}/{len(EB)}")
print("per-run coverage:", sorted(round(v['coverage'], 2) for v in CR.values()))
print("boot best RMSE in", sum(min(v, key=lambda x: v[x]['rmse'] if x in ('raw','boot','eb','split') else 9) == 'boot' for v in CR.values()), "/", len(CR))
print("split bias range:", min(v['split']['bias'] for v in CR.values()), max(v['split']['bias'] for v in CR.values()))
print("split RMSE > raw RMSE in", sum(v['split']['rmse'] > v['raw']['rmse'] for v in CR.values()), "/", len(CR))
print("regret split/full:", sorted(round(v['regret_split']/v['regret_full'], 2) for v in CR.values()))
print("boot share of bias removed:", sorted(round(1 - v['boot']['bias']/v['raw']['bias'], 2) for v in CR.values()))
print("halving ratios:", sorted(round(r['pred']/r['bias'], 3) for d, _ in DS for m0 in (10, 30)
                                for r in HV[f"{d}|m0={m0}|indep"]['rounds'] if 'pred' in r and r['bias'] > 0.005))
print("cond ratios top27:", [round(CO[k]['pred_conditional']/CO[k]['bias'], 2) for k in CO if 'halving' in k and 'shared' in k])
print("thm1 ratios shared:", [round(CO[k]['pred_independent']/CO[k]['bias'], 2) for k in CO if 'shared' in k])
print("shared/indep bias:", {k.rsplit('|', 1)[0]: round(CO[k]['bias']/CO[k.replace('shared', 'indep')]['bias'], 2) for k in CO if 'shared' in k})
print("boot ratio:", {k: round(BO[k]['boot_bias']/BO[k]['true_bias'], 2) for k in BO})
print("PBT:", {k: (round(v['bias'], 4), round(v['regret'], 4), round(v['bias']/v['regret'], 1)) for k, v in PB.items()})
print("written:", os.listdir(TAB))
