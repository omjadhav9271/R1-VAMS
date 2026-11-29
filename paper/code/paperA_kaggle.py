"""
Paper A, second real system: Kaggle leaderboards (Meta Kaggle, Apache 2.0; extracted on Kaggle by
kaggle/metalb/metalb.py into kaggle_out/metalb/). Each team is ranked by the public score of its
public-leaderboard submission; the private score of that same submission is an independent
re-measurement on held-out rows, so it plays the role of M1 and the public score the role of M2.

Per competition (>= MIN_TEAMS teams; public and private scores differ for > 10% of teams; known
public fraction 0 < f < 100%), in sign-corrected units:
  d = pub - priv, noise scale s_d = 1.4826 * MAD(d)  (robust: ignores broken submissions)
  measured bias of the public top-k  = mean_topk(d) - median(d), in units of s_d
  Gaussian Theorem-1 prediction     = (sigma1^2 / Var_c(pub)) * (mean_topk(pub) - mean_c(pub)),
       sigma1^2 = (1 - f) s_d^2 (public noise share when noise variance ~ 1/rows), Var_c and mean_c
       over the competitive half (top 50% by public score), robust variance (MAD)
  noise-to-spread V/sigma_Q = sqrt(sigma1^2 / (Var_c(pub) - sigma1^2))
k = top 10% of teams (Kaggle's bronze-medal zone) and top 1%. Block bootstrap over competitions.
Writes paperA_kaggle_summary.json.
"""
import csv, gzip, json, collections, numpy as np
MIN_TEAMS = 200; csv.field_size_limit(10**9)
mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))

def load():
    C = {r['Id']: r for r in csv.DictReader(open('kaggle_out/metalb/competitions.csv'))}
    G = collections.defaultdict(list)
    for r in csv.DictReader(gzip.open('kaggle_out/metalb/metalb.csv.gz', 'rt')):
        G[r['CompetitionId']].append((float(r['pub']), float(r['priv'])))
    return C, G

def analyse(C, G):
    rows = []
    for cid, v in G.items():
        if len(v) < MIN_TEAMS or cid not in C: continue
        c = C[cid]; f = float(c['LeaderboardPercentage'] or 0) / 100
        if not 0 < f < 1: continue
        a = np.array(v); s = 1 if c['EvaluationAlgorithmIsMax'] == 'True' else -1
        p, q = s * a[:, 0], s * a[:, 1]
        if np.mean(p == q) > 0.9 or not np.all(np.isfinite(a)): continue
        d = p - q; sd = mad(d)
        if sd <= 0: continue
        o = np.argsort(-p, kind='stable'); comp = p[o[:len(p) // 2]]; vc = mad(comp) ** 2; s1 = (1 - f) * sd ** 2
        r = dict(cid=cid, seg=c['HostSegmentTitle'], n=len(p), f=f, VsQ=float(np.sqrt(s1 / (vc - s1))) if vc > s1 else float('inf'))
        for name, k in (('top10', max(1, len(p) // 10)), ('top1', max(1, len(p) // 100))):
            sel = o[:k]
            r[name] = dict(meas=float((d[sel].mean() - np.median(d)) / sd),
                           pred=float(s1 / vc * (p[sel].mean() - np.median(comp)) / sd) if vc > 0 else float('nan'))
        rows.append(r)
    return rows

def boot(x, B=2000, seed=0):
    x = np.asarray(x); rng = np.random.default_rng(seed); m = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return float(np.median(x)), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

if __name__ == '__main__':
    C, G = load(); rows = analyse(C, G); out = dict(n_competitions=len(rows), n_teams=int(sum(r['n'] for r in rows)))
    print('competitions', len(rows), 'teams', out['n_teams'], collections.Counter(r['seg'] for r in rows))
    for name in ('top10', 'top1'):
        meas = [r[name]['meas'] for r in rows]; ratio = [r[name]['meas'] / r[name]['pred'] for r in rows if r[name]['pred'] > 0]
        out[name] = dict(meas=boot(meas), frac_positive=float(np.mean(np.array(meas) > 0)), ratio=boot(ratio))
        print(name, 'measured bias (median, sd of d)', out[name]['meas'], 'positive in', f"{out[name]['frac_positive']:.0%}",
              '| measured/predicted', out[name]['ratio'])
    v = np.array([r['VsQ'] for r in rows]); m = np.array([r['top10']['meas'] for r in rows])
    edges = [0, 0.5, 1, 2, 4, np.inf]; out['by_VsQ'] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (v >= lo) & ((v < hi) | (hi == np.inf))
        if sel.sum() >= 10:
            med, ci = boot(m[sel]); out['by_VsQ'].append(dict(lo=lo, hi=hi if np.isfinite(hi) else None, n=int(sel.sum()), meas=med, ci=ci))
            print(f'V/sQ [{lo},{hi}) n={sel.sum():4d} top10 measured {med:+.3f} {ci}')
    from scipy.stats import spearmanr
    fin = np.isfinite(v); out['spearman_VsQ_bias'] = float(spearmanr(v[fin], m[fin]).correlation); print('spearman', out['spearman_VsQ_bias'])
    for seg in ('Featured', 'Research'):
        mm = [r['top10']['meas'] for r in rows if r['seg'] == seg]; out[seg] = dict(n=len(mm), meas=boot(mm)); print(seg, out[seg])
    json.dump(out, open('paperA_kaggle_summary.json', 'w'), indent=1)
