"""
Real-network calibration from public Allora mainnet data (allora_fetch.py, allora_collect.py).
Per topic: pool size, size of the scored (active) set, epochs, ground-truth lag in epochs, churn
(share of the scored set that is new each epoch), how long an inferer that leaves the scored set
stays out, and the persistence of relative performance: the correlation of epoch-centred scores
at lag L, at lags beyond the ground-truth overlap (consecutive targets overlap for
ground_truth_lag/epoch_length epochs, which correlates their errors). Copycats: exact duplicates of
submitted inference values between distinct inferers in the same epoch (allora_data/raw_*.json).
Prints every number the papers quote and writes allora_summary.json.
"""
import json, os, glob, collections, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'allora_data')

def load(fn):
    d = json.load(open(fn)); t = d['topic']; S = collections.defaultdict(dict)
    for b, a, v in d['scores']: S[b][a] = v
    B = sorted(S); A = sorted({a for b in B for a in S[b]}); ix = {a: i for i, a in enumerate(A)}
    X = np.full((len(B), len(A)), np.nan)
    for i, b in enumerate(B):
        for a, v in S[b].items(): X[i, ix[a]] = v
    return t, B, A, X

def corr_lag(Z, L):
    a, b = Z[:-L].ravel(), Z[L:].ravel(); m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 30 else np.nan

if __name__ == '__main__':
    summ = {}
    for fn in sorted(glob.glob(os.path.join(D, 'topic_*.json')), key=lambda f: int(f.split('_')[-1][:-5])):
        t, B, A, X = load(fn); tid = int(t['id']); el = int(t['epoch_length']); lag = int(t['ground_truth_lag']) // el
        act = np.isfinite(X); size = act.sum(1)
        new = (act[1:] & ~act[:-1]).sum(1) / np.maximum(size[1:], 1)
        outs = []                                            # lengths of absences from the scored set
        for j in range(act.shape[1]):
            col = act[:, j]; first = np.argmax(col); i = first
            while i < len(col):
                if not col[i]:
                    k = i
                    while k < len(col) and not col[k]: k += 1
                    if k < len(col): outs.append(k - i)
                    i = k
                else: i += 1
        Z = X - np.nanmean(X, 1, keepdims=True)
        L0 = max(lag, 1)
        r = {L: corr_lag(Z, L) for L in sorted({1, L0, 2 * L0, 4 * L0}) if L < len(B) // 2}
        summ[tid] = dict(name=t['metadata'], epochs=len(B), epoch_len=el, gt_lag_epochs=lag, inferers=len(A),
                         scored_median=float(np.median(size)), scored_frac=float(np.median(size) / len(A)),
                         churn=float(new.mean()), absences=len(outs), absence_median=float(np.median(outs)) if outs else None,
                         absence_max=int(max(outs)) if outs else None, corr=r,
                         quantile=t['active_inferer_quantile'], alpha=t['merit_sortition_alpha'])
        print(f"topic {tid:>2} {t['metadata'][:34]:<34} ep {len(B):>4} inf {len(A):>3} scored {np.median(size):>4.0f} "
              f"churn {100*new.mean():5.2f}% absences {len(outs):>4} (median {summ[tid]['absence_median']}) "
              f"corr " + ' '.join(f"L{L}={v:.2f}" for L, v in r.items()))
    # selection-conditioned inflation where the scored set is a small part of the pool (selection binds):
    # among inferers scored at epoch t, compare those still scored L epochs later (survivors) with those
    # who left, and the survivors' score at t with their score at t+L. Scores of epoch t reach the
    # rule only after the ground-truth lag, so for L <= lag selection cannot use them (a placebo).
    # 95% intervals: bootstrap over blocks of 50 epochs. Units: sd of epoch-centred scores.
    def infl(X, L, rows):
        act = np.isfinite(X); Z = X - np.nanmean(X, 1, keepdims=True)
        a = act[:-L][rows]; st = a & act[L:][rows]; le = a & ~act[L:][rows]; zt = Z[:-L][rows]; zl = Z[L:][rows]
        return np.nanmean(zt[st]) - np.nanmean(zt[le]), np.nanmean(zt[st]) - np.nanmean(zl[st])
    rng = np.random.default_rng(0); INF = {}
    for fn in sorted(glob.glob(os.path.join(D, 'topic_*.json')), key=lambda f: int(f.split('_')[-1][:-5])):
        t, B, A, X = load(fn); tid = int(t['id'])
        if summ[tid]['scored_frac'] > 0.5: continue
        sd = np.nanstd(X - np.nanmean(X, 1, keepdims=True)); lag = summ[tid]['gt_lag_epochs']; INF[tid] = {}
        for L in range(1, 9):
            n = len(B) - L; full = np.arange(n); est = infl(X, L, full)
            nb = n // 50; bs = []
            for _ in range(500):
                blk = rng.integers(0, nb, nb); rows = np.concatenate([np.arange(b * 50, b * 50 + 50) for b in blk])
                bs.append(infl(X, L, rows))
            lo, hi = np.percentile(bs, [2.5, 97.5], 0)
            INF[tid][L] = dict(sep=est[0] / sd, sep_ci=[lo[0] / sd, hi[0] / sd], inflation=est[1] / sd, inflation_ci=[lo[1] / sd, hi[1] / sd])
            print(f"inflation topic {tid} L={L} (lag {lag}) survivors-leavers {est[0]/sd:+.3f} [{lo[0]/sd:+.3f},{hi[0]/sd:+.3f}] sd   "
                  f"survivors' score t - t+L {est[1]/sd:+.3f} [{lo[1]/sd:+.3f},{hi[1]/sd:+.3f}] sd")
    # copycats
    dup = {}
    for fn in sorted(glob.glob(os.path.join(D, 'raw_*.json'))):
        tid = int(fn.split('_')[-1][:-5]); R = json.load(open(fn)); ne = npair = nd = 0; dupinf = set()
        for e, inf in R.items():
            vals = collections.defaultdict(list)
            for a, v in inf.items(): vals[tuple(v)].append(a)
            ne += 1; n = len(inf); npair += n * (n - 1) // 2
            for v, who in vals.items():
                if len(who) > 1: nd += len(who) * (len(who) - 1) // 2; dupinf.update(who)
        dup[tid] = dict(epochs=ne, pairs=npair, dup_pairs=nd, dup_inferers=len(dupinf))
    print('duplicates:', {k: v for k, v in dup.items()})
    print('totals: epochs', sum(d['epochs'] for d in dup.values()), 'pairs', sum(d['pairs'] for d in dup.values()),
          'duplicate pairs', sum(d['dup_pairs'] for d in dup.values()))
    json.dump(dict(topics=summ, duplicates=dup, inflation=INF), open('allora_summary.json', 'w'), indent=1)
