# Paper C — working outline (2026-11-21)

**Working title:** Selection-Conditioned Evaluation Bias in Repeated Top-k Selection:
Exact Characterisation, Audit and Correction

Generalises Paper A from merit sortition to any pipeline that keeps the top k by noisy scores
and then reports those same scores (hyperparameter search, successive halving / Hyperband,
best-of-n, leaderboards, population-based training). Sortition becomes one case study.

## Claims and current evidence

| # | Claim | Evidence so far | Status |
|---|---|---|---|
| 1 | Exact bias formula (pivotality) for independent noise, any noise law, including **discrete** scores with random tie-breaking (retention prob a/(e+1) at ties) | `paperC_halving.py`: 81 real sklearn configs on digits, breast_cancer and covtype (20k pool); every halving round 0.94–1.04; paired exactness test (`paperC_paired_check.py`, 1000 runs) on covtype best-of-81: diff −0.001±0.008 (m=50), −0.0003±0.005 (m=100). Unpaired ratios are noisy (per-run sd of the prediction ≈ the bias itself): always report paired | solid |
| 2 | The bias is large in the common one-shot practice: best-of-81 on 50 validation items reports 0.999 for a winner whose true accuracy is 0.957 (digits); on covtype (shared validation) 0.824 vs 0.747, and 0.869 vs 0.732 with independent samples. The bias exceeds the regret of the choice by 2–3× | same | solid |
| 3 | Successive halving's final report is nearly unbiased (survivors re-scored on fresh, larger samples = "score before you select"); intermediate rounds are biased 0.03–0.06 | same | solid |
| 4 | Shared validation sets (correlated noise) cut the bias to ~50–70% of the independent value; Theorem 1 overpredicts | `paperC_correlated.py` | solid |
| 5 | Conditional pivotality (Gaussian, precision-matrix conditioning) predicts the shared-noise bias for moderate selection (top-27/81: 0.92–1.00 on all three datasets) and for best-of-81 once scores are not pinned near a ceiling (covtype m≥300: 0.95–1.03); Theorem 1 is off by 1.4–8× under shared noise | `paperC_correlated.py` | solid for moderate k |
| 6 | For extreme selection (best-of-81, m ≤ 100) the Gaussian conditional formula fails (1.6–4.6×) because Gaussian tails ignore the accuracy ceiling; the exact discrete kernel fixes this only under independence | same | **open: exact discrete conditional kernel** |
| 8 | The bias appears in population-based training: 20 MLPs on covtype, truncation selection each round, the reported best member's validation score vs its true pool accuracy. At M=100 it reports 0.821 vs true 0.743 (bias 0.078, 9x the 0.008 regret); shared validation 0.041; M=300: 0.045 / 0.023. The exact top-1 prediction holds paired: diff -0.002+-0.005 (M=100), +0.001+-0.003 (M=300), 1000 rounds each | `paperC_pbt.py` (40 runs x 30 rounds, first 5 rounds dropped) | solid |
| 7 | Log-only corrections from one validation set bracket the truth on average: bootstrap (Tibshirani-style) under-corrects at small m, empirical Bayes (NPMLE prior, Efron 2011) over-corrects because it ignores shared-sample correlation; truth inside [EB, bootstrap] in 8/9 settings (small data) and 5/6 on covtype; both misses are the smallest-bias setting, by ≤0.0013 | `paperC_bootstrap.py`, `paperC_eb.py` | solid on average; per-run coverage not measured |

## Gaps, in order of value

1. **Correlation-aware correction / exact discrete conditional kernel** for best-of-n on a shared
   validation set (the most common practice). Candidates: condition on the item-level
   correctness patterns (multivariate hypergeometric), or a correlation-aware EB.
2. **Breadth**: scale (covtype) and PBT done 2026-11-21. Still missing: best-of-n LLM sampling
   with a reward model (needs an API key or GPU; ask the user before spending).
3. **Prevalence**: count papers/tools that report the selection-time score as the result (needs
   careful reading of methods sections, not abstracts). Quick search 2026-11-21 found adjacent
   recognition only (noisy-EA best-of-run; Waymo/DeepMind PBT separate final evaluation set).
4. Per-run coverage of the [EB, bootstrap] bracket; data fission / sample splitting as baselines.
5. Related work to engage: Shin, Ramdas & Rinaldo 2019; Andrews et al. 2024 (inference on
   winners); Tibshirani & Tibshirani 2009; Efron 2011; Cawley & Talbot 2010; Leiner et al. 2023
   (data fission). Verify every citation from the source before adding.

## Venue

NeurIPS / ICML main track if gaps 1–2 close; otherwise TMLR.
