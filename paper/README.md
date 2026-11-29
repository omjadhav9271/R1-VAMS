# Reproducibility bundle

- `paperA/` — *Score Before You Select*: the selection-conditioned evaluation bias, what it
  invalidates, and the volatility-adaptive-P null. ACM `sigconf`, anonymous.
- `paperB/` — *Optimism Must Decay with Staleness*: uncertainty-directed merit sortition
  under drift, and the whitewashing threat model. Same template; draft.
- `code/` — simulation engine, every experiment script, and the raw per-seed results each
  one writes. Every number in the paper is regenerated from these.
- `../paper_figs/` — figures, rebuilt from the JSON results by `figures.py` (no simulation).
- `code/_pre_audit_2026-10-24/` — the code, results and draft as they stood before the
  2026-10-24 audit. Kept for the record; do not cite numbers from it.

## Build

```
cd paperA && tectonic main.tex
```
(or `pdflatex main && bibtex main && pdflatex main && pdflatex main`).

## Engine

`code/engine_v.py` is the single engine: a vectorized reimplementation of Kruijssen et al.
(2024). `code/ref_engine.py` is a verbatim transcription of the notebook engine
(`adaptive_vams_v2.ipynb`). `xcheck.py` compares them on 100 seeds per configuration,
4 pools x {static, adaptive} x {M1, M2}: all 16 comparisons are TOST-equivalent at
eps = 0.005 (largest |diff| = 0.0015).

`run()` returns six per-epoch series:

| index | name | meaning |
|---|---|---|
| 0 | `mean_T` | **M2** — scores the newly selected set with the observations that selected it. Biased. |
| 1 | `P_hist` | realised replacement percentile |
| 2 | `S_hist` | sigma_A, sd of the active set's observations |
| 3 | `lat_Q`  | **M3** — latent quality of the selected set (ground truth) |
| 4 | `churn`  | fraction of the active set replaced |
| 5 | `obs_A`  | **M1** — mean observed quality of the fielded set, before selection. Unbiased. |

**Use index 5 (M1) for any quality comparison.** Index 0 exists only to reproduce the bias.

Modes: `random`, `static`, `adaptive` (VAMS; `form=` one of six response curves), `ucb`,
`greedy`, `sched` (two-phase schedule), and the Paper B non-stationary bandit baselines
`ducb` (Discounted UCB, `gamma=`), `swucb` (sliding-window UCB, `sw_tau=`) and `ts`
(Gaussian Thompson sampling, `ts_scale=`, `gamma=`). Adding the baselines (2026-11-06) left
every pre-existing mode's output bitwise identical (80 seed x mode x pool hashes). `alpha_floor` sets the memory of the running-mean
estimator used by `ucb`/`greedy`. `ou_theta` adds mean-reverting drift to latent quality
with the stationary variance held at sigma_Q. The whitewashing threat model (2026-11-20)
adds `adv_frac=`, `adv_Q=`, `prior_n0=` and `stats=` (a dict that receives `adv_share`); at
their defaults every mode is bitwise identical to the previous engine (`xcheck_bitwise.py`:
144 hashes, 9 modes x 4 pools x 2 drift rates x 2 seeds). The previous engine and scripts are
in git commit 15ce5c6. Paper A's pivotality analysis (2026-11-20) adds `noise=` ('gauss'
default, 'laplace', 'uniform', 't5', all with sd V) and, when `stats={'pivot': True}` is
passed in static/ucb mode, per-epoch `pivot_bias` (the Theorem 1 prediction of M2-M3 from
each fielded participant's flip point) and `pivot_audit` (the same with latent quality
replaced by the participant's own estimate). Defaults remain bitwise identical (144/144).

## Experiments

Run each from `code/` with `WORKERS=4` (see below). Seeds are disjoint across scripts.

| script | what | used in | runtime @4 workers |
|---|---|---|---|
| `xcheck.py` | engine equivalence vs the notebook engine | A §2 | 4 min |
| `metrics.py` | M1/M2/M3 and churn over a P sweep, 200 seeds (7000-7199; was 50 until 2026-11-23, kept in `code/ns50_backup/`) | A Fig 1–2, Tab 2 | 71 s @20 |
| `paperA_metrics_report.py` | prints every §3–4 number from `metrics.py`/`generality.py`; writes `paperA/tables/pstar.tex` (no simulation) | A §3–4 | seconds |
| `generality.py` | the same bias audit on UCB selection, 200 seeds (15000-15199) | A §3.4 | 37 s @20 |
| `final.py` | 8 mechanisms x 2 metrics | A Fig 3, Tab 3 (VAMS vs P=25) | 11 min |
| `vams_sweep.py` | VAMS k x W grid and six response curves, on M1 | A §5, Fig 4 | ~30 min |
| `vams_drift.py` | VAMS under OU drift in latent quality | A §5 | 17 min |
| `noise_floor.py` | sigma_A fluctuation vs estimator noise floor | A §5, Tab 4 | 2 min |
| `headroom.py` | hindsight oracle over two-phase schedules for P | A §6, Tab 5 | ~80 min @6 |
| `pivotality.py` | Theorem 1 prediction and audit vs measured bias; optimum shift under 7 noise conditions (Gaussian V=0.05-0.4, Laplace, uniform, t5) x 4 pools x P and c grids, 200 seeds (tune/eval split) | A §3.2, §5, Fig 5, Tabs 3-4 | 21 min @20 |
| `pivotality_report.py` | prints every §5 number; writes `paperA/tables/{pivot,shift}.tex` and `fig5_pivotality` (no simulation) | A §5 | seconds |
| `ucb_heldout.py` | UCB vs tuned static, held-out tuning, 2x2 ablation | Paper B | 38 min |
| `memory_drift.py` | estimator memory x latent drift, on M1. Superseded: fixes P and c across drift and picks the floor in-sample | — | 16 min |
| `paperB_baselines.py` | UCB vs tuned static, D-UCB, SW-UCB, Thompson; every family tuned on held-out seeds, 4 pools x 3 drift levels | Paper B | ~3.5 h @6 |
| `paperB_edge.py` | extends each grid past every truncated edge pick (two rounds; round 1 kept as `paperB_edge_results.round1.json`) | Paper B | ~35 min per round @6 |
| `paperB_final.py` | merges the two above into the final per-cell table, 108 comparisons Holm-adjusted (no simulation) | Paper B | seconds |
| `paperB_robust.py` | one configuration per family fixed without knowing the drift: leave-one-cell-out (no simulation) | Paper B | seconds |
| `paperB_summary.py` | quick look at a partial `paperB_baselines_results.json` (no simulation) | — | seconds |
| `paperB_complete.py` | the single final grid (489 configs): union of the main grid, every edge extension, and the 2026-11-20 extensions to the natural limits (SW-UCB tau=1000 and c=0, TS scale=0 and gamma to 0.5, D-UCB gamma to 0.6, UCB floor to 1); no pick on a boundary. Reruns fill only missing configs | Paper B, all tables | ~25 min @20 (24-core) |
| `paperB_final.py --complete`, `paperB_robust.py --complete` | final table and leave-one-cell-out on the complete grid | Paper B | seconds |
| `paperB_static_alpha.py` | fairness check: static tuned over P x alpha (168 configs, alpha 0.005-1), same TUNE/EVAL seeds; `EXTRA_ALPHA`/`EXTRA_P` extend the grid, reruns fill only missing configs | Paper B §3 | ~21 min @20 |
| `paperB_static_alpha_report.py` | bandit picks vs the P x alpha static, Holm over 108, and leave-one-cell-out with it (no simulation) -> `paperB_static_alpha_summary.json` | Paper B §3 | seconds |
| `paperC_halving.py` | Paper C pilot (run with `.venv/bin/python`, needs scikit-learn): 81 real sklearn configs on digits / breast_cancer, successive halving and one-shot best-of-81 selection, independent vs shared validation subsamples; exact hypergeometric pivotality prediction | Paper C | 4 min |
| `paperC_correlated.py`, `paperC_bootstrap.py` | Paper C: conditional (correlated-noise) pivotality prediction and a truth-free bootstrap audit, same 81 configs, shared validation sets | Paper C | 2.5 min / 20 s |
| `paperC_eb.py` | Paper C: empirical-Bayes (NPMLE prior, binomial likelihood) posterior-mean correction of the reported score from one shared validation set; same samples as `paperC_bootstrap.py` | Paper C | 2 min |
| `paperC_paired_check.py` | paired exactness test of the discrete prediction (one-shot best-of-81, independent noise) | Paper C | ~3 min |
| (all `paperC_*.py`) | `PAPERC_DATA=covtype` runs on scikit-learn's covertype (30k subsample: 10k train / 20k pool); results go to `*_covtype.json`; trained correctness matrices cached in `paperC_cache/` | Paper C | covtype halving ~27 min at RUNS=500 |
| `paperC_pbt.py` | Paper C: population-based training (20 MLPs, covtype, truncation selection, lr explore), reported-best bias and paired exact prediction; `RUNS`, `MS` env vars | Paper C | 7 min @20 |
| `paperC_tables.py` | writes `paperC/tables/*.tex` from the paperC JSON results and prints every number Paper C's prose quotes (no simulation) | Paper C | seconds |
| `kaggle/metalb/metalb.py` | runs on Kaggle (private kernel, Meta Kaggle attached): each team's public-leaderboard submission with its public and private score -> `kaggle_out/metalb/` | Paper A §live | 1 min on Kaggle |
| `paperA_kaggle.py` | Paper A: selection-conditioned inflation of the public top 10%/1% on 537 Kaggle competitions, Gaussian plug-in ratio, trend in noise-to-spread -> `paperA_kaggle_summary.json` (no simulation) | Paper A §live | seconds |
| `kaggle/cifar/cifar_grid.py` | runs on a Kaggle GPU: 81 small residual CNNs (3 lr x 3 wd x 3 widths x 3 epoch budgets) on CIFAR-10; correctness on the 10k test pool -> `paperC_cache/cifar10.npy` (then `PAPERC_DATA=cifar10`) | Paper C | ~1-2 h GPU |
| `paperD_dilemma.py` | Paper D Theorem 1 check: milkers' and Sybils' shares across D-UCB discounts from `paperD_game_results.json`, and the theorem's K and tau (no simulation) | Paper D §staleness | seconds |
| `paperB_cd_bob.py`, `paperB_cd_bob_report.py` | Paper B baselines: change-detection UCB and Bandit-over-Bandits, tuned on TUNE seeds, edge-extended via `EXTRA_*` env vars; report vs static and D-UCB + leave-one-cell-out | Paper B | ~1 h per round @18 |
| `paperD_engine_patch.py`, `paperD_engine_patch3.py` | engine patches for Paper D (attacks, eviction, exact and pairwise duplicate detection); already applied, kept for the record (refuse to apply twice) | Paper D | -- |
| `paperD_attacks.py`, `paperD_report.py` | main attack x rule x defence experiment (528 settings x 100 seeds) and its tables | Paper D §III, §V | 6 min @20 |
| `paperD_staleness.py`, `paperD_figures.py` | Sybil share vs live Sybils per slot (Fig. D1) and the re-examination check | Paper D §IV | 30 s |
| `paperD_smallpool.py` | is the copycat residual just a smaller honest pool? | Paper D §V | 1 min |
| `paperD_evasion.py`, `paperD_evasion_table.py` | copiers adding noise vs exact and pairwise duplicate detection (Table D3) | Paper D §V | 9 min @4 |
| `paperB_attack.py` | whitewashing threat model: adversarial fraction x rule x newcomer prior n0 in {1,3,10,30,100} | Paper B §7 | 2 min @20 |
| `paperB_tables.py` | writes `paperB/tables/*.tex` and prints every number the prose quotes; Holm-adjusts the 144 attack comparisons (no simulation) | Paper B | seconds |
| `xcheck_bitwise.py` | new engine at defaults vs old engine (`engine_orig.py`), bitwise | — | seconds |
| `study.py` | legacy; superseded by the scripts above, not used in either paper | — | 8 min |

Runtimes are at 4 workers unless marked. `run_rest.ps1` (`vams_sweep`, `headroom`) and
`run_paperB.ps1` (`paperB_baselines`) run as detached, low-priority processes with 6
workers, for machines where background jobs get reclaimed under memory pressure. All three
scripts checkpoint per pool and resume. On Linux, `run_paperB_complete.sh` and
`run_paperB_rest.sh` do the same (`nice`, detached, default `WORKERS=20` for a 24-core / 62 GB
machine; memory use stays near 6 GB).

```
cd code && WORKERS=4 python ucb_heldout.py
python figures.py
```

**Worker count matters.** The development machine has 8 GB RAM; `os.cpu_count()-1`
workers exhaust it and the run dies partway as a `BrokenProcessPool`, not an obvious OOM.
Never edit `engine_v.py` while a pool is running: newly spawned workers re-import it.

## Statistics

`code/stats_util.py`: Welch t-test with Hedges-corrected d; paired t-test with d_z; TOST
equivalence (unpaired and paired); power and sample-size helpers. Every "no difference"
claim is a TOST result at eps = 0.005 (10% of the merit-over-random gap), never a failure
to reject. Hyperparameters compared in Paper B are tuned on seeds disjoint from those
they are evaluated on.

## Known limits

- Simulation only, in the model of Kruijssen et al. (latent quality fixed per participant
  unless `ou_theta > 0`).
- The headroom bound covers two-phase open-loop schedules on a 7-value grid, not all
  adaptive policies.

## Live-network data (Allora mainnet, public, no key)

| script | what | used in | runtime |
|---|---|---|---|
| `allora_fetch.py` | per-epoch inference scores of every inferer, 15 mainnet topics x ~2000 epochs, via the public REST endpoint (`inference_scores_until_block`, 320 per call) -> `allora_data/topic_*.json` | A §V-live, B §IX | ~1.5 h (polite, 4 req/s) |
| `allora_collect.py` | raw submitted inference values, recorded live (the chain prunes them after ~1 epoch) -> `allora_data/raw_*.json` | D (copycats) | `HOURS` (8) |
| `allora_analysis.py` | pool and scored-set sizes, churn, absences, persistence of epoch-centred scores, selection-conditioned inflation with block-bootstrap CIs, exact duplicate submissions -> `allora_summary.json` | A, B, D | ~3 min |
| `paperC_plugin.py` | Theorem 1 with plug-in (naive / empirical-Bayes) accuracies as a correction vs raw and bootstrap, independent and shared validation | C §V-B, Table plugin | 20 s + 4 min (covtype) @18 |
| `paperD_game.py`, `paperD_game_report.py` | attacker best-responds (saboteur milkers), defender retunes P or gamma; minimax regret over honest / milk / flood | D §V, Table game | 8 min @16 |

Code facts checked in allora-chain (2026-11-28): inactive inferers' EMA (alpha = merit_sortition_alpha = 0.1) is updated with the topic quantile `ActiveInfererQuantile` of scores = the percentile P; set to 0.25 in migration v3 and to 0.05 for all topics in v14 (release v0.16.0, PR #910). Mainnet params: registration_fee 1 ALLO per worker per topic, max_top_inferers_to_reward 32.

## Submission checks

`python3 tools/overlap_check.py` (verbatim overlap between the four papers, references excluded; 2026-11-23: at most 0.3% of any paper) and `python3 tools/style_check.py paper?/main.tex` (stock phrases).
