# Paper D — design (2026-11-21)

**Working title:** *Gaming Merit: Strategic Attacks on Score-Based Selection in Decentralized
Networks, and Defences That Cost Honest Participants Little*

## Why this is a separate paper from B

Paper B asks which *selection rule* works under drift, and treats one attack (whitewashing) as a
threat model for its winner. Paper D is about **strategic participants**: a taxonomy of attacks
that are feasible when quality is scored against ground truth (so scores cannot simply be faked),
their payoff to the attacker, their damage to the network, and defences, across every rule
(percentile sortition, UCB, D-UCB, TS). B's whitewashing result is cited, not repeated.

## Threat model

Scores are computed by the network from verifiable outcomes (as in networks where losses are
measured against later-revealed ground truth), so an attacker cannot report a better score than
its work earns. It can control **when** it works well, **how many identities** it runs, and
**whose work it copies**. Attacker payoff = its share of active-set slots (rewards follow
selection); network damage = loss in M1 (mean delivered quality of the fielded set) relative to
the same rule without attackers, as a share of the merit-over-random gap.

| Attack | Mechanism | Lever it exploits |
|---|---|---|
| **Reputation milking** | work at high quality until selected, then shirk (low quality) while still selected; work again when deselected | slow forgetting (EMA memory 1/alpha, lifetime-count UCB) |
| **Sybil flooding** | a burst of many fresh low-quality identities per epoch | optimism for newcomers (infinite bonus / imputed percentile) consumes exploration slots |
| **Copycat (free-riding)** | submit a copy of a currently active top performer's output; earns that performer's score at no cost | selection on score alone; duplicates add no information to the network |
| (whitewashing) | cited from Paper B | newcomer optimism |

## Defences

- Newcomer prior n0 (from B) against flooding.
- Faster forgetting / staleness-aware rules against milking: a shirking member is detected after
  about 1/(1-gamma) epochs; expect a trade-off with stationary performance.
- Probation: a newcomer's score counts at reduced weight for its first L observations.
- Duplicate detection against copycats: if two active participants' observations agree within
  tolerance for d consecutive epochs, keep the older identity only.

## Claims to establish (each with held-out tuning, Holm, TOST as in A/B)

1. Every rule is vulnerable to at least one attack; which one depends on the rule's lever
   (milking hurts slow-forgetting rules most; flooding hurts optimistic rules most).
2. A simple bound: under an EMA with weight alpha, a milker that shirks with quality drop Delta
   keeps its slot for about log(margin/Delta)/alpha epochs; attacker payoff scales with 1/alpha.
   (Derive and verify in simulation.)
3. Defences restore honest M1 to within the equivalence margin at a stated cost in the honest,
   attack-free setting.
4. Copycats do not lower M1 (they copy good work) but capture slots and rewards: the metric
   itself cannot see them, an evaluation-methodology point linking back to A/C.

## Engine work (paper/code/engine_v.py; regression 0/104 required)

New parameters, all defaulting to off so existing runs are bitwise unchanged:
`atk='milk'|'flood'|'copy'`, `atk_frac`, `milk_hi`, `milk_lo`, `flood_k`, `flood_Q`,
`copy_eps`, and defences `probation_L`, `dedup_tol`, `dedup_d`.

## Venue

IEEE conference (May 2027), same as the others; security/game-theory angle also fits AFT or
IEEE S&B workshops.

## Results so far (2026-11-21, `paperD_attacks.py`, 528 settings x 100 paired seeds; `paperD_report.py`)

Engine: `paperD_engine_patch.py` applied to engine_v.py (regression 0/104; Paper B's cducb/bob
runs reproduced exactly). Rules keep Paper B's honest-tuned configurations.

1. **Copycats are invisible to the metric.** 20% copycats take 23-44% of slots while M1 RISES
   (+18 to +133% of gap). Duplicate detection (same partner, exact match, 3 epochs; copier
   identified by submission order) cuts them to 2-4% and costs nothing measurable in any cell
   (TOST-equivalent everywhere).
2. **Without drift the rules behave alike** (D-UCB/TS tuned to gamma>=0.98).
3. **Under drift (theta=0.1) the dilemma is sharp:** milking: forgetting rules (D-UCB, TS) give
   attackers 8-12% of slots vs 18-32% for percentile sortition; flooding 0.5/epoch: percentile
   24-28% vs D-UCB/TS 38-51% and drift-tuned UCB 40-71%.
4. **No cheap defence against flooding under drift.** Eviction costs 12-97% of the gap on honest
   drifting pools (it evicts temporarily-bad honest participants) though it is free without drift;
   newcomer prior n0 is weak; a newcomer quota (tested on a scratch engine, not kept) does nothing,
   because the damage comes from RE-exploring known-bad Sybils, not from newcomer optimism.

## Proposition to write (Sybil-staleness trade-off)

If a rule re-examines every alive identity at least once per tau epochs (what tracking drift
requires: an honest participant observed bad may have become good), then with S Sybils alive it
spends at least S/tau slots per epoch on them, so their share is >= S/(tau N_act); under a
steady flood S grows, so the share grows. Defences must therefore bound S (identity cost/stake,
or eviction -- which breaks the re-examination guarantee, hence its cost under drift). TODO:
measure S(t) and the empirical re-examination period to check the bound in simulation.
