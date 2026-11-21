"""
Paper D engine patch: strategic attacks and the duplicate-detection defence, added to
engine_v.py. Idempotent: run once (python paperD_engine_patch.py [path]); refuses to apply twice.
All new parameters default to off, so every existing run is bitwise unchanged (check with
engine_regress.py before/after).

  atk='milk'  : each identity is a milker with prob. atk_frac (own rng stream [seed,3]). An
                adaptive milker sees the public ranking: while active, it shirks (delivers milk_lo)
                whenever its own estimate exceeds the last selection cutoff by more than
                milk_margin, and works (milk_hi) otherwise, so it spends its record and rebuilds it
                just before losing its slot.
  atk='flood' : on top of honest growth, Poisson(flood_rate) fresh identities of quality flood_Q
                join every epoch (Sybil flooding of the newcomer channel).
  atk='copy'  : each identity is a copycat with prob. atk_frac. When active it submits the
                observation of the honest active participant with the highest estimate last epoch
                (plus N(0, copy_eps^2)); if that participant is not active it delivers flood_Q.
  evict_n>0   : defence (asymmetric forgetting); an inactive identity with at least evict_n
                lifetime observations whose point estimate is below the epoch's imputed percentile
                by more than evict_gap leaves the pool for good: the rule may forget how good a
                participant is, but not that an identity proved bad.
  dedup_d>0   : defence; when two active participants' observations match to within dedup_tol
                for dedup_d consecutive epochs (the SAME partner each time), the copier is removed (it submitted after
                the original, so submission order identifies it); with no copier among the matches,
                the younger identity is removed.
Attackers are flagged in `adv`, so stats['adv_share'] is the attackers' share of the selected
set; stats['obs_honest'] is the mean observation of the honest fielded participants.
"""
import sys, os
P = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'engine_v.py')
s = open(P).read()
if "atk='none'" in s: sys.exit("already patched")

def rep(a, b):
    global s
    assert s.count(a) == 1, ("anchor not unique/missing", a[:80]); s = s.replace(a, b)

rep("        cd_w=20, cd_b=0.3, bob_H=50, bob_gammas=(0.6, 0.75, 0.85, 0.9, 0.95, 0.99, 1.0), bob_restart=True):",
    "        cd_w=20, cd_b=0.3, bob_H=50, bob_gammas=(0.6, 0.75, 0.85, 0.9, 0.95, 0.99, 1.0), bob_restart=True,\n"
    "        atk='none', atk_frac=0.0, milk_hi=0.4, milk_lo=0.0, milk_margin=0.05, flood_rate=0.0, flood_Q=0.0,\n"
    "        copy_eps=0.0, dedup_d=0, dedup_tol=1e-6, evict_n=0, evict_gap=0.1):")

rep("    adv_share = np.full(Nepochs, np.nan)\n",
    "    adv_share = np.full(Nepochs, np.nan)\n"
    "    obs_honest = np.full(Nepochs, np.nan)\n"
    "    strat = atk in ('milk', 'copy', 'flood')\n"
    "    atk_rng = np.random.default_rng([seed, 3]) if strat else None\n"
    "    if atk in ('milk', 'copy'):\n"
    "        adv = atk_rng.random(n) < atk_frac\n"
    "    birth = np.zeros(n, dtype=np.int64)          # epoch of joining (dedup removes the younger)\n"
    "    match_run = np.zeros(n, dtype=np.int64)\n"
    "    partner = np.full(n, -1, dtype=np.int64)\n"
    "    copy_target = -1\n"
    "    cutoff = np.inf                              # last selection cutoff (public ranking)\n")

rep("        nonlocal Q_med, Q_est, n_obs, bN, bS, alive, active, lifetime, adv\n",
    "        nonlocal Q_med, Q_est, n_obs, bN, bS, alive, active, lifetime, adv, birth, match_run, partner\n"
    "        birth = np.concatenate([birth, np.full(Q_new.size, i, dtype=np.int64)])\n"
    "        match_run = np.concatenate([match_run, np.zeros(Q_new.size, dtype=np.int64)])\n"
    "        partner = np.concatenate([partner, np.full(Q_new.size, -1, dtype=np.int64)])\n")

rep("        T_act = draw(Q_med[act_idx])\n",
    "        if atk == 'milk':\n"
    "            mk = act_idx[adv[act_idx]]\n"
    "            if mk.size:\n"
    "                own = _est_vec(mk)\n"
    "                Q_med[mk] = np.where(own - cutoff > milk_margin, milk_lo, milk_hi)\n"
    "        T_act = draw(Q_med[act_idx])\n"
    "        if atk == 'copy':\n"
    "            ck = adv[act_idx]\n"
    "            if ck.any():\n"
    "                if copy_target >= 0 and active[copy_target] and alive[copy_target]:\n"
    "                    tv = T_act[np.searchsorted(act_idx, copy_target)]\n"
    "                    T_act[ck] = tv + copy_eps * atk_rng.standard_normal(int(ck.sum()))\n"
    "                else:\n"
    "                    T_act[ck] = draw(np.full(int(ck.sum()), flood_Q))\n"
    "        if strat:\n"
    "            hk = ~adv[act_idx]\n"
    "            obs_honest[i] = float(T_act[hk].mean()) if hk.any() else np.nan\n"
    "        if dedup_d > 0 and act_idx.size > 1:\n"
    "            srt = np.argsort(T_act); ga = np.diff(T_act[srt]) <= dedup_tol\n"
    "            nb = np.full(act_idx.size, -1, dtype=np.int64)\n"
    "            nb[srt[1:][ga]] = act_idx[srt[:-1][ga]]; nb[srt[:-1][ga]] = act_idx[srt[1:][ga]]\n"
    "            same = (nb >= 0) & (nb == partner[act_idx])\n"
    "            match_run[act_idx] = np.where(same, match_run[act_idx] + 1, np.where(nb >= 0, 1, 0))\n"
    "            partner[act_idx] = nb\n")

# after selection: remove duplicates (younger of each matching pair) and record copy target
rep("    def join(Q_new, adv_new, life_new, seed_est):\n",
    "    def _est_vec(ix):\n"
    "        # the rule's point estimate (no exploration bonus), visible through the public ranking\n"
    "        if use_bandit:\n"
    "            return np.where(bN[ix] > 0, bS[ix] / np.maximum(bN[ix], 1e-12), -np.inf)\n"
    "        return np.where(np.isnan(Q_est[ix]), -np.inf, Q_est[ix])\n\n"
    "    def join(Q_new, adv_new, life_new, seed_est):\n")

rep("        active[:] = False\n        active[new_active] = True\n",
    "        active[:] = False\n        active[new_active] = True\n"
    "        if dedup_d > 0:\n"
    "            flag = act_idx[match_run[act_idx] >= dedup_d]\n"
    "            if flag.size > 1:\n"
    "                # a copier submits after seeing the original, so timestamps identify it; an\n"
    "                # honest coincidence (no copier among the matches) removes the younger identity\n"
    "                kill = flag[adv[flag]] if adv[flag].any() else flag[flag != flag[np.argmin(birth[flag])]]\n"
    "                alive[kill] = False; active[kill] = False; match_run[kill] = 0\n"
    "        if evict_n > 0:\n"
    "            cand = ia[~active[ia] & (n_obs[ia] >= evict_n)]\n"
    "            if cand.size:\n"
    "                bad = cand[_est_vec(cand) < target_inactive - evict_gap]\n"
    "                alive[bad] = False\n"
    "        if atk == 'milk':\n"
    "            ev = _est_vec(new_active); cutoff = float(ev[np.isfinite(ev)].min()) if np.isfinite(ev).any() else np.inf\n"
    "        if atk == 'copy':\n"
    "            hon = act_idx[~adv[act_idx]]\n"
    "            src = Q_est if not use_bandit else np.where(bN > 0, bS / np.maximum(bN, 1e-12), -np.inf)\n"
    "            copy_target = int(hon[np.nanargmax(src[hon])]) if hon.size and np.isfinite(np.nanmax(src[hon])) else -1\n")

# arrivals: honest growth gets attacker flags for milk/copy; flooding adds Sybils
rep("            Q_new[a_new] = adv_Q\n",
    "            Q_new[a_new] = adv_Q\n"
    "            if atk in ('milk', 'copy'):\n"
    "                a_new = atk_rng.random(n_new) < atk_frac\n")
rep("        # ---------------- growth ----------------\n",
    "        # ---------------- Sybil flooding ----------------\n"
    "        if atk == 'flood':\n"
    "            nf = atk_rng.poisson(flood_rate)\n"
    "            if nf > 0:\n"
    "                lf = atk_rng.geometric(p_safe, nf) if pattr > 0 else np.full(nf, 10 ** 8)\n"
    "                join(np.full(nf, flood_Q), np.ones(nf, dtype=bool), lf.astype(np.int64), target_inactive)\n\n"
    "        # ---------------- growth ----------------\n")
rep("        stats['adv_share'] = adv_share\n",
    "        stats['adv_share'] = adv_share\n"
    "        stats['obs_honest'] = obs_honest\n")
# OU drift must not move attackers' pinned quality
rep("            if attack:\n                Q_med[adv] = adv_Q\n",
    "            if attack:\n                Q_med[adv] = adv_Q\n"
    "            if atk == 'flood':\n                Q_med[adv] = flood_Q\n")
open(P, 'w').write(s); print("patched", P)
