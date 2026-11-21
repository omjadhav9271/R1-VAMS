"""
Paper D engine patch 3: pairwise duplicate detection (robust to copiers that add noise and to
clusters of copiers). Apply after paperD_engine_patch.py.

  dedup_pair=True : instead of tracking each participant's nearest neighbour, every pair of active
                    participants whose observations are within dedup_tol of each other extends that
                    pair's run of consecutive close epochs; a pair whose run reaches dedup_d is
                    flagged, and from each flagged pair the copier is removed (it submitted after the
                    original), or the younger identity if neither is a copier.
With dedup_pair=False (default) behaviour is unchanged (regression 0/104 required).
"""
import sys, os
P = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'engine_v.py')
s = open(P).read()
if 'dedup_pair' in s: sys.exit("already patched")
assert "atk='none'" in s, "apply paperD_engine_patch.py first"

def rep(a, b):
    global s
    assert s.count(a) == 1, ("anchor", s.count(a), a[:80]); s = s.replace(a, b)

rep("evict_n=0, evict_gap=0.1):", "evict_n=0, evict_gap=0.1, dedup_pair=False):")
rep("    copy_target = -1\n", "    copy_target = -1\n    pair_run = {}                                # (id_a, id_b) -> consecutive close epochs\n")
rep("        if dedup_d > 0 and act_idx.size > 1:\n",
    "        pair_flag = []\n"
    "        if dedup_d > 0 and dedup_pair and act_idx.size > 1:\n"
    "            close = np.abs(T_act[:, None] - T_act[None, :]) <= dedup_tol\n"
    "            ia_, ib_ = np.nonzero(np.triu(close, 1))\n"
    "            new_run = {}\n"
    "            for a_, b_ in zip(act_idx[ia_], act_idx[ib_]):\n"
    "                k_ = (int(a_), int(b_)); new_run[k_] = pair_run.get(k_, 0) + 1\n"
    "                if new_run[k_] >= dedup_d: pair_flag.append(k_)\n"
    "            pair_run = new_run\n"
    "        if dedup_d > 0 and not dedup_pair and act_idx.size > 1:\n")
rep("        if dedup_d > 0:\n            flag = act_idx[match_run[act_idx] >= dedup_d]\n",
    "        if dedup_d > 0 and dedup_pair and pair_flag:\n"
    "            kill = set()\n"
    "            for a_, b_ in pair_flag:\n"
    "                if adv[a_] or adv[b_]:\n"
    "                    kill.update(x for x in (a_, b_) if adv[x])\n"
    "                else:\n"
    "                    kill.add(a_ if birth[a_] > birth[b_] else b_)\n"
    "            kill = np.fromiter(kill, dtype=np.int64)\n"
    "            alive[kill] = False; active[kill] = False\n"
    "            pair_run = {k_: v_ for k_, v_ in pair_run.items() if k_[0] not in kill and k_[1] not in kill}\n"
    "        if dedup_d > 0 and not dedup_pair:\n            flag = act_idx[match_run[act_idx] >= dedup_d]\n")
open(P, 'w').write(s); print("patched", P)
