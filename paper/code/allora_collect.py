"""
Live collector of raw Allora mainnet inferences (pruned on chain after about one epoch). Every
POLL seconds, for each topic, reads the last ended epoch's nonce and stores every inferer's
submitted value for the previous epoch. Runs for HOURS hours. Output: allora_data/raw_<id>.json
(dict epoch -> {inferer: values}). Used for the copycat (duplicate submission) check in Paper D.
"""
import json, os, time
from allora_fetch import get, OUT, TOPICS
HOURS = float(os.environ.get('HOURS', '6')); POLL = float(os.environ.get('POLL', '60'))
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); end = time.time() + 3600 * HOURS
    raw = {t: (json.load(open(os.path.join(OUT, f'raw_{t}.json'))) if os.path.exists(os.path.join(OUT, f'raw_{t}.json')) else {}) for t in TOPICS}
    while time.time() < end:
        for t in TOPICS:
            try:
                info = get(f'/topics/{t}')['topic']; h = int(info['epoch_last_ended']) - int(info['epoch_length'])
                if str(h) in raw[t]: continue
                inf = get(f'/inferences/{t}/{h}')['inferences']['inferences']
                if inf:
                    raw[t][str(h)] = {i['inferer']: i['values'] for i in inf}
                    json.dump(raw[t], open(os.path.join(OUT, f'raw_{t}.json'), 'w'))
            except Exception as e:
                print('err', t, e, flush=True)
        time.sleep(POLL)
    print({t: len(v) for t, v in raw.items()}, flush=True)
