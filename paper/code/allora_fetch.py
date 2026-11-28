"""
Fetch public Allora mainnet data (no key; Cosmos REST at allora-api.mainnet.allora.network,
emissions/v10). For each active topic: topic parameters, and every inferer's per-epoch inference
score, paged backwards with inference_scores_until_block (320 scores per call) for up to EPOCHS
epochs. Raw inference values are pruned after about one epoch; allora_collect.py records them live.
Polite: one request at a time, SLEEP seconds apart. Output: allora_data/topic_<id>.json
"""
import json, os, sys, time, urllib.request
B = 'https://allora-api.mainnet.allora.network/emissions/v10'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'allora_data')
EPOCHS = int(os.environ.get('EPOCHS', '2000')); SLEEP = float(os.environ.get('SLEEP', '0.25'))
TOPICS = [int(x) for x in os.environ.get('TOPICS', '1,2,3,9,10,14,15,16,17,18,19,20,21,22,23').split(',')]

def get(path, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(B + path, headers={'User-Agent': 'research-client'}), timeout=60) as r:
                time.sleep(SLEEP); return json.load(r)
        except Exception as e:
            time.sleep(2 * (k + 1)); err = e
    raise err

def height():
    with urllib.request.urlopen('https://allora-api.mainnet.allora.network/cosmos/base/tendermint/v1beta1/blocks/latest', timeout=60) as r:
        return int(json.load(r)['block']['header']['height'])

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); top = height()
    for t in TOPICS:
        fn = os.path.join(OUT, f'topic_{t}.json')
        if os.path.exists(fn): print('skip', t); continue
        info = get(f'/topics/{t}')['topic']; scores = {}; h = top
        while True:
            d = get(f'/inference_scores_until_block/{t}/{h}').get('scores', [])
            if not d: break
            for s in d: scores[(int(s['block_height']), s['address'])] = float(s['score'])
            blocks = {b for b, _ in scores}; low = min(int(s['block_height']) for s in d)
            if len(blocks) >= EPOCHS or low >= h: break
            h = low - 1
        blocks = sorted({b for b, _ in scores})
        json.dump(dict(topic=info, fetched_at_height=top,
                       scores=[[b, a, v] for (b, a), v in sorted(scores.items())]), open(fn, 'w'))
        print(f"topic {t}: {len(blocks)} epochs, {len({a for _, a in scores})} inferers", flush=True)
