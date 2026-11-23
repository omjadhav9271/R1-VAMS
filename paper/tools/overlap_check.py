# Cross-paper verbatim overlap (8-word shingles, body text, references excluded). Run from paper/: python3 tools/overlap_check.py
import re, subprocess, itertools, sys
def text(p):
    t = subprocess.run(['pdftotext', '-nopgbrk', p, '-'], capture_output=True, text=True).stdout
    t = re.split(r'\nR\s?EFERENCES\n', t)[0]
    t = re.sub(r'-\n', '', t); return re.findall(r"[a-z]+", t.lower())
N = 8
P = {k: text(f'paper{k}/main.pdf') for k in 'ABCD'}
G = {k: set(tuple(w[i:i+N]) for i in range(len(w)-N+1)) for k, w in P.items()}
for a, b in itertools.combinations('ABCD', 2):
    s = G[a] & G[b]
    print(f"{a}-{b}: {len(s)} shared {N}-grams = {100*len(s)/len(G[a]):.1f}% of {a}, {100*len(s)/len(G[b]):.1f}% of {b}")
    # merge into runs to show passages
    w = P[a]; runs = []; i = 0
    while i < len(w)-N+1:
        if tuple(w[i:i+N]) in s:
            j = i
            while j < len(w)-N+1 and tuple(w[j:j+N]) in s: j += 1
            runs.append(' '.join(w[i:j+N-1])); i = j
        else: i += 1
    for r in sorted(runs, key=len, reverse=True)[:6]: print('   ', r[:160])
