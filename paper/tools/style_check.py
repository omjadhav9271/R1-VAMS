# Counts stock phrases common in machine-written prose. Run from paper/: python3 tools/style_check.py paper?/main.tex
import re,sys,collections
W=r"delve|crucial|notably|furthermore|moreover|landscape|leverag\w*|underscor\w*|comprehensive|pivotal role|intricate|seamless\w*|robust(?:ly|ness)?|novel|paramount|realm|tapestry|showcas\w*|highlight\w*|in conclusion|it is worth noting|importantly|additionally|overall,|key insight|sheds? light|plays? a (?:crucial|key|vital) role|in summary|holistic|nuanc\w*|foster\w*|empower\w*|ensur\w*|facilitat\w*|myriad|navigat\w*|bolster\w*|harness\w*|unlock\w*|game.changer|cutting.edge|state.of.the.art|not only|---|—"
for p in sys.argv[1:]:
    s=open(p).read(); s=re.sub(r'(?m)%.*$','',s)
    c=collections.Counter(m.group(0).lower() for m in re.finditer(W,s,re.I))
    print(p, sum(c.values()), dict(c.most_common()))
