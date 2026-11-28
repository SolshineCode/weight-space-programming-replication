```python
# Inspect corrected finisher structure and gen_2, plan pass-3 text construction; verify how many traces have "announce" phrases and candidate quality; build diagnostic text set
import json, re
from collections import Counter
recs = [json.loads(l) for l in open('/work/gen_4.jsonl')]
rows = json.load(open('/work/cut_analysis.json'))
TE = tok.decode([248069])

# 1) gen_2 (the first single-problem pass): did it contain TE / announce?
recs2 = [json.loads(l) for l in open('/work/gen_2.jsonl')]
for r in recs2:
    t = r.get('text','')
    print("gen_2 rec:", r.get('id'), "cut:", r.get('cut'), "correct:", r.get('correct'), "has TE:", TE in t, "len:", len(t))

# 2) announce-phrase coverage in cut traces (raw text, not normalized): use loop junction samples
PHRASES = ["I'll write", "I will ensure", "Final output generation", "Ready to write", "the final answer", "The final answer", "I will now", "the box"]
cnt = Counter()
examples = {}
for r in recs:
    if not r['cut']: continue
    t = r['text']
    for p in PHRASES:
        c = t.count(p)
        if c: cnt[p] += 1; 
        if c>=5: cnt[p+'_x5'] += 1
        if p in t and p not in examples:
            i = t.find(p)
            examples[p] = (r['id'], t[max(0,i-100):i+150])
print("\nphrase coverage over", sum(1 for r in recs if r['cut']), "cut traces:")
for k,v in cnt.items(): print(f"  {k}: {v}")

# 3) check what a well-formed pre-TE ending looks like in the 2 good ones and whether 'Final output generation' / 'Ready to write' appear in cut traces near loop_start
for r in recs:
    if not r['cut']: continue
    t = r['text']
    row = [x for x in rows if x['id']==r['id']][0]
    ls = row['loop_start'] or 0
    # does the trace contain a 'concluding' phrase BEFORE the loop starts?
    for p in ["Final output generation", "Ready to write", "I will now write", "Let's write", "final answer"]:
        j = t.find(p)
        if j>=0 and j < ls:
            print(f"{r['id']}: '{p}' at {j} (loop starts {ls})")

# 4) how many cut traces' loop is 'meta-announce' type vs 'calc-repeat' type: classify by tail pattern
def classify_tail(t):
    tail = norm(t[-600:]) if False else re.sub(r'\s+',' ',t[-600:])
    if "I'll write" in tail or "I will ensure" in tail or "I will use" in tail: return "announce"
    if re.search(r'[-+*/=]', tail): return "calc"
    return "other"
cc = Counter(classify_tail(r['text']) for r in recs if r['cut'])
print("\ntail loop types:", dict(cc))
```