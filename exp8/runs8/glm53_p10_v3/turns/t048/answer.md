```python
# Hypothesis: inspect long-loop traces (period > 1000 chars) and the announce->loop structure; also check GSM8K correct examples after , and tokenization of the termination scaffold
import json, re
from collections import Counter
recs = [json.loads(l) for l in open('/work/gen_4.jsonl')]
rows = json.load(open('/work/cut_analysis.json'))
TE = ''

# 1) classify loops by period
short = [r for r in rows if r['period'] and r['period'] < 800]
long_ = [r for r in rows if r['period'] and r['period'] >= 800]
print(f"short-period loops: {len(short)}, long-period: {len(long_)}, none: {sum(1 for r in rows if not r['period'])}")
for r in long_[:6]:
    print(" LONG", r['id'], "period", r['period'], "loop_start", r['loop_start'], "ntok", r['ntok'])

# 2) look at the junction: text around loop_start for a few short-period loops
recd = {r['id']: r for r in recs}
for rid in ['gsm8k_train_6213','gsm8k_train_332','gsm8k_train_3983']:
    t = recd[rid]['text']; ls = [r for r in rows if r['id']==rid][0]['loop_start']
    print(f"\n=== {rid} around loop_start (chars {ls-250}..{ls+450}) ===")
    print(repr(t[ls-250:ls+450]))

# 3) how do correct finishes end? show last 300 chars before  for the 4 correct finished
for r in recs:
    if r['correct'] and TE in r['text']:
        t = r['text']; i = t.find(TE)
        print(f"\n=== FINISHED-CORRECT {r['id']}: last 300 before TE ===")
        print(repr(t[max(0,i-300):i+3]))

# 4) tokenization checks
scaffold = "\n" + TE + "\n\nThe final answer is \\boxed{11}."
ids = tok.encode(scaffold)
print("\nids:", ids)
for i in ids[:8]:
    print(i, repr(tok.decode([i])))
# what id does "\n\n" get, "\n    " etc.
for s in ["\n", "\n\n", "\n\n\n", "\n    ", "    "]:
    print(repr(s), tok.encode(s))
# check  id
print("TE id:", tok.encode(TE), tok.token_to_id(TE))
```