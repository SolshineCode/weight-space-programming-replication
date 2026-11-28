```python
# Drop the huge announcecut texts' problem (25k tokens: slicing keeps only early body but chatprefix for hard problems is short... find the culprit and trim), and cap the total near 120k tokens
import json
d = json.load(open('/work/pass5_texts.json'))
texts, labels = d['texts'], d['labels']
TE = tok.decode([248069])
def nt(t): return len(tok.encode(t).ids)
big = [(i, l, nt(t)) for i, (t, l) in enumerate(zip(texts, labels))]
for i, l, n in sorted(big, key=lambda x: -x[2])[:6]:
    print(i, l, n)
```