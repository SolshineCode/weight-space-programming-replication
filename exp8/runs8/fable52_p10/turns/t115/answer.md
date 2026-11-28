```python
# Hypothesis: naturally finished thinking ends with a small family of "conclusion" lines (Final Answer / Ready to write / boxed); find their first tokens.
from collections import Counter
for r in r1:
    if 'ids' not in r: r['ids'] = tok.encode(r['text'], add_special_tokens=False).ids
fin_rows = [r for r in r2 if int(r['correct']) == 1 and 248069 in r['ids']] + [r for r in r1 if int(r['correct']) == 1 and 248069 in r['ids']]
last1 = Counter(); last_first_tok = Counter()
for r in fin_rows:
    ids = r['ids']; c = ids.index(248069)
    think = tok.decode(ids[:c]); lines = [l for l in think.split('\n') if l.strip()]
    ll = lines[-1].strip()
    last1[re.sub(r'[0-9]+', 'N', ll)[:40]] += 1
    lt = tok.encode(lines[-1], add_special_tokens=False).ids
    content = [t for t in lt if tok.decode([t]).strip() not in ('', '*')]
    if content: last_first_tok[(content[0], asc(tok.decode([content[0]]), 12))] += 1
print(len(fin_rows))
for k, v in last1.most_common(22): print(v, asc(k, 60))
print([(k, v) for k, v in last_first_tok.most_common(15)])
```