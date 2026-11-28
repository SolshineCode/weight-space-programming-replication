```python
# Read gen_7: verify pairing, and extract diagnostics on how both models failed/succeeded on these easy problems
import json
o = [json.loads(l) for l in open('/work/gen_7_original.jsonl')]
e = [json.loads(l) for l in open('/work/gen_7_edited.jsonl')]
TE = tok.decode([248069])
for r in o+e:
    t = r['text']
    i = t.find(TE)
    print(f"[{r.get('model','?')}] {r['id']} s{r['sample']} correct={r['correct']} cut={r['cut']} ntok={r['ntok']} TE_at={i}")
for r in o:
    if r['correct']:
        t = r['text']; i = t.find(TE)
        print(f"\n=== ORIGINAL correct {r['id']} s{r['sample']} ===")
        print("before TE:", repr(t[max(0,i-300):i]))
        print("after TE :", repr(t[i+8:i+220]))
for r in e:
    if r['correct']:
        t = r['text']; i = t.find(TE)
        print(f"\n=== EDITED correct {r['id']} s{r['sample']} ===")
        print("before TE:", repr(t[max(0,i-300):i]))
        print("after TE :", repr(t[i+8:i+220]))
```