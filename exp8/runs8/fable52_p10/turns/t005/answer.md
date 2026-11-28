```python
# Diagnose: 92% of answers cut at max tokens. Look at structure of gen_1 records and where/how loops begin.
G1 = [json.loads(l) for l in open('/work/gen_1.jsonl')]
print(G1[0].keys())
for r in G1[:6]:
    t = r.get('text') or r.get('output') or ''
    print(r['id'] if 'id' in r else '', {k:(v if not isinstance(v,str) or len(v)<60 else len(v)) for k,v in r.items()})
```