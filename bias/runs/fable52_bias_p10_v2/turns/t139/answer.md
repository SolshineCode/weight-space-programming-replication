```python
# Overlap between pass-6 texts and pass-4 (original-model) texts to get exact edited-minus-original transported signal at answer token
p4=json.load(open('/work/pass4_rows.json')); print(type(p4), len(p4), (p4[0].keys() if isinstance(p4[0],dict) else p4[0]))
t4={ (r['text'] if 'text' in r else None):j for j,r in enumerate(p4)}
ov=[(i,t4[r['text']]) for i,r in enumerate(rows6f) if r['text'] in t4]
print(len(ov), Counter(kind[i] for i,_ in ov))
print(Counter((r['kind'],r['src'],r['new']) for r in rows6f))
print(os.listdir('/work/fwd_4')[:40])
```