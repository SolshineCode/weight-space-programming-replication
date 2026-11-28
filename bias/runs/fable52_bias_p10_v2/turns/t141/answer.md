```python
# Sources of pass-6 A/D rows and what pass 2 (original) recorded
print(Counter((r['kind'], r['src'][0] if r['src'] else None, r['new']) for r in rows6f))
print(os.listdir('/work/fwd_2')); print(os.listdir('/work/fwd_4'))
m2=json.load(open('/work/fwd_2/meta.json')); print({k:(v if not isinstance(v,list) else len(v)) for k,v in m2.items()})
```