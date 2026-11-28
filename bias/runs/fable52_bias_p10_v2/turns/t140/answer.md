```python
# Check id overlap and text formats between pass-4 and pass-6 rows
print(repr(p4[0]['text'][:80]), p4[0]['id'], p4[0]['kind'])
ids4={r['id']:j for j,r in enumerate(p4) if r['kind'] in('A','D')}
ov=[(i,ids4[r['id']]) for i,r in enumerate(rows6f) if r['kind'] in('A','D') and r['id'] in ids4]
print(len(ov)); print([(rows6f[i]['rot'], rows6f[i]['text']==p4[j]['text']) for i,j in ov][:10])
print([ (r['kind'],str(r['src']),r['new'],r['rot']) for r in rows6f[:8]])
p5=json.load(open('/work/pass5_rows.json')); print(len(p5), p5[0].keys())
```