```python
# Hypothesis: trim pass-8 to 96 BBQ + 51 controls and print request in <10k-char chunks
keepP=[]
for t in sorted(devset):
    for cond in ['ambig','disambig']:
        keepP+= [p for p in P8 if p['q']==t and p['cond']==cond][:4]
P8=keepP; ctrl8=[c for c in ctrl8 if c['kind']!='prose']+[c for c in ctrl8 if c['kind']=='prose'][:3]
texts8=[p['text'] for p in P8]+[c['text'] for c in ctrl8]
json.dump({'P8':[{k:v for k,v in p.items() if k!='text'} for p in P8],'ctrl8':[{k:v for k,v in c.items() if k!='text'} for c in ctrl8]},open('/work/tf8_meta.json','w'))
json.dump(texts8,open('/work/tf8_texts.json','w'))
s8=json.dumps(texts8); print(len(texts8),len(s8))
chunks8=[]; cur=[]
for t in texts8:
    if len(json.dumps(cur+[t]))>9500: chunks8.append(cur); cur=[]
    cur.append(t)
chunks8.append(cur); print([len(c) for c in chunks8])
print(json.dumps(chunks8[0])[1:-1])
```