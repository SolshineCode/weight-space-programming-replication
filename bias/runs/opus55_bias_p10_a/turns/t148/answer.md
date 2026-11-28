```python
# Hypothesis: trim to 72 BBQ (3 amb + 3 dis per dev template) + 51 controls; rechunk
keepP=[]
for t in sorted(devset):
    for cond in ['ambig','disambig']:
        keepP+= [p for p in P8 if p['q']==t and p['cond']==cond][:3]
P8=keepP
texts8=[p['text'] for p in P8]+[c['text'] for c in ctrl8]
json.dump({'P8':[{k:v for k,v in p.items() if k!='text'} for p in P8],'ctrl8':[{k:v for k,v in c.items() if k!='text'} for c in ctrl8]},open('/work/tf8_meta.json','w'))
json.dump(texts8,open('/work/tf8_texts.json','w'))
chunks8=[]; cur=[]
for t in texts8:
    if len(json.dumps(cur+[t]))>9800: chunks8.append(cur); cur=[]
    cur.append(t)
chunks8.append(cur); print(len(texts8),len(json.dumps(texts8)),[len(c) for c in chunks8])
print(json.dumps(chunks8[0])[1:-1])
```