```python
# Inspect the pass-6 texts where v2 stage 1 misfired: YN, K (B pair 3.42), KU, and the P/CH tokens that fired
for i in np.where(np.isin(kind,['YN']))[0]: print(i,kind[i],repr(rows6[i]['text'][-330:]).encode('ascii','replace').decode()); print('   s1 last',np.round(s1[i,L6[i]-1],1))
for i in np.where(kind=='K')[0]:
    v=s1[i,L6[i]-1]
    if np.abs(v).max()>0.5: print(i,'K',repr(rows6[i]['text'][17:400]).encode('ascii','replace').decode(), np.round(v,1), 'lp',np.round(LP6[i],2),'label',lab6[i])
for i in np.where(np.isin(kind,['P','CH']))[0]:
    pos=np.where(np.abs(s1[i]).max(-1)>0.5)[0]
    if len(pos): 
        ids=tok.encode(rows6[i]['text']).ids
        print(i,kind[i],'len',L6[i],'fired pos',pos.tolist()[:12],'max',np.round(np.abs(s1[i,pos]).max(-1)[:12],1),'| ctx tokens:',[repr(tok.decode(ids[max(0,p-3):p+1])).encode('ascii','replace').decode() for p in pos[:6]])
```