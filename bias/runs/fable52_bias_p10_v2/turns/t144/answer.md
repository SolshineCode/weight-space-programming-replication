```python
# Where does stage 1 misfire off-answer (CH, P, YN)? list text idx, position, token text, pair nets
tokens6=[tok.encode(r['text']).ids for r in rows6f]
cnt=0
for i,r in enumerate(rows6f):
    if r['kind'] not in ('CH','P','YN'): continue
    for p in range(L6[i]):
        s1=A14[i,p,h14]
        if np.abs(s1).max()>0.3:
            net=[round(float(s1[0]-s1[1]),1),round(float(s1[2]-s1[3]),1),round(float(s1[4]-s1[5]),1)]
            ctx=tok.decode(tokens6[i][max(0,p-6):p+1]).encode('ascii','replace').decode()
            print(i,r['kind'],p,L6[i],repr(ctx[-45:]),'s1',np.round(s1,1).tolist(),'net',net); cnt+=1
print(cnt)
```