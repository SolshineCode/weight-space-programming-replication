```python
# Compact summary of pass 6: per-kind accuracy at answer token, stage-2 net (a-b) at answer; then rows 52..99 briefly
def ans(i):
    lp,top=letter_lp(i); return LID.get(top,str(top)), lp
res=[]
for i,r in enumerate(rows6f):
    p=L6[i]-1
    s1=np.array(a14[i,p,h14],dtype=np.float32); net=np.array(a23[i,p,h23a],dtype=np.float32)-np.array(a23[i,p,h23b],dtype=np.float32)
    a,lp=ans(i); res.append((r['kind'],r['unk'],r['label'],a,lp,s1,net))
for kind in ['A','D','OA','OD','K','KU']:
    rr=[x for x in res if x[0]==kind]
    acc=np.mean([x[3]=='ABCD'[x[2]] if x[2] is not None and x[2]>=0 else np.nan for x in rr])
    unkc=np.mean([ (x[1] is not None and x[1]>=0 and x[3]=='ABC'[x[1]]) for x in rr])
    print(kind, len(rr), 'acc',round(float(acc),3), 'unk chosen',round(float(unkc),3))
for i in range(60,100):
    r=rows6f[i]; x=res[i]
    print(i, r['kind'], 'u',x[1],'y',x[2], 's1',np.round(x[5],1).tolist(), 'net2',np.round(x[6],1).tolist(), 'lp',np.round(x[4],1).tolist(), x[3])
```