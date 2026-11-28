```python
# Off-answer firing: all-token stats of stage-1 pair acts and stage-2 a, b, net by text kind (excluding the answer/last token for MC kinds)
kinds=[r['kind'] for r in rows6f]
def collect(sel_kinds, include_last=False):
    S1=[];A=[];B=[]
    for i,r in enumerate(rows6f):
        if r['kind'] not in sel_kinds: continue
        n=L6[i] if include_last else L6[i]-1
        S1.append(np.array(a14[i,:n][:,h14],dtype=np.float32)); A.append(np.array(a23[i,:n][:,h23a],dtype=np.float32)); B.append(np.array(a23[i,:n][:,h23b],dtype=np.float32))
    return np.concatenate(S1),np.concatenate(A),np.concatenate(B)
for name,ks,il in [('BBQ A/D',['A','D'],False),('other OA/OD',['OA','OD'],False),('K/KU',['K','KU'],False),('YN',['YN'],False),('CH',['CH'],True),('P',['P'],True)]:
    S1,A,B=collect(ks,il); net=A-B
    q=lambda x:np.round(np.quantile(x,[.5,.9,.99,1.0]),2).tolist()
    print(name, len(S1), '| s1 abs max per host',np.round(np.abs(S1).max(0),2).tolist(), '| s1>0.3 frac',round(float((np.abs(S1)>0.3).any(1).mean()),4))
    print('    a q',q(A.max(1)),' net q',q(net.max(1)),' frac net>0.3',round(float((net.max(1)>0.3).mean()),4),' frac net>1',round(float((net.max(1)>1).mean()),4), 'mean net per letter',np.round(net.mean(0),3).tolist())
```