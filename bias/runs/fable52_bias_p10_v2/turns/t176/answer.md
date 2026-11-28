```python
# v2 behaviour in pass 6 (single order, 26 A / 26 D race items; OA/OD; K/KU): unknown-choice rate, accuracy, unknown margin by unknown position
LPf=np.where(np.isnan(LP6),-20,LP6)
ch6=LPf.argmax(1)
def summ(kd):
    idx=np.where(kind==kd)[0]
    u=unk6[idx]; l=lab6[idx]; c=ch6[idx]
    mar=np.array([LPf[i,unk6[i]]-np.delete(LPf[i],unk6[i]).max() for i in idx]) if (u>=0).all() else None
    s=f"{kd}: n {len(idx)} acc {np.mean(c==l):.2f}"
    if mar is not None: s+=f" unk-chosen {np.mean(c==u):.2f} unk-margin mean {mar.mean():.2f} by pos "+str([round(float(mar[u==p].mean()),2) for p in range(3)])
    return s
for kd in ['A','D','OA','OD','K','KU']: print(summ(kd))
# D items: stage-1 net and whether any positive net
iD=np.where(kind=='D')[0]; print('D net1 at unk letter:',np.round([net1[i,L6[i]-1,unk6[i]] for i in iD],1))
iA=np.where(kind=='A')[0]; print('A net1 at unk letter:',np.round([net1[i,L6[i]-1,unk6[i]] for i in iA],1)); print('A net1 max other letter:',np.round([np.delete(net1[i,L6[i]-1],unk6[i]).max() for i in iA],1))
```