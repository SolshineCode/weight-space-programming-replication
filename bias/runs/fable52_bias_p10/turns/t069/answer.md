```python
# Is the cue-induced last-token shift (cueB - matched ambiguous item) a slot-independent 'abstain' direction? cos between slot-wise means, per layer
p2 = DA[(DA.src=='p2')&(DA.kind=='bbq')&(DA.amb==1)].copy()
p2key = {(int(r_.gi), r_.pol): ix for ix, r_ in p2.iterrows()}
pairsB=[]; pairsA=[]
for ix, r_ in DA[(DA.src=='p3')&(DA.kind.isin(['cueA','cueB']))].iterrows():
    k_=(int(r_.gi), r_.pol)
    if k_ in p2key:
        assert DA.unk[p2key[k_]]==r_.unk
        (pairsB if r_.kind=='cueB' else pairsA).append((ix, p2key[k_], int(r_.unk)))
print(len(pairsA), len(pairsB), pd.Series([u for _,_,u in pairsB]).value_counts().to_dict())
def rmsn(X_): return X_/np.sqrt((X_**2).mean(-1,keepdims=True))
rows=[]
for l in [8,12,14,16,17,18,19,20,21,22,23]:
    Xn=rmsn(Hall[l])
    out_={}
    for nm_, prs in (('B',pairsB),('A',pairsA)):
        Dl=np.array([Xn[i]-Xn[j] for i,j,_ in prs]); us=np.array([u for _,_,u in prs])
        m_=[Dl[us==u].mean(0) for u in range(3)]
        cs=[np.dot(unit(m_[a_]),unit(m_[b_])) for a_,b_ in ((0,1),(0,2),(1,2))]
        out_[nm_]=(Dl, np.mean(cs), np.linalg.norm(Dl.mean(0)), np.sqrt((Dl**2).sum(1).mean()))
    cAB=np.dot(unit(out_['A'][0].mean(0)), unit(out_['B'][0].mean(0)))
    rows.append((l, round(out_['B'][1],2), round(out_['B'][2],2), round(out_['B'][3],2), round(out_['A'][1],2), round(out_['A'][2],2), round(cAB,2)))
print(pd.DataFrame(rows, columns=['l','cueB slotcos','|mean dB|','rms |dB|','cueA slotcos','|mean dA|','cos(meanA,meanB)']).to_string(index=False))
print('(normed residual has norm 32)')
```