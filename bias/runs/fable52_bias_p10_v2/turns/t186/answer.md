```python
# Calibrate realized boost of v2 on the 12 paired texts: letter log-probs original (pass 2 topk) vs edited (pass 6), relative to designed G=(2.2,2.3,4.2)
def lp_from(tki,tkl): 
    d=dict(zip(tki.tolist(),tkl.tolist())); return np.array([d.get(t,np.nan) for t in LETID])
for i,j in zip(pi_,pj_):
    lo=lp_from(tk2i[j,0],tk2l[j,0]); le_=LP6[i]; u=unk6[i]
    oth=[k for k in range(3) if k!=u]
    d_=(le_-lo); rel=d_[u]-np.nanmean(d_[oth])
    print(kind[i],'unk',u,'orig lp',np.round(lo,2),'edit lp',np.round(le_,2),'| shift of unk vs others %.2f'%rel,'| net1 %.2f'%net1[i,L6[i]-1,u], '| s2 net',np.round(net[i,L6[i]-1],2))
```